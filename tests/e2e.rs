//! End-to-end tests: the real `fms` binary in a pseudo-terminal, asserting on the rendered screen.
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod harness {
    use super::*;
    use portable_pty::{native_pty_system, Child, CommandBuilder, PtySize};
    use std::io::{Read, Write};

    pub struct Env {
        pub root: tempfile::TempDir,
        pub cache: PathBuf,
        pub offline: bool,
    }

    impl Env {
        pub fn path(&self, rel: &str) -> PathBuf {
            self.root.path().join(rel)
        }
    }

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() {
            let e = e.unwrap();
            let dest = to.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copy_dir(&e.path(), &dest);
            } else {
                std::fs::copy(e.path(), dest).unwrap();
            }
        }
    }

    pub fn env_with_fixtures() -> Env {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let r = root.path();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/projects");
        copy_dir(&fixtures, &r.join("projects"));
        std::fs::create_dir_all(r.join("work/proj")).unwrap();
        std::fs::create_dir_all(r.join("bin")).unwrap();
        let aaaa = r.join("projects/-home-u-proj/aaaa.jsonl");
        let text = std::fs::read_to_string(&aaaa).unwrap();
        let cwd = format!("\"cwd\":\"{}\"", r.join("work/proj").display());
        assert!(text.contains("\"cwd\":\"/home/u/proj\""));
        std::fs::write(&aaaa, text.replace("\"cwd\":\"/home/u/proj\"", &cwd)).unwrap();
        let claude = r.join("bin/claude");
        let script = format!(
            "#!/bin/sh\n{{ pwd; for a in \"$@\"; do echo \"$a\"; done; }} > '{}'\n",
            r.join("claude-called").display()
        );
        std::fs::write(&claude, script).unwrap();
        std::fs::set_permissions(&claude, std::fs::Permissions::from_mode(0o755)).unwrap();
        Env { cache: r.join("cache"), root, offline: true }
    }

    pub struct Fms {
        writer: Box<dyn Write + Send>,
        child: Box<dyn Child + Send + Sync>,
        parser: Arc<Mutex<vt100::Parser>>,
        reader: Option<std::thread::JoinHandle<()>>,
        _master: Box<dyn portable_pty::MasterPty + Send>,
    }

    impl Fms {
        pub fn start(env: &Env) -> Fms {
            let pair = native_pty_system()
                .openpty(PtySize { rows: 30, cols: 120, pixel_width: 0, pixel_height: 0 })
                .unwrap();
            let mut cmd = CommandBuilder::new(env!("CARGO_BIN_EXE_fms"));
            cmd.env_clear();
            cmd.env("TERM", "xterm-256color");
            cmd.env("HOME", env.root.path());
            cmd.env("FMS_PROJECTS", env.path("projects"));
            cmd.env("XDG_CACHE_HOME", &env.cache);
            if env.offline {
                cmd.env("FMS_OFFLINE", "1");
            }
            let path = std::env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{}:{path}", env.path("bin").display()));
            let child = pair.slave.spawn_command(cmd).unwrap();
            drop(pair.slave);
            let mut rd = pair.master.try_clone_reader().unwrap();
            let writer = pair.master.take_writer().unwrap();
            let parser = Arc::new(Mutex::new(vt100::Parser::new(std::num::NonZeroU16::new(30).unwrap(), std::num::NonZeroU16::new(120).unwrap(), 0)));
            let p = parser.clone();
            let reader = std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = rd.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    p.lock().unwrap().process(&buf[..n]);
                }
            });
            Fms { writer, child, parser, reader: Some(reader), _master: pair.master }
        }

        pub fn screen(&self) -> String {
            self.parser.lock().unwrap().screen().contents()
        }

        pub fn wait_for(&self, needle: &str, timeout: Duration) -> String {
            let end = Instant::now() + timeout;
            loop {
                let s = self.screen();
                if s.contains(needle) {
                    return s;
                }
                assert!(Instant::now() < end, "timed out waiting for {needle:?}; last screen:\n{s}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        pub fn send(&mut self, keys: &str) {
            self.writer.write_all(keys.as_bytes()).unwrap();
            self.writer.flush().unwrap();
        }

        /// Returns (exit code, final screen, alternate screen still active).
        pub fn wait_exit(mut self, timeout: Duration) -> (i32, String, bool) {
            let end = Instant::now() + timeout;
            let code = loop {
                if let Some(st) = self.child.try_wait().unwrap() {
                    break st.exit_code() as i32;
                }
                assert!(Instant::now() < end, "fms did not exit; last screen:\n{}", self.screen());
                std::thread::sleep(Duration::from_millis(20));
            };
            // The reader ends at EOF once the child (and its slave fds) are gone; bound the wait anyway.
            let r = self.reader.take().unwrap();
            let drain = Instant::now() + Duration::from_secs(2);
            while !r.is_finished() && Instant::now() < drain {
                std::thread::sleep(Duration::from_millis(10));
            }
            let p = self.parser.lock().unwrap();
            (code, p.screen().contents(), p.screen().alternate_screen())
        }
    }
}

use harness::*;

const T: Duration = Duration::from_secs(10);

#[test]
fn starts_with_recent_sessions_newest_first() {
    let env = env_with_fixtures();
    let f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    let s = f.wait_for("Deploy the gamma build", T);
    assert!(s.find("Deploy the gamma build").unwrap() < s.find("PlayPort reconnect debugging").unwrap());
    f.wait_for("keyword-only: offline", T);
}

#[test]
fn typing_searches_live_and_shows_context() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("keepalive");
    let s = f.wait_for("1 hits", T);
    assert!(s.contains("PlayPort reconnect debugging"));
    assert!(s.contains("How do I fix the PlayPort reconnect?"));
    assert!(s.contains("conexão caiu de novo"));
    assert!(!s.contains("Deploy the gamma build"));
}

#[test]
fn injected_memory_finds_nothing() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("zebracorn");
    f.wait_for("no matches", T);
}

#[test]
fn accent_insensitive() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("conexao");
    let s = f.wait_for("1 hits", T);
    assert!(s.contains("PlayPort reconnect debugging") && !s.contains("Deploy the gamma build"));
}

#[test]
fn enter_resumes_in_session_folder() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("keepalive");
    f.wait_for("1 hits", T);
    f.send("\r");
    let (code, _, alt) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!alt);
    let called = std::fs::read_to_string(env.path("claude-called")).unwrap();
    // canonicalize: the temp dir may sit behind a symlink and `pwd` reports the physical path
    let work = env.path("work/proj").canonicalize().unwrap();
    assert_eq!(called.lines().collect::<Vec<_>>(), vec![work.to_str().unwrap(), "--resume", "aaaa"]);
}

#[test]
fn enter_right_after_typing_resumes_the_match() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("keepalive\r"); // one write: Enter lands inside the debounce window
    let (code, _, _) = f.wait_exit(T);
    assert_eq!(code, 0);
    let called = std::fs::read_to_string(env.path("claude-called")).unwrap();
    assert!(called.lines().collect::<Vec<_>>().ends_with(&["--resume", "aaaa"]), "{called}");
}

#[test]
fn folder_gone_does_not_resume() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("gamma");
    f.wait_for("2 hits", T);
    f.wait_for("folder gone", T);
    f.send("\r");
    f.wait_for("folder no longer exists", T);
    assert!(!env.path("claude-called").exists());
}

#[test]
fn esc_quits_and_restores_terminal() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    std::thread::sleep(Duration::from_millis(100)); // let crossterm settle before a bare Esc
    f.send("\x1b");
    let (code, _, alt) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!alt);
}

#[test]
fn second_run_picks_up_new_messages() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    std::thread::sleep(Duration::from_millis(100));
    f.send("\x1b");
    f.wait_exit(T);

    let bbbb = env.path("projects/-home-u-other/bbbb.jsonl");
    let mut text = std::fs::read_to_string(&bbbb).unwrap();
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str("{\"type\":\"user\",\"timestamp\":\"2026-12-02T09:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"brandnewword\"}}\n");
    std::fs::write(&bbbb, text).unwrap();

    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("brandnewword");
    f.wait_for("Deploy the gamma build", T);
}

#[test]
fn rapid_typing_settles_on_final_query() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("zebracorn");
    f.send(&"\x7f".repeat(9));
    f.send("keepalive");
    let s = f.wait_for("1 hits", T);
    assert!(s.contains("PlayPort reconnect debugging") && !s.contains("no matches"));
}

#[test]
#[ignore = "downloads the ~120 MB embedding model once into target/e2e-model-cache"]
fn meaning_search_crosses_languages() {
    let mut env = env_with_fixtures();
    env.offline = false;
    env.cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/e2e-model-cache");
    // keep the downloaded model, but never a stale index from an earlier temp dir
    let _ = std::fs::remove_file(env.cache.join("find-my-session/index.db"));
    let mut f = Fms::start(&env);
    let end = Instant::now() + Duration::from_secs(600);
    loop {
        let s = f.screen();
        if s.contains("PlayPort reconnect debugging")
            && !s.contains("embedding")
            && !s.contains("indexing")
            && !s.contains("loading model")
        {
            break;
        }
        assert!(Instant::now() < end, "model never became ready; last screen:\n{s}");
        std::thread::sleep(Duration::from_millis(200));
    }
    f.send("conexão perdida com o carro");
    // Recents list Deploy first; the semantic match must pull PlayPort above it.
    let end = Instant::now() + Duration::from_secs(30);
    loop {
        let s = f.screen();
        let first = s.lines().find(|l| l.contains("PlayPort") || l.contains("Deploy the gamma"));
        if first.is_some_and(|l| l.contains("PlayPort")) {
            break;
        }
        assert!(Instant::now() < end, "PlayPort never listed first; last screen:\n{s}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn missing_projects_dir_shows_index_error() {
    let env = env_with_fixtures();
    std::fs::remove_dir_all(env.path("projects")).unwrap();
    let f = Fms::start(&env);
    f.wait_for("index error:", T);
}
