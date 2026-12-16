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
        /// false: PATH is only the env's bin dir (never the host's, which may hold the real `claude`)
        pub host_path: bool,
        /// every byte fms wrote to the pty; the screen drops escape sequences, this keeps them
        pub raw: Arc<Mutex<Vec<u8>>>,
    }

    impl Env {
        pub fn path(&self, rel: &str) -> PathBuf {
            self.root.path().join(rel)
        }

        /// Writes `projects/-home-u-extra/<id>.jsonl`: alternating user/assistant `texts` on `day`,
        /// cwd = the env's existing `work/proj`.
        pub fn add_session(&self, id: &str, title: &str, day: &str, texts: &[&str]) {
            let dir = self.path("projects/-home-u-extra");
            std::fs::create_dir_all(&dir).unwrap();
            let cwd = self.path("work/proj");
            let mut out = format!("{{\"type\":\"ai-title\",\"aiTitle\":\"{title}\"}}\n");
            for (i, t) in texts.iter().enumerate() {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                out.push_str(&format!(
                    "{{\"type\":\"{role}\",\"cwd\":\"{}\",\"timestamp\":\"{day}T10:{:02}:{:02}Z\",\"message\":{{\"role\":\"{role}\",\"content\":\"{t}\"}}}}\n",
                    cwd.display(),
                    i / 60,
                    i % 60
                ));
            }
            std::fs::write(dir.join(format!("{id}.jsonl")), out).unwrap();
        }

        /// All pty output as text, for grepping escape sequences (titles, …).
        pub fn raw(&self) -> String {
            String::from_utf8_lossy(&self.raw.lock().unwrap()).into_owned()
        }

        pub fn wait_raw(&self, needle: &str, timeout: Duration) {
            let end = Instant::now() + timeout;
            loop {
                if self.raw().contains(needle) {
                    return;
                }
                assert!(
                    Instant::now() < end,
                    "timed out waiting for raw {needle:?}; {} bytes so far",
                    self.raw().len()
                );
                std::thread::sleep(Duration::from_millis(20));
            }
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
        Env {
            cache: r.join("cache"),
            root,
            offline: true,
            host_path: true,
            raw: Default::default(),
        }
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
            Fms::start_args(env, &[])
        }

        pub fn start_args(env: &Env, args: &[&str]) -> Fms {
            let pair = native_pty_system()
                .openpty(PtySize {
                    rows: 30,
                    cols: 120,
                    pixel_width: 0,
                    pixel_height: 0,
                })
                .unwrap();
            let mut cmd = CommandBuilder::new(env!("CARGO_BIN_EXE_fms"));
            for a in args {
                cmd.arg(a);
            }
            cmd.env_clear();
            cmd.env("TERM", "xterm-256color");
            cmd.env("HOME", env.root.path());
            cmd.env("FMS_PROJECTS", env.path("projects"));
            cmd.env("XDG_CACHE_HOME", &env.cache);
            if env.offline {
                cmd.env("FMS_OFFLINE", "1");
            }
            let bin = env.path("bin").display().to_string();
            match std::env::var("PATH") {
                Ok(path) if env.host_path => cmd.env("PATH", format!("{bin}:{path}")),
                _ => cmd.env("PATH", bin),
            }
            let child = pair.slave.spawn_command(cmd).unwrap();
            drop(pair.slave);
            let mut rd = pair.master.try_clone_reader().unwrap();
            let writer = pair.master.take_writer().unwrap();
            let parser = Arc::new(Mutex::new(vt100::Parser::new(
                std::num::NonZeroU16::new(30).unwrap(),
                std::num::NonZeroU16::new(120).unwrap(),
                0,
            )));
            let p = parser.clone();
            let raw = env.raw.clone();
            let reader = std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = rd.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    raw.lock().unwrap().extend_from_slice(&buf[..n]);
                    p.lock().unwrap().process(&buf[..n]);
                }
            });
            Fms {
                writer,
                child,
                parser,
                reader: Some(reader),
                _master: pair.master,
            }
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
                assert!(
                    Instant::now() < end,
                    "timed out waiting for {needle:?}; last screen:\n{s}"
                );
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
                assert!(
                    Instant::now() < end,
                    "fms did not exit; last screen:\n{}",
                    self.screen()
                );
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
    assert!(
        s.find("Deploy the gamma build").unwrap() < s.find("PlayPort reconnect debugging").unwrap()
    );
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
    // the title is re-set after leaving the alt screen so claude keeps the session name
    let raw = env.raw();
    let restore = raw
        .rfind("\x1b[?1049l")
        .expect("no alt-screen exit in pty output");
    let title = raw
        .rfind("\x1b]2;PlayPort reconnect debugging\x07")
        .expect("no OSC 2 title for the resumed session");
    assert!(
        restore < title,
        "title OSC must come after the alt-screen exit"
    );
    let called = std::fs::read_to_string(env.path("claude-called")).unwrap();
    // canonicalize: the temp dir may sit behind a symlink and `pwd` reports the physical path
    let work = env.path("work/proj").canonicalize().unwrap();
    assert_eq!(
        called.lines().collect::<Vec<_>>(),
        vec![work.to_str().unwrap(), "--resume", "aaaa"]
    );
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
    assert!(
        called
            .lines()
            .collect::<Vec<_>>()
            .ends_with(&["--resume", "aaaa"]),
        "{called}"
    );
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
fn esc_prints_resume_command_for_selected_session() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    std::thread::sleep(Duration::from_millis(100));
    f.send("\x1b[B"); // Down onto PlayPort (aaaa); row 0 is the folder-gone Deploy
    std::thread::sleep(Duration::from_millis(100));
    f.send("\x1b");
    let (code, screen, alt) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!alt, "TUI was left on screen");
    let want = format!(
        "cd {} && claude --resume aaaa",
        env.path("work/proj").display()
    );
    assert!(screen.contains(&want), "missing {want:?} in\n{screen}");
}

#[test]
fn esc_with_no_match_prints_nothing() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("zebracorn");
    f.wait_for("no matches", T);
    std::thread::sleep(Duration::from_millis(100));
    f.send("\x1b");
    let (code, screen, _) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!screen.contains("claude --resume"), "{screen}");
}

#[test]
fn selection_and_quit_set_the_terminal_title() {
    let env = env_with_fixtures();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    // row 0 (the newest session) is selected, so its title is set
    env.wait_raw("\x1b]2;Deploy the gamma build\x07", T);
    f.send("\x1b[B"); // Down: the tab title follows the selection
    env.wait_raw("\x1b]2;PlayPort reconnect debugging\x07", T);
    f.send("\x1b"); // Esc: an empty OSC gives the shell its default title back
    env.wait_raw("\x1b]2;\x07", T);
    let (code, _, alt) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!alt);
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
        assert!(
            Instant::now() < end,
            "model never became ready; last screen:\n{s}"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    f.send("conexão perdida com o carro");
    // Recents list Deploy first; the semantic match must pull PlayPort above it.
    let end = Instant::now() + Duration::from_secs(30);
    loop {
        let s = f.screen();
        let first = s
            .lines()
            .find(|l| l.contains("PlayPort") || l.contains("Deploy the gamma"));
        if first.is_some_and(|l| l.contains("PlayPort")) {
            break;
        }
        assert!(
            Instant::now() < end,
            "PlayPort never listed first; last screen:\n{s}"
        );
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

#[test]
fn new_query_selects_best_hit_not_previous_row() {
    let env = env_with_fixtures();
    let filler = "lorem ipsum dolor sit amet ".repeat(8);
    let weak = format!("{filler}zapword {filler}");
    env.add_session("cccc", "Newest weak match", "2026-12-05", &[&weak]);
    env.add_session(
        "dddd",
        "Older strong match",
        "2026-11-15",
        &["zapword", "zapword again"],
    );
    let mut f = Fms::start(&env);
    f.wait_for("Older strong match", T);
    f.wait_for("Newest weak match", T);
    let s = f.wait_for("PlayPort reconnect debugging", T);
    // the newest session is row 0 (selected) of the recent list
    assert!(s.find("Newest weak match").unwrap() < s.find("PlayPort reconnect debugging").unwrap());
    f.send("zapword");
    let s = f.wait_for("2 hits", T);
    assert!(
        s.find("Older strong match").unwrap() < s.find("Newest weak match").unwrap(),
        "{s}"
    );
    f.send("\r");
    let (code, _, _) = f.wait_exit(T);
    assert_eq!(code, 0);
    let called = std::fs::read_to_string(env.path("claude-called")).unwrap();
    assert!(
        called
            .lines()
            .collect::<Vec<_>>()
            .ends_with(&["--resume", "dddd"]),
        "{called}"
    );
}

#[test]
fn tab_scrolls_through_the_whole_session() {
    let env = env_with_fixtures();
    let texts: Vec<String> = (0..40)
        .map(|i| {
            if i == 2 {
                "needleword here".into()
            } else {
                format!("line m{i}x")
            }
        })
        .collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    env.add_session("eeee", "Long session", "2026-12-06", &refs);
    let mut f = Fms::start(&env);
    f.wait_for("Long session", T);
    f.send("needleword");
    let s = f.wait_for("1 hits", T);
    assert!(s.contains("m5x") && !s.contains("m6x"), "{s}"); // hit ± 3 only
    f.send("\t");
    f.wait_for("context (focus)", T);
    for _ in 0..60 {
        f.send("\x1b[B");
    }
    let s = f.wait_for("m30x", T);
    assert!(
        !s.contains("needleword here"),
        "scrolled past the hit:\n{s}"
    );
}

#[test]
fn version_flag_prints_version_and_exits_without_tui() {
    let env = env_with_fixtures();
    let f = Fms::start_args(&env, &["--version"]);
    let (code, screen, alt) = f.wait_exit(T);
    assert_eq!(code, 0);
    assert!(!alt, "alternate screen (TUI) was used:\n{screen}");
    let want = format!("fms {}", env!("CARGO_PKG_VERSION"));
    assert!(screen.contains(&want), "expected {want:?} on:\n{screen}");
}

#[test]
fn missing_claude_reports_cannot_run() {
    let mut env = env_with_fixtures();
    env.host_path = false;
    std::fs::remove_file(env.path("bin/claude")).unwrap();
    let mut f = Fms::start(&env);
    f.wait_for("PlayPort reconnect debugging", T);
    f.send("keepalive");
    f.wait_for("1 hits", T);
    f.send("\r");
    let (code, screen, _) = f.wait_exit(T);
    assert_eq!(code, 1);
    assert!(screen.contains("fms: cannot run `claude`:"), "{screen}");
}
