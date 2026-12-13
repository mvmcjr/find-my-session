use crate::db::Db;
use crate::embed::Embedder;
use crate::parse::parse_session;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::UNIX_EPOCH;

pub enum Progress {
    Files { done: usize, total: usize },
    Embeds { done: usize, total: usize },
    ModelUnavailable(String),
    Done,
}

pub type SharedEmbedder = Arc<Mutex<Option<Embedder>>>;

/// `root/*/*.jsonl` only; deeper files (subagents) are never listed.
fn list_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut out = vec![];
    for dir in std::fs::read_dir(root)? {
        let dir = dir?.path();
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for f in rd.flatten() {
            let p = f.path();
            if p.is_file() && p.extension().is_some_and(|e| e == "jsonl") {
                out.push(p);
            }
        }
    }
    Ok(out)
}

pub fn sync_files(db: &mut Db, root: &Path, on: &mut dyn FnMut(usize, usize)) -> Result<usize> {
    let files = list_files(root)?;
    let mut known = db.file_states()?;
    let total = files.len();
    let mut changed = 0;
    for (i, p) in files.iter().enumerate() {
        let key = p.to_string_lossy().into_owned();
        let state = known.remove(&key);
        if let Ok(md) = std::fs::metadata(p) {
            let size = md.len() as i64;
            let mtime = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs() as i64);
            if state != Some((size, mtime)) {
                if let Ok(s) = parse_session(p) {
                    db.replace_session(&key, size, mtime, &s)?;
                    changed += 1;
                }
            }
        }
        on(i + 1, total);
    }
    for gone in known.keys() {
        db.remove_file(gone)?;
    }
    Ok(changed)
}

pub fn embed_pending(
    db: &mut Db,
    emb: &SharedEmbedder,
    on: &mut dyn FnMut(usize, usize),
) -> Result<()> {
    if emb.lock().unwrap().is_none() {
        return Ok(());
    }
    let total = db.pending_count()?;
    let mut done = 0;
    loop {
        let batch = db.pending_embeddings(32)?;
        if batch.is_empty() {
            return Ok(());
        }
        let texts: Vec<String> = batch.iter().map(|(_, t)| t.clone()).collect();
        let vecs = match emb.lock().unwrap().as_mut() {
            Some(e) => e.passages(&texts)?,
            None => return Ok(()),
        };
        let rows: Vec<_> = batch.iter().map(|(r, _)| *r).zip(vecs).collect();
        db.store_embeddings(&rows)?;
        done += rows.len();
        on(done, total);
    }
}

pub fn spawn(
    db_path: PathBuf,
    root: PathBuf,
    model_dir: PathBuf,
    offline: bool,
    emb: SharedEmbedder,
    tx: Sender<Progress>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let _ = run(&db_path, &root, &model_dir, offline, &emb, &tx);
        let _ = tx.send(Progress::Done);
    })
}

fn run(
    db_path: &Path,
    root: &Path,
    model_dir: &Path,
    offline: bool,
    emb: &SharedEmbedder,
    tx: &Sender<Progress>,
) -> Result<()> {
    if offline {
        let _ = tx.send(Progress::ModelUnavailable("offline".into()));
    }
    let mut db = Db::open(db_path)?;
    sync_files(&mut db, root, &mut |done, total| {
        let _ = tx.send(Progress::Files { done, total });
    })?;
    if offline {
        return Ok(());
    }
    if emb.lock().unwrap().is_none() {
        match Embedder::load(model_dir) {
            Ok(e) => *emb.lock().unwrap() = Some(e),
            Err(e) => {
                let _ = tx.send(Progress::ModelUnavailable(e.to_string()));
                return Ok(());
            }
        }
    }
    // rows stay pending after an error; the next run retries them
    if let Err(e) = embed_pending(&mut db, emb, &mut |done, total| {
        let _ = tx.send(Progress::Embeds { done, total });
    }) {
        let _ = tx.send(Progress::ModelUnavailable(e.to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::search;
    use crate::testutil::fx;
    use std::io::Write;

    fn root() -> tempfile::TempDir {
        let t = tempfile::tempdir().unwrap();
        for n in ["-home-u-proj/aaaa.jsonl", "-home-u-other/bbbb.jsonl"] {
            let dst = t.path().join(n);
            std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
            std::fs::copy(fx(n), dst).unwrap();
        }
        t
    }
    fn ids(db: &Db, q: &str) -> Vec<String> {
        search(db, q, None, 50)
            .unwrap()
            .into_iter()
            .map(|h| h.session_id)
            .collect()
    }

    #[test]
    fn indexes_then_skips_unchanged() {
        let t = root();
        let mut db = Db::open_in_memory().unwrap();
        assert_eq!(sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap(), 2);
        assert_eq!(sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap(), 0);
    }

    #[test]
    fn picks_up_appended_message() {
        let t = root();
        let mut db = Db::open_in_memory().unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(t.path().join("-home-u-other/bbbb.jsonl"))
            .unwrap();
        writeln!(f, r#"{{"type":"user","timestamp":"2026-12-02T00:00:00Z","message":{{"role":"user","content":"brandnewword"}}}}"#).unwrap();
        assert_eq!(sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap(), 1);
        assert_eq!(ids(&db, "brandnewword"), vec!["bbbb"]);
    }

    #[test]
    fn forgets_deleted_file() {
        let t = root();
        let mut db = Db::open_in_memory().unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        assert!(!ids(&db, "keepalive").is_empty());
        std::fs::remove_file(t.path().join("-home-u-proj/aaaa.jsonl")).unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        assert!(ids(&db, "keepalive").is_empty());
    }

    #[test]
    fn ignores_subagent_files() {
        let t = root();
        let d = t.path().join("-home-u-proj/aaaa/subagents");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("x.jsonl"), r#"{"type":"user","timestamp":"2026-12-02T00:00:00Z","message":{"role":"user","content":"subagentword"}}"#.to_string() + "\n").unwrap();
        let mut db = Db::open_in_memory().unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        assert!(ids(&db, "subagentword").is_empty());
    }

    #[test]
    fn embed_pending_without_model_is_noop() {
        let t = root();
        let mut db = Db::open_in_memory().unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        let before = db.pending_embeddings(1000).unwrap();
        assert!(!before.is_empty());
        let emb: SharedEmbedder = Arc::new(Mutex::new(None));
        embed_pending(&mut db, &emb, &mut |_, _| {}).unwrap();
        assert_eq!(db.pending_embeddings(1000).unwrap(), before);
    }

    #[test]
    fn spawn_offline_reports_and_finishes() {
        let t = root();
        let dbf = tempfile::tempdir().unwrap();
        let dbp = dbf.path().join("index.db");
        let (tx, rx) = std::sync::mpsc::channel();
        let emb: SharedEmbedder = Arc::new(Mutex::new(None));
        spawn(
            dbp.clone(),
            t.path().into(),
            dbf.path().join("models"),
            true,
            emb,
            tx,
        );
        let (mut offline, mut done) = (false, false);
        while !done {
            match rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap() {
                Progress::ModelUnavailable(r) => offline = r == "offline",
                Progress::Done => done = true,
                _ => {}
            }
        }
        assert!(offline);
        assert!(!ids(&Db::open(&dbp).unwrap(), "keepalive").is_empty());
    }

    #[test]
    fn bad_entries_missing_root_and_mtime_only_change() {
        let t = root();
        std::fs::create_dir_all(t.path().join("-home-u-proj/x.jsonl")).unwrap();
        let mut db = Db::open_in_memory().unwrap();
        assert_eq!(sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap(), 2);
        assert!(sync_files(&mut db, &t.path().join("nope"), &mut |_, _| {}).is_err());
        let f = std::fs::File::options()
            .write(true)
            .open(t.path().join("-home-u-other/bbbb.jsonl"))
            .unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(100))
            .unwrap();
        assert_eq!(sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap(), 1);
    }
}
