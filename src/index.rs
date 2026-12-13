use crate::db::Db;
use crate::embed::Embedder;
use crate::parse::parse_session;
use anyhow::{Context, Result};
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::UNIX_EPOCH;

pub enum Progress {
    Files {
        done: usize,
        total: usize,
    },
    Embeds {
        done: usize,
        total: usize,
    },
    ModelUnavailable(String),
    /// another fms holds the index lock; indexing starts once it is released
    Busy,
    /// the indexer stopped on an error other than the model's
    Error(String),
    /// the model is loading (and downloading on first run)
    LoadingModel,
    Done,
}

pub type SharedEmbedder = Arc<Mutex<Option<Embedder>>>;

/// Exclusive lock on `path`; `Ok(None)` while another fms (or handle) holds it.
pub fn try_lock(path: &Path) -> Result<Option<File>> {
    let f = File::create(path)?;
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e.into()),
    }
}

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
    let files = list_files(root).with_context(|| format!("reading {}", root.display()))?;
    db.drop_orphan_vectors()?; // left by a late writer, e.g. an older fms without the index lock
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
        let rows: Vec<_> = batch
            .into_iter()
            .zip(vecs)
            .map(|((r, t), v)| (r, t, v))
            .collect();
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
        if let Err(e) = run(&db_path, &root, &model_dir, offline, &emb, &tx) {
            let _ = tx.send(Progress::Error(format!("{e:#}")));
        }
        let _ = tx.send(Progress::Done);
    })
}

/// Model inference failures mean keyword-only; database errors are index errors.
fn embed_failure(e: anyhow::Error) -> Progress {
    if e.downcast_ref::<rusqlite::Error>().is_some() {
        Progress::Error(format!("{e:#}"))
    } else {
        Progress::ModelUnavailable(e.to_string())
    }
}

fn load_model(model_dir: &Path, emb: &SharedEmbedder, tx: &Sender<Progress>) {
    if emb.lock().unwrap().is_some() {
        return;
    }
    let _ = tx.send(Progress::LoadingModel);
    match Embedder::load(model_dir) {
        Ok(e) => *emb.lock().unwrap() = Some(e),
        Err(e) => {
            let _ = tx.send(Progress::ModelUnavailable(e.to_string()));
        }
    }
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
    let lock_path = db_path.with_file_name("index.lock");
    let _lock = match try_lock(&lock_path)? {
        Some(f) => f,
        None => {
            // Another fms is indexing: answer queries meanwhile, index once it is done.
            let _ = tx.send(Progress::Busy);
            if !offline {
                load_model(model_dir, emb, tx);
            }
            let f = File::create(&lock_path)?;
            f.lock()?;
            f
        }
    };
    let mut db = Db::open(db_path)?;
    sync_files(&mut db, root, &mut |done, total| {
        let _ = tx.send(Progress::Files { done, total });
    })?;
    if offline {
        return Ok(());
    }
    load_model(model_dir, emb, tx);
    // rows stay pending after an error; the next run retries them
    if let Err(e) = embed_pending(&mut db, emb, &mut |done, total| {
        let _ = tx.send(Progress::Embeds { done, total });
    }) {
        let _ = tx.send(embed_failure(e));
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
    fn sync_drops_orphan_vectors() {
        let t = root();
        let mut db = Db::open_in_memory().unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        db.conn
            .execute(
                "INSERT INTO vec(rowid, embedding) VALUES (9999, ?1)",
                [vec![0u8; 384 * 4]],
            )
            .unwrap();
        sync_files(&mut db, t.path(), &mut |_, _| {}).unwrap();
        let n: i64 = db
            .conn
            .query_row("SELECT count(*) FROM vec", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn index_lock_is_exclusive() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("index.lock");
        let first = try_lock(&p).unwrap();
        assert!(first.is_some());
        assert!(try_lock(&p).unwrap().is_none());
        drop(first);
        assert!(try_lock(&p).unwrap().is_some());
    }

    #[test]
    fn second_indexer_waits_for_the_lock() {
        let t = root();
        let dbf = tempfile::tempdir().unwrap();
        let held = try_lock(&dbf.path().join("index.lock")).unwrap().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let emb: SharedEmbedder = Arc::new(Mutex::new(None));
        let models = dbf.path().join("models");
        spawn(
            dbf.path().join("index.db"),
            t.path().into(),
            models,
            true,
            emb,
            tx,
        );
        let (mut busy, mut files) = (false, false);
        while let Ok(p) = rx.recv_timeout(std::time::Duration::from_millis(300)) {
            busy |= matches!(p, Progress::Busy);
            assert!(!matches!(p, Progress::Files { .. } | Progress::Done));
        }
        assert!(busy);
        drop(held);
        loop {
            match rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap() {
                Progress::Files { .. } => files = true,
                Progress::Done => break,
                _ => {}
            }
        }
        assert!(files);
    }

    #[test]
    fn missing_root_is_an_index_error() {
        let dbf = tempfile::tempdir().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let emb: SharedEmbedder = Arc::new(Mutex::new(None));
        let root = dbf.path().join("nope");
        spawn(
            dbf.path().join("index.db"),
            root,
            dbf.path().join("models"),
            true,
            emb,
            tx,
        );
        let mut err = None;
        loop {
            match rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap() {
                Progress::Error(e) => err = Some(e),
                Progress::Done => break,
                _ => {}
            }
        }
        assert!(err.unwrap().contains("nope"));
    }

    #[test]
    fn only_model_failures_mean_keyword_only() {
        let db_err = anyhow::Error::from(rusqlite::Error::InvalidQuery);
        assert!(matches!(embed_failure(db_err), Progress::Error(_)));
        let model_err = anyhow::anyhow!("onnx failed");
        assert!(
            matches!(embed_failure(model_err), Progress::ModelUnavailable(r) if r == "onnx failed")
        );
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
