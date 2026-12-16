use anyhow::Result;
use find_my_session::{db::Db, index, resume, tui};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("fms {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if let Err(e) = real_main() {
        eprintln!("fms: {e:#}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<()> {
    let root = std::env::var_os("FMS_PROJECTS")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".claude/projects")))
        .ok_or_else(|| anyhow::anyhow!("no home directory"))?;
    let cache = dirs::cache_dir()
        .ok_or_else(|| anyhow::anyhow!("no cache directory"))?
        .join("find-my-session");
    std::fs::create_dir_all(&cache)?;
    let db_path = cache.join("index.db");
    let db = Db::open(&db_path)?; // creates/rebuilds the schema before the indexer opens its own connection
    let emb = Arc::new(Mutex::new(None));
    let (tx, rx) = mpsc::channel();
    let offline = std::env::var("FMS_OFFLINE").is_ok_and(|v| v == "1");
    index::spawn(
        db_path,
        root,
        cache.join("models"),
        offline,
        emb.clone(),
        tx,
    );
    if let Some((dir, id, _)) = tui::run(db, emb, rx)? {
        eprintln!(
            "fms: cannot run `claude`: {}",
            resume::exec_resume(&dir, &id)
        );
        std::process::exit(1);
    }
    Ok(())
}
