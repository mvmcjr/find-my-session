use crate::parse::Session;
use anyhow::Result;
use rusqlite::{params, Connection, Transaction};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Once;

const VERSION: i64 = 1;
const SCHEMA: &str = "
CREATE TABLE sessions(id TEXT PRIMARY KEY, file TEXT UNIQUE NOT NULL, file_size INT, file_mtime INT, project_dir TEXT, cwd TEXT, title TEXT);
CREATE TABLE messages(rowid INTEGER PRIMARY KEY, session_id TEXT NOT NULL, seq INT, role TEXT, ts TEXT, text TEXT);
CREATE INDEX messages_session ON messages(session_id, seq);
CREATE VIRTUAL TABLE fts_words USING fts5(text, content='messages', content_rowid='rowid', tokenize='porter unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE fts_tri   USING fts5(text, content='messages', content_rowid='rowid', tokenize='trigram');
CREATE VIRTUAL TABLE vec USING vec0(embedding float[384]);
";

pub struct Db {
    pub conn: Connection,
}
pub struct CtxMsg {
    pub rowid: i64,
    pub role: String,
    pub text: String,
    pub is_hit: bool,
}
pub struct SessionRow {
    pub id: String,
    pub title: String,
    pub cwd: Option<String>,
    pub project_dir: String,
    pub updated_at: String,
}

fn register_vec() {
    static ONCE: Once = Once::new();
    // SAFETY: sqlite-vec's documented registration; runs once before any connection opens.
    #[allow(clippy::missing_transmute_annotations)]
    ONCE.call_once(|| unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

/// Delete every row of the session(s) matching `col = val`, including FTS and vec rows.
fn purge(tx: &Transaction, col: &str, val: &str) -> Result<()> {
    let ids = format!("SELECT id FROM sessions WHERE {col} = ?1");
    let msgs = format!("SELECT rowid FROM messages WHERE session_id IN ({ids})");
    for t in ["fts_words", "fts_tri"] {
        tx.execute(
            &format!("INSERT INTO {t}({t}, rowid, text) SELECT 'delete', rowid, text FROM messages WHERE rowid IN ({msgs})"),
            [val],
        )?;
    }
    tx.execute(&format!("DELETE FROM vec WHERE rowid IN ({msgs})"), [val])?;
    tx.execute(
        &format!("DELETE FROM messages WHERE session_id IN ({ids})"),
        [val],
    )?;
    tx.execute(&format!("DELETE FROM sessions WHERE {col} = ?1"), [val])?;
    Ok(())
}

impl Db {
    pub fn open(path: &Path) -> Result<Db> {
        register_vec();
        Self::init(Connection::open(path)?)
    }

    pub fn open_in_memory() -> Result<Db> {
        register_vec();
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Db> {
        let _: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
        let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if v != VERSION {
            // Virtual tables first: dropping them removes their shadow tables.
            for like in ["CREATE VIRTUAL%", "%"] {
                let names: Vec<String> = conn
                    .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql LIKE ?1")?
                    .query_map([like], |r| r.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                for n in names {
                    conn.execute_batch(&format!("DROP TABLE IF EXISTS \"{n}\""))?;
                }
            }
            conn.execute_batch(SCHEMA)?;
            conn.execute_batch(&format!("PRAGMA user_version={VERSION}"))?;
        }
        Ok(Db { conn })
    }

    pub fn file_states(&self) -> Result<HashMap<String, (i64, i64)>> {
        let mut st = self
            .conn
            .prepare("SELECT file, file_size, file_mtime FROM sessions")?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn replace_session(
        &mut self,
        file: &str,
        size: i64,
        mtime: i64,
        s: &Session,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        purge(&tx, "file", file)?;
        purge(&tx, "id", &s.id)?; // same id in another file would violate the PK
        let title: String = s.title.clone().unwrap_or_else(|| {
            s.msgs
                .iter()
                .find(|m| m.role == "user")
                .map(|m| m.text.chars().take(80).collect())
                .unwrap_or_default()
        });
        tx.execute(
            "INSERT INTO sessions(id, file, file_size, file_mtime, project_dir, cwd, title) VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![s.id, file, size, mtime, s.project_dir, s.cwd, title],
        )?;
        for m in &s.msgs {
            tx.execute(
                "INSERT INTO messages(session_id, seq, role, ts, text) VALUES (?1,?2,?3,?4,?5)",
                params![s.id, m.seq, m.role, m.ts, m.text],
            )?;
            let rowid = tx.last_insert_rowid();
            for t in ["fts_words", "fts_tri"] {
                tx.execute(
                    &format!("INSERT INTO {t}(rowid, text) VALUES (?1, ?2)"),
                    params![rowid, m.text],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn remove_file(&mut self, file: &str) -> Result<()> {
        let tx = self.conn.transaction()?;
        purge(&tx, "file", file)?;
        tx.commit()?;
        Ok(())
    }

    pub fn session_rows(&self, ids: &[String]) -> Result<Vec<SessionRow>> {
        let mut st = self.conn.prepare(
            "SELECT s.id, s.title, s.cwd, s.project_dir, COALESCE((SELECT max(ts) FROM messages WHERE session_id = s.id), '') FROM sessions s WHERE s.id = ?1",
        )?;
        let mut out = Vec::new();
        for id in ids {
            let r = st.query_row([id], |r| {
                Ok(SessionRow {
                    id: r.get(0)?,
                    title: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                    cwd: r.get(2)?,
                    project_dir: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    updated_at: r.get(4)?,
                })
            });
            match r {
                Ok(row) => out.push(row),
                Err(rusqlite::Error::QueryReturnedNoRows) => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(out)
    }

    pub fn recent(&self, limit: usize) -> Result<Vec<(String, i64)>> {
        let mut st = self.conn.prepare(
            "SELECT session_id, max(rowid) FROM messages GROUP BY session_id ORDER BY max(ts) DESC LIMIT ?1",
        )?;
        let rows = st.query_map([limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn context(&self, msg_rowid: i64, radius: i64) -> Result<Vec<CtxMsg>> {
        let mut st = self.conn.prepare(
            "SELECT m.rowid, m.role, m.text FROM messages m, messages h
             WHERE h.rowid = ?1 AND m.session_id = h.session_id AND m.seq BETWEEN h.seq - ?2 AND h.seq + ?2
             ORDER BY m.seq",
        )?;
        let rows = st.query_map(params![msg_rowid, radius], |r| {
            let rowid: i64 = r.get(0)?;
            Ok(CtxMsg {
                rowid,
                role: r.get(1)?,
                text: r.get(2)?,
                is_hit: rowid == msg_rowid,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn pending_embeddings(&self, limit: usize) -> Result<Vec<(i64, String)>> {
        let mut st = self.conn.prepare(
            "SELECT rowid, text FROM messages WHERE rowid NOT IN (SELECT rowid FROM vec) ORDER BY rowid LIMIT ?1",
        )?;
        let rows = st.query_map([limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn pending_count(&self) -> Result<usize> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM messages WHERE rowid NOT IN (SELECT rowid FROM vec)",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize)
    }

    /// Stores `(rowid, text it was embedded from, vector)`; skips rows that since vanished,
    /// changed text, or already have a vector (another connection may have rewritten them).
    pub fn store_embeddings(&mut self, rows: &[(i64, String, Vec<f32>)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        for (rowid, text, v) in rows {
            let blob: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            tx.execute(
                "INSERT INTO vec(rowid, embedding) SELECT ?1, ?2
                 WHERE EXISTS (SELECT 1 FROM messages WHERE rowid = ?1 AND text = ?3)
                   AND NOT EXISTS (SELECT 1 FROM vec WHERE rowid = ?1)",
                params![rowid, blob, text],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn drop_orphan_vectors(&self) -> Result<()> {
        self.conn.execute(
            "DELETE FROM vec WHERE rowid NOT IN (SELECT rowid FROM messages)",
            [],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::fx;

    fn load(db: &mut Db, name: &str, file: &str) -> crate::parse::Session {
        let s = crate::parse::parse_session(&fx(name)).unwrap();
        db.replace_session(file, 1, 1, &s).unwrap();
        s
    }
    fn count(db: &Db, sql: &str) -> i64 {
        db.conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    #[test]
    fn replace_is_idempotent_and_context_is_ordered() {
        let mut db = Db::open_in_memory().unwrap();
        let s = crate::parse::parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
        db.replace_session("a.jsonl", 1, 1, &s).unwrap();
        db.replace_session("a.jsonl", 2, 2, &s).unwrap();
        assert_eq!(count(&db, "select count(*) from messages"), 3);
        let (_, last) = db.recent(10).unwrap()[0].clone();
        let ctx = db.context(last, 3).unwrap();
        assert_eq!(ctx.len(), 3);
        assert!(ctx[2].is_hit && ctx[2].text == "conexão caiu de novo");
        assert!(!ctx[0].is_hit);
        assert_eq!(db.file_states().unwrap()["a.jsonl"], (2, 2));
    }

    #[test]
    fn remove_file_deletes_everything() {
        let mut db = Db::open_in_memory().unwrap();
        load(&mut db, "-home-u-proj/aaaa.jsonl", "a.jsonl");
        let p = db.pending_embeddings(1).unwrap();
        db.store_embeddings(&[(p[0].0, p[0].1.clone(), vec![0.0; 384])])
            .unwrap();
        assert_eq!(count(&db, "select count(*) from vec"), 1);
        db.remove_file("a.jsonl").unwrap();
        assert_eq!(count(&db, "select count(*) from messages"), 0);
        assert_eq!(count(&db, "select count(*) from sessions"), 0);
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_words where fts_words match 'keepalive'"
            ),
            0
        );
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_tri where fts_tri match 'keepalive'"
            ),
            0
        );
        assert_eq!(count(&db, "select count(*) from vec"), 0);
    }

    #[test]
    fn session_rows_title_fallback() {
        let mut db = Db::open_in_memory().unwrap();
        load(&mut db, "-home-u-proj/aaaa.jsonl", "a.jsonl");
        load(&mut db, "-home-u-other/bbbb.jsonl", "b.jsonl");
        let rows = db.session_rows(&["bbbb".into(), "aaaa".into()]).unwrap();
        assert_eq!(rows[0].id, "bbbb");
        assert_eq!(rows[0].title, "Deploy the gamma build");
        assert_eq!(rows[0].updated_at, "2026-12-01T09:00:01Z");
        assert_eq!(rows[1].title, "PlayPort reconnect debugging");
        assert_eq!(rows[1].cwd.as_deref(), Some("/home/u/proj"));
    }

    #[test]
    fn pending_then_stored() {
        let mut db = Db::open_in_memory().unwrap();
        load(&mut db, "-home-u-proj/aaaa.jsonl", "a.jsonl");
        let p = db.pending_embeddings(10).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(db.pending_count().unwrap(), 3);
        db.store_embeddings(&[(p[0].0, p[0].1.clone(), vec![0.0; 384])])
            .unwrap();
        assert_eq!(db.pending_embeddings(10).unwrap().len(), 2);
        assert_eq!(db.pending_count().unwrap(), 2);
    }

    #[test]
    fn late_store_from_other_connection_leaves_no_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("i.db");
        let (mut a, mut b) = (Db::open(&p).unwrap(), Db::open(&p).unwrap());
        let mut s = load(&mut a, "-home-u-proj/aaaa.jsonl", "a.jsonl");
        load(&mut a, "-home-u-other/bbbb.jsonl", "b.jsonl");
        let pending = a.pending_embeddings(100).unwrap();
        assert_eq!(pending.len(), 5);
        // B re-indexes aaaa: its rows go away, new ones get new rowids
        s.msgs[1].text = "changed".into();
        b.replace_session("a.jsonl", 2, 2, &s).unwrap();
        let rows: Vec<_> = pending
            .iter()
            .map(|(r, t)| (*r, t.clone(), vec![0.5; 384]))
            .collect();
        a.store_embeddings(&rows).unwrap();
        a.store_embeddings(&rows).unwrap(); // a second late store is no UNIQUE error
        let orphans = "select count(*) from vec where rowid not in (select rowid from messages)";
        assert_eq!(count(&a, orphans), 0);
        assert_eq!(count(&a, "select count(*) from vec"), 2);
        assert!(crate::search::search(&a, "keepalive", Some(&[0.5; 384]), 50).is_ok());
    }

    #[test]
    fn rebuilds_on_version_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("i.db");
        {
            let c = rusqlite::Connection::open(&p).unwrap();
            c.execute_batch("create table sessions(x); pragma user_version=0;")
                .unwrap();
        }
        let db = Db::open(&p).unwrap();
        let v: i64 = db
            .conn
            .query_row("pragma user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, 1);
        assert_eq!(
            count(
                &db,
                "select count(*) from pragma_table_info('sessions') where name='file'"
            ),
            1
        );
    }

    #[test]
    fn replace_leaves_no_stale_fts_rows() {
        let mut db = Db::open_in_memory().unwrap();
        let mut s = load(&mut db, "-home-u-proj/aaaa.jsonl", "a.jsonl");
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_words where fts_words match 'keepalive'"
            ),
            1
        );
        s.msgs[1].text = "newword only".into();
        db.replace_session("a.jsonl", 2, 2, &s).unwrap();
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_words where fts_words match 'keepalive'"
            ),
            0
        );
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_tri where fts_tri match 'keepalive'"
            ),
            0
        );
        assert_eq!(
            count(
                &db,
                "select count(*) from fts_words where fts_words match 'newword'"
            ),
            1
        );
    }
}
