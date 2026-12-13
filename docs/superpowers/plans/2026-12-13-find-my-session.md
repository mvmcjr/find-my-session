# find-my-session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Rust terminal app, `fms`, that searches local Claude Code sessions by keyword and meaning as you type, shows the hit in context, and resumes the chosen session with `claude --resume`.

**Architecture:** JSONL sessions are parsed into one row per human/assistant message (injected text stripped) and stored in one SQLite file with two FTS5 tables and a sqlite-vec table. A background thread keeps the index in sync and embeds new messages; the ratatui UI queries all three, fuses with RRF, groups by session and, on Enter, execs `claude --resume` in the session's folder.

**Tech Stack:** Rust 2021, rusqlite 0.44 (`bundled`), sqlite-vec 0.1.9, fastembed 7.8 (default ONNX features), ratatui 0.30, crossterm 0.29, serde_json 1, anyhow 1, dirs 7. Dev: tempfile 3, portable-pty 0.9, vt100 0.18 (e2e). (All verified to build together on this machine, 2026-12-13.)

**Spec:** `docs/superpowers/specs/2026-12-13-find-my-session-design.md`

## Global Constraints

- Binary name `fms`; crate name `find-my-session`.
- Sessions root: `~/.claude/projects/*/*.jsonl` only, one level deep. Subagent files (`*/<id>/subagents/*.jsonl`) are never read.
- Index file: `$XDG_CACHE_HOME/find-my-session/index.db` (`dirs::cache_dir()`); model cache: `<same dir>/models`.
- Schema version via `PRAGMA user_version = 1`; a different version means drop everything and rebuild.
- Embedding model: `fastembed::EmbeddingModel::MultilingualE5Small`, 384 dims; prefix `"query: "` for queries and `"passage: "` for messages.
- Keyword tables: `tokenize='porter unicode61 remove_diacritics 2'` and `tokenize='trigram'`.
- Each ranked list is top 200; RRF `k = 60`; the UI shows the top 50 sessions; context radius 3 messages; debounce 80 ms.
- Unknown record types/fields and unparsable lines are skipped, never fatal.
- If the model can't load (offline), search runs keyword-only and the status line says `keyword-only: <reason>`.
- Test hooks (the only env vars `fms` reads besides XDG): `FMS_PROJECTS` overrides the sessions root; `FMS_OFFLINE=1` skips loading the model (status `keyword-only: offline`). *(shortcut: env vars instead of CLI flags; add flags if users need them)*
- Session ids from file stems are passed to `claude` as a separate argv element, never through a shell.

## Review Focus

1. **The last line of a session being written right now is truncated.** It should be skipped and the rest indexed (Task 1: `skips_truncated_last_line`).
2. **Queries with FTS5 syntax** (`"`, `(`, `-`, `:`, `*`, `AND`, `NEAR`) should be treated as plain words, never error (Task 3: `fts_syntax_is_literal`).
3. **pt-BR accents:** `conexao` should find `conexão` and the other way round (Task 3: `accents_fold`).
4. **No network on first run:** the UI should still open and search by keyword (Task 4: `search_without_vectors`, Task 7 manual check).
5. **An index left by an older build** (different `user_version`) should be rebuilt, not crash (Task 2: `rebuilds_on_version_mismatch`).

## File Structure

```
Cargo.toml
src/main.rs      wiring: paths, open db, spawn indexer, run UI, exec resume
src/lib.rs       pub mod parse; db; search; embed; index; resume; tui;
src/parse.rs     JSONL file -> Session (clean messages, cwd, title)
src/db.rs        SQLite schema, writes, reads for search/UI
src/search.rs    FTS query building, RRF, grouping into hits
src/embed.rs     fastembed wrapper with e5 prefixes
src/index.rs     sync files <-> db, embed pending, progress events
src/resume.rs    pick the folder to resume in, exec claude
src/tui.rs       ratatui app
tests/fixtures/projects/-home-u-proj/aaaa.jsonl
tests/fixtures/projects/-home-u-other/bbbb.jsonl
```

---

### Task 1: Scaffold + parser

**Files:**
- Create: `Cargo.toml`, `src/lib.rs`, `src/main.rs` (stub `fn main(){}`), `src/parse.rs`, both fixtures, `.gitignore` (`/target`)
- Test: `src/parse.rs` (`#[cfg(test)]`)

**Interfaces:**
- Produces:
  ```rust
  pub struct Msg { pub seq: i64, pub role: String /* "user"|"assistant" */, pub ts: String, pub text: String }
  pub struct Session { pub id: String, pub project_dir: String, pub cwd: Option<String>, pub title: Option<String>, pub msgs: Vec<Msg> }
  pub fn parse_session(path: &Path) -> anyhow::Result<Session>
  pub fn clean_text(s: &str) -> String
  ```
  `id` = file stem; `project_dir` = parent folder name; `cwd` = first record's `cwd` found; `title` = last `ai-title` record's `aiTitle`; `seq` = 0-based index among *kept* messages (so neighbours are contiguous).

- [ ] **Step 1: Write fixtures.** `tests/fixtures/projects/-home-u-proj/aaaa.jsonl`, one JSON object per line, exactly:

```
{"type":"user","cwd":"/home/u/proj","timestamp":"2026-11-01T10:00:00Z","message":{"role":"user","content":"<system-reminder>MEMORY zebracorn always use pnpm</system-reminder>How do I fix the PlayPort reconnect?"}}
{"type":"assistant","timestamp":"2026-11-01T10:00:01Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"secretthought"},{"type":"text","text":"The keepalive is not sent."},{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls toolonlyword"}}]}}
{"type":"user","timestamp":"2026-11-01T10:00:02Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"toolonlyword"}]}}
{"type":"user","isMeta":true,"timestamp":"2026-11-01T10:00:03Z","message":{"role":"user","content":"metaword"}}
{"type":"user","timestamp":"2026-11-01T10:00:04Z","message":{"role":"user","content":"<command-name>/clear</command-name><command-message>clear</command-message><command-args></command-args>"}}
{"type":"ai-title","aiTitle":"PlayPort reconnect debugging","sessionId":"aaaa"}
{"type":"some-future-type","x":1}
{"type":"user","timestamp":"2026-11-01T10:00:05Z","message":{"role":"user","content":"conexão caiu de novo"}}
{"type":"user","isCompactSummary":true,"timestamp":"2026-11-01T10:00:06Z","message":{"role":"user","content":"compactword"}}
{"type":"user","message":{"rol
```

`tests/fixtures/projects/-home-u-other/bbbb.jsonl` (no `cwd` anywhere):

```
{"type":"user","timestamp":"2026-12-01T09:00:00Z","message":{"role":"user","content":[{"type":"text","text":"<system-reminder>MEMORY zebracorn always use pnpm</system-reminder>"},{"type":"text","text":"Deploy the gamma build"}]}}
{"type":"assistant","timestamp":"2026-12-01T09:00:01Z","message":{"role":"assistant","content":[{"type":"text","text":"Done, gamma is live."}]}}
```

- [ ] **Step 2: Write failing tests** in `src/parse.rs`. Put `fx` in `#[cfg(test)] pub mod testutil` in `src/lib.rs` (shared by later tasks):

```rust
// src/lib.rs testutil
pub fn fx(p: &str) -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/projects").join(p) }

#[test] fn keeps_only_human_and_assistant_text() {
    let s = parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
    let t: Vec<(&str,&str)> = s.msgs.iter().map(|m| (m.role.as_str(), m.text.as_str())).collect();
    assert_eq!(t, vec![("user","How do I fix the PlayPort reconnect?"),("assistant","The keepalive is not sent."),("user","conexão caiu de novo")]);
    assert_eq!(s.msgs.iter().map(|m| m.seq).collect::<Vec<_>>(), vec![0,1,2]);
}
#[test] fn session_metadata() {
    let s = parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
    assert_eq!((s.id.as_str(), s.project_dir.as_str()), ("aaaa","-home-u-proj"));
    assert_eq!(s.cwd.as_deref(), Some("/home/u/proj"));
    assert_eq!(s.title.as_deref(), Some("PlayPort reconnect debugging"));
    assert_eq!(parse_session(&fx("-home-u-other/bbbb.jsonl")).unwrap().cwd, None);
}
#[test] fn skips_truncated_last_line() { assert!(parse_session(&fx("-home-u-proj/aaaa.jsonl")).is_ok()); }
#[test] fn strips_injected_blocks_in_block_content() {
    let s = parse_session(&fx("-home-u-other/bbbb.jsonl")).unwrap();
    assert_eq!(s.msgs[0].text, "Deploy the gamma build");
}
#[test] fn clean_text_strips_all_tags() {
    assert_eq!(clean_text("a<system-reminder>x\ny</system-reminder>b<local-command-stdout>z</local-command-stdout>"), "ab");
}
```

- [ ] **Step 3:** Run `cargo test parse`. Expected: compile errors (functions missing).

- [ ] **Step 4: Implement `parse_session` and `clean_text`.**
  - Read lines with `BufRead`; skip lines that fail `serde_json::from_str::<Value>`.
  - Skip records whose `type` isn't `user`/`assistant`, or with any of `isMeta`, `isCompactSummary`, `isSidechain`, `isApiErrorMessage` = true. `ai-title` is read for the title only.
  - Content is either a string or an array; keep only `{"type":"text"}` blocks, joining them with `\n`.
  - `clean_text` removes every `<TAG>…</TAG>` span for TAG in `["system-reminder","command-name","command-message","command-args","local-command-stdout","local-command-stderr","local-command-caveat"]` (unclosed tag: drop to the end), then trims. Drop messages that are empty after cleaning.

- [ ] **Step 5:** Run `cargo test parse`. Expected: 5 passed.
- [ ] **Step 6:** `git add -A && git commit -m "feat: session parser with injected-text stripping"`

---

### Task 2: Database

**Files:** Create `src/db.rs`. Test: `#[cfg(test)]` in it.

**Interfaces:**
- Consumes: `parse::{Session, Msg}`.
- Produces:
  ```rust
  pub struct Db { pub conn: rusqlite::Connection }
  pub struct CtxMsg { pub rowid: i64, pub role: String, pub text: String, pub is_hit: bool }
  pub struct SessionRow { pub id: String, pub title: String /* aiTitle, else first user msg ≤80 chars */, pub cwd: Option<String>, pub project_dir: String, pub updated_at: String /* max msg ts */ }
  impl Db {
    pub fn open(path: &Path) -> Result<Db>;          // registers sqlite-vec once (std::sync::Once + sqlite3_auto_extension), WAL, schema, version check
    pub fn open_in_memory() -> Result<Db>;
    pub fn file_states(&self) -> Result<HashMap<String,(i64,i64)>>;   // file path -> (size, mtime)
    pub fn replace_session(&mut self, file: &str, size: i64, mtime: i64, s: &Session) -> Result<()>; // one transaction
    pub fn remove_file(&mut self, file: &str) -> Result<()>;
    pub fn session_rows(&self, ids: &[String]) -> Result<Vec<SessionRow>>;   // same order as ids
    pub fn recent(&self, limit: usize) -> Result<Vec<(String, i64)>>;       // (session_id, its last msg rowid), newest first
    pub fn context(&self, msg_rowid: i64, radius: i64) -> Result<Vec<CtxMsg>>;
    pub fn pending_embeddings(&self, limit: usize) -> Result<Vec<(i64,String)>>;  // messages with no vec row
    pub fn store_embeddings(&mut self, rows: &[(i64, Vec<f32>)]) -> Result<()>;
  }
  ```
- Schema (exact):
  ```sql
  CREATE TABLE sessions(id TEXT PRIMARY KEY, file TEXT UNIQUE NOT NULL, file_size INT, file_mtime INT, project_dir TEXT, cwd TEXT, title TEXT);
  CREATE TABLE messages(rowid INTEGER PRIMARY KEY, session_id TEXT NOT NULL, seq INT, role TEXT, ts TEXT, text TEXT);
  CREATE INDEX messages_session ON messages(session_id, seq);
  CREATE VIRTUAL TABLE fts_words USING fts5(text, content='messages', content_rowid='rowid', tokenize='porter unicode61 remove_diacritics 2');
  CREATE VIRTUAL TABLE fts_tri   USING fts5(text, content='messages', content_rowid='rowid', tokenize='trigram');
  CREATE VIRTUAL TABLE vec USING vec0(embedding float[384]);
  ```
  External-content FTS: insert and delete the FTS rows explicitly in `replace_session`/`remove_file` (`INSERT INTO fts_x(fts_x, rowid, text) VALUES('delete', …)`), and delete `vec` rows too. Embeddings are stored as little-endian f32 bytes (`zerocopy` is not needed; `f32::to_le_bytes`).

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn replace_is_idempotent_and_context_is_ordered() {
    let mut db = Db::open_in_memory().unwrap();
    let s = crate::parse::parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
    db.replace_session("a.jsonl", 1, 1, &s).unwrap();
    db.replace_session("a.jsonl", 2, 2, &s).unwrap();
    let n: i64 = db.conn.query_row("select count(*) from messages", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 3);
    let (_, last) = db.recent(10).unwrap()[0].clone();
    let ctx = db.context(last, 3).unwrap();
    assert_eq!(ctx.len(), 3);
    assert!(ctx[2].is_hit && ctx[2].text == "conexão caiu de novo");
    assert_eq!(db.file_states().unwrap()["a.jsonl"], (2, 2));
}
#[test] fn remove_file_deletes_everything() { /* replace then remove_file; messages, sessions, fts_words rows = 0 */ }
#[test] fn session_rows_title_fallback() {
    // bbbb has no aiTitle -> title == "Deploy the gamma build"; aaaa -> "PlayPort reconnect debugging"
}
#[test] fn pending_then_stored() {
    // after replace: pending_embeddings(10).len()==3; store one vec![0.0;384]; then len()==2
}
#[test] fn rebuilds_on_version_mismatch() {
    let dir = tempfile::tempdir().unwrap(); let p = dir.path().join("i.db");
    { let c = rusqlite::Connection::open(&p).unwrap(); c.execute_batch("create table sessions(x); pragma user_version=0;").unwrap(); }
    let db = Db::open(&p).unwrap();
    let v: i64 = db.conn.query_row("pragma user_version", [], |r| r.get(0)).unwrap();
    assert_eq!(v, 1);
}
```
(Task 1 already put the `fx` helper in `#[cfg(test)] pub mod testutil` in `lib.rs`; use it.)

- [ ] **Step 2:** `cargo test db` → fails to compile.
- [ ] **Step 3:** Implement `Db` per the interface. On version mismatch, drop all tables listed in the schema (and any others found in `sqlite_master`) and recreate.
- [ ] **Step 4:** `cargo test db` → 5 passed.
- [ ] **Step 5:** Commit `feat: sqlite index with fts5 and sqlite-vec`.

---

### Task 3: Keyword search, RRF, grouping

**Files:** Create `src/search.rs`.

**Interfaces:**
- Consumes: `Db` (Task 2).
- Produces:
  ```rust
  pub struct Hit { pub session_id: String, pub msg_rowid: i64, pub score: f64, pub hits: usize }
  pub fn fts_query(q: &str, min_len: usize, prefix: bool) -> Option<String>; // each word (split on non-alphanumeric) with len >= min_len -> "\"word\"*" (or "\"word\"" when !prefix), joined by " AND "; None if no words
  pub fn rrf(lists: &[Vec<i64>], k: f64) -> Vec<(i64, f64)>;   // score = Σ 1/(k + rank+1), sorted desc
  pub fn search(db: &Db, q: &str, qvec: Option<&[f32]>, limit: usize) -> Result<Vec<Hit>>;
  ```
  `search`: `fts_words` with `fts_query(q,1,true)`, `fts_tri` with `fts_query(q,3,false)` (trigram matches substrings already; skip if None), vector list only if `qvec` is Some (Task 4 fills this in; here pass `None`), each `ORDER BY rank LIMIT 200`; `rrf(...,60.0)`; group by session (score = best message's, `msg_rowid` = that message, `hits` = number of fused messages in that session); top `limit`. Empty/whitespace query returns `Ok(vec![])` (the UI shows `recent` instead).

- [ ] **Step 1: Failing tests** (fixture db built from both fixture files via `replace_session`):

```rust
#[test] fn injected_memory_matches_nothing() { assert!(search(&db, "zebracorn", None, 50).unwrap().is_empty()); }   // ccsearch #6 regression
#[test] fn tool_and_thinking_text_not_indexed() { for w in ["toolonlyword","secretthought","metaword","compactword"] { assert!(search(&db, w, None, 50).unwrap().is_empty(), "{w}"); } }
#[test] fn keyword_hits_right_session() { assert_eq!(search(&db, "keepalive", None, 50).unwrap()[0].session_id, "aaaa"); }
#[test] fn stemming() { assert_eq!(search(&db, "reconnecting", None, 50).unwrap()[0].session_id, "aaaa"); }
#[test] fn partial_word_via_trigram() { assert_eq!(search(&db, "eepali", None, 50).unwrap()[0].session_id, "aaaa"); }
#[test] fn accents_fold() {
    assert_eq!(search(&db, "conexao", None, 50).unwrap()[0].session_id, "aaaa");
    assert_eq!(search(&db, "conexão", None, 50).unwrap()[0].session_id, "aaaa");
}
#[test] fn fts_syntax_is_literal() { for q in ["\"", "foo AND (", "-x", "a:b", "NEAR(", "*"] { assert!(search(&db, q, None, 50).is_ok(), "{q}"); } }
#[test] fn rrf_rewards_agreement() {
    let r = rrf(&[vec![1,2,3], vec![3,1]], 60.0);
    assert_eq!(r[0].0, 1); assert_eq!(r[1].0, 3); assert_eq!(r[2].0, 2);
}
#[test] fn groups_by_session() { let h = search(&db, "gamma", None, 50).unwrap(); assert_eq!(h.len(), 1); assert_eq!(h[0].hits, 2); }
```

- [ ] **Step 2:** `cargo test search` → fails.
- [ ] **Step 3:** Implement. Note: `"eepali"*` against the trigram table matches the substring; `remove_diacritics 2` makes `conexão`/`conexao` equal in `fts_words`.
- [ ] **Step 4:** `cargo test search` → 9 passed.
- [ ] **Step 5:** Commit `feat: hybrid keyword search with rrf`.

---

### Task 4: Embeddings + vector leg

**Files:** Create `src/embed.rs`; modify `src/search.rs` (vector list).

**Interfaces:**
- Produces:
  ```rust
  pub const DIM: usize = 384;
  pub struct Embedder(fastembed::TextEmbedding);
  impl Embedder {
    pub fn load(cache_dir: &Path) -> Result<Embedder>;   // InitOptions::new(EmbeddingModel::MultilingualE5Small).with_cache_dir(..).with_show_download_progress(false)
    pub fn query(&mut self, q: &str) -> Result<Vec<f32>>;            // "query: " + q
    pub fn passages(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>; // "passage: " + t, batch 32
  }
  ```
  Vector leg in `search`: `SELECT rowid FROM vec WHERE embedding MATCH ?1 AND k = 200 ORDER BY distance`, query passed as LE f32 bytes.

- [ ] **Step 1: Failing tests:**

```rust
// search.rs
#[test] fn search_without_vectors() { /* db with no vec rows, qvec = Some(&[0.1;384]) -> "keepalive" still returns aaaa first */ }
#[test] fn vector_leg_ranks_nearest() {
    // store unit vectors: msg "Done, gamma is live." -> e0, every other message -> e1; qvec = e0;
    // search(&db, "zzzznomatch", Some(&e0), 50)[0].session_id == "bbbb"
}
// embed.rs — needs the model download, so ignored by default
#[test] #[ignore] fn model_understands_meaning() {
    let mut e = Embedder::load(&std::env::temp_dir().join("fms-model")).unwrap();
    let q = e.query("conexão perdida com o carro").unwrap();
    let p = e.passages(&["PlayPort reconnect drops after 40s".into(), "bake a chocolate cake".into()]).unwrap();
    let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x,y)| x*y).sum::<f32>();
    assert_eq!(q.len(), DIM); assert!(cos(&q,&p[0]) > cos(&q,&p[1]));
}
```

- [ ] **Step 2:** `cargo test` → new tests fail.
- [ ] **Step 3:** Implement `Embedder` and the vector leg.
- [ ] **Step 4:** `cargo test` → all pass; then `cargo test -- --ignored model_understands_meaning` → passes (downloads ~120 MB once).
- [ ] **Step 5:** Commit `feat: multilingual embeddings and vector search`.

---

### Task 5: Indexer

**Files:** Create `src/index.rs`.

**Interfaces:**
- Consumes: `parse_session`, `Db`, `Embedder`.
- Produces:
  ```rust
  pub enum Progress { Files { done: usize, total: usize }, Embeds { done: usize, total: usize }, ModelUnavailable(String), Done }
  pub type SharedEmbedder = Arc<Mutex<Option<Embedder>>>;
  pub fn sync_files(db: &mut Db, root: &Path, on: &mut dyn FnMut(usize, usize)) -> Result<usize>; // returns number of files (re)indexed
  pub fn embed_pending(db: &mut Db, emb: &SharedEmbedder, on: &mut dyn FnMut(usize, usize)) -> Result<()>;
  pub fn spawn(db_path: PathBuf, root: PathBuf, model_dir: PathBuf, offline: bool, emb: SharedEmbedder, tx: Sender<Progress>) -> JoinHandle<()>; // offline: skip the model, send ModelUnavailable("offline")
  ```
  `sync_files`: list `root/*/*.jsonl`; for each whose (size, mtime-secs) differs from `file_states`, `parse_session` + `replace_session` (a parse error skips that file); `remove_file` for stored files no longer on disk. `embed_pending`: loop `pending_embeddings(32)` → lock, `passages`, unlock → `store_embeddings` until empty (lock held per batch only, so UI queries stay responsive). `spawn`: own `Db::open`, `sync_files` (send `Files`), load `Embedder` into the shared slot if empty (on error send `ModelUnavailable(e.to_string())` and skip embedding), `embed_pending` (send `Embeds`), send `Done`.

- [ ] **Step 1: Failing tests** (copy fixtures into a tempdir root):

```rust
#[test] fn indexes_then_skips_unchanged() {
    assert_eq!(sync_files(&mut db, root, &mut |_,_|{}).unwrap(), 2);
    assert_eq!(sync_files(&mut db, root, &mut |_,_|{}).unwrap(), 0);
}
#[test] fn picks_up_appended_message() {
    // append {"type":"user","timestamp":"2026-12-02T00:00:00Z","message":{"role":"user","content":"brandnewword"}} to bbbb (bumps size)
    // sync -> 1; search "brandnewword" -> bbbb
}
#[test] fn forgets_deleted_file() { /* delete aaaa file, sync, search "keepalive" empty */ }
#[test] fn ignores_subagent_files() {
    // create root/-home-u-proj/aaaa/subagents/x.jsonl with a user msg "subagentword"; sync; search empty
}
```

- [ ] **Step 2:** `cargo test index` → fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `cargo test index` → 4 passed.
- [ ] **Step 5:** Commit `feat: incremental indexer`.

---

### Task 6: Resume target

**Files:** Create `src/resume.rs`.

**Interfaces:**
- Produces:
  ```rust
  pub fn resolve_dir(cwd: Option<&str>, project_dir: &str, fs_root: &Path) -> Option<PathBuf>;
  pub fn exec_resume(dir: &Path, session_id: &str) -> std::io::Error; // Command::new("claude").args(["--resume", id]).current_dir(dir).exec()
  ```
  `resolve_dir`: if `cwd` is Some and exists → it. Otherwise decode `project_dir` (leading `-` = root): split on `-` into tokens; depth-first, each next token either starts a new path component (`/tok`) or extends the current one with `-tok` or `.tok`; prune when the partial path (up to the last `/`) doesn't exist under `fs_root`; return the first complete candidate that is an existing directory, preferring new components first. `fs_root` is `/` in production and a tempdir in tests.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn prefers_existing_cwd() { /* cwd = tempdir path -> returns it */ }
#[test] fn decodes_dashes_dots_and_slashes() {
    // create <tmp>/home/u/find-my-session and <tmp>/home/u/.config/x.y
    assert_eq!(resolve_dir(None, "-home-u-find-my-session", tmp), Some(tmp.join("home/u/find-my-session")));
    assert_eq!(resolve_dir(None, "-home-u--config-x-y", tmp), Some(tmp.join("home/u/.config/x.y")));
}
#[test] fn missing_folder_is_none() { assert_eq!(resolve_dir(Some("/nope/gone"), "-nope-gone", tmp), None); }
```
(`--config` decodes because an empty token followed by `config` means `.config`: treat an empty token as "next token is joined with `.`" and add that case to the search.)

- [ ] **Step 2:** `cargo test resume` → fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `cargo test resume` → 3 passed.
- [ ] **Step 5:** Commit `feat: resolve resume folder`.

---

### Task 7: TUI and main

**Files:** Create `src/tui.rs`; replace `src/main.rs`.

**Interfaces:**
- Consumes: everything above.
- Produces: `pub fn run(db: Db, emb: SharedEmbedder, rx: Receiver<Progress>) -> Result<Option<(PathBuf, String)>>` (Some = folder + session id to resume).
- `main`: build paths (Global Constraints, including `FMS_PROJECTS`; `FMS_OFFLINE=1` makes `index::spawn` skip the model and send `ModelUnavailable("offline")`), `create_dir_all`, open `Db`, `SharedEmbedder` = `Arc::new(Mutex::new(None))`, `index::spawn`, `tui::run`; on `Some((dir,id))` print nothing and `exec_resume` (if it returns, print the error and exit 1).

Behaviour (from the spec's mockup):
- Layout: one-line input at top with status at right; `keyword-only: …` stays shown for the whole run once received (`indexing 12/156`, `embedding 300/7000`, `keyword-only: …`, or nothing); results list left 45%; context pane right; key hint line at bottom: `↑↓ select · Enter resume · Tab context · Esc quit`.
- Typing edits the query; after 80 ms without a keystroke, run `search` (embedding the query with `try_lock` on the shared embedder: if busy or None, search with `qvec = None`). Empty query → `recent(50)`.
- Each row: two lines: title, then `<cwd with ~ for $HOME, else project_dir> · <updated_at date> · <n> hits`. If `resolve_dir` is None, append ` · folder gone`.
- Context pane: `db.context(hit.msg_rowid, 3)`, prefix `you:`/`claude:`, hit message marked with `▶` and bold, query words highlighted. Tab moves focus to the pane, where ↑↓ scroll it (loading more with a larger radius is fine); Tab again returns.
- On `Progress::Done`/`Files`, re-run the current query.
- Enter on a resumable row → restore the terminal, return `Some`. On "folder gone" → status line `folder no longer exists`, stay.
- A non-empty query with no hits shows `no matches` in the results pane.
- Esc / Ctrl-C → restore the terminal, return `None`. Restore the terminal on panic too (`ratatui::init`/`ratatui::restore` handle this).

- [ ] **Step 1:** Implement `tui.rs` and `main.rs`.
- [ ] **Step 2:** `cargo build --release` → no errors; `cargo clippy -- -D warnings` → clean; `cargo test` → all pass.
- [ ] **Step 3: Manual check in tmux** against the real `~/.claude/projects`:
  ```bash
  tmux new -d -s fms -x 160 -y 40 ./target/release/fms; sleep 2; tmux capture-pane -pt fms
  ```
  Expected: UI drawn immediately with recent sessions and an `indexing`/`embedding` status. Then `tmux send-keys -t fms 'carplay reconnect'`, wait 1 s, capture: relevant sessions at the top, context pane showing the hit with neighbours. Type a pt-BR phrase and an exact word from a known session and check both are found. Time a warm start and a keystroke (target < 50 ms per search: log `search` duration with `eprintln!` to a file once, then remove it).
- [ ] **Step 4: Offline check:** `XDG_CACHE_HOME=$(mktemp -d) unshare -rn ./target/release/fms` (no network) → UI opens, status `keyword-only: …`, keyword search works.
- [ ] **Step 5: Resume check:** select a session, press Enter → `claude` opens that conversation in its folder (quit it right away).
- [ ] **Step 6:** Commit `feat: tui and resume`.

---

### Task 8: End-to-end tests (real binary in a pseudo-terminal)

**Files:** Create `tests/e2e.rs`, `tests/e2e/harness.rs` (or a `mod harness` in `tests/e2e.rs`).

**Interfaces:**
- Consumes: the built `fms` binary (`env!("CARGO_BIN_EXE_fms")`), the fixtures, `FMS_PROJECTS`, `FMS_OFFLINE`, `XDG_CACHE_HOME`.
- Harness (test-only):
  ```rust
  struct Fms { /* pty master, child, vt100::Parser fed by a reader thread */ }
  impl Fms {
    fn start(env: &Env) -> Fms;                    // 120x30 pty, spawns fms with the Env's vars and PATH = <fake-bin>:$PATH
    fn screen(&self) -> String;                    // parser.screen().contents()
    fn wait_for(&self, needle: &str, timeout: Duration) -> String; // polls every 20 ms; panics with the last screen on timeout
    fn send(&mut self, keys: &str);                // raw bytes: "\r" Enter, "\x1b" Esc, "\t" Tab, "\x1b[B" Down
    fn wait_exit(self, timeout: Duration) -> (i32, String /* final screen */, bool /* alternate screen still active */);
  }
  struct Env { root: TempDir /* projects + cache + fake-bin + work dirs */ }
  fn env_with_fixtures() -> Env;  // copies both fixtures; rewrites aaaa's "cwd":"/home/u/proj" to an existing <root>/work/proj; FMS_OFFLINE=1
  ```
  Fake `claude` (written by `env_with_fixtures`, chmod 755): `#!/bin/sh` that writes `pwd` and `"$@"` (one per line) to `<root>/claude-called` and exits 0.

- [ ] **Step 1: Write the e2e tests** (each uses a fresh `Env`; timeouts 10 s):

```rust
#[test] fn starts_with_recent_sessions_newest_first() {
    let f = Fms::start(&env); let s = f.wait_for("PlayPort reconnect debugging", T);
    assert!(s.find("Deploy the gamma build").unwrap() < s.find("PlayPort reconnect debugging").unwrap());
    assert!(s.contains("keyword-only"));
}
#[test] fn typing_searches_live_and_shows_context() {
    f.send("keepalive"); let s = f.wait_for("▶", T);
    assert!(s.contains("PlayPort reconnect debugging"));
    assert!(s.contains("How do I fix the PlayPort reconnect?"));   // message before the hit
    assert!(s.contains("conexão caiu de novo"));                   // message after the hit
    assert!(!s.contains("Deploy the gamma build"));
}
#[test] fn injected_memory_finds_nothing() { f.send("zebracorn"); f.wait_for("no matches", T); }
#[test] fn accent_insensitive() { f.send("conexao"); f.wait_for("PlayPort reconnect debugging", T); }
#[test] fn enter_resumes_in_session_folder() {
    f.send("keepalive"); f.wait_for("▶", T); f.send("\r");
    let (code, _, alt) = f.wait_exit(T); assert_eq!(code, 0); assert!(!alt);
    let called = std::fs::read_to_string(env.root.path().join("claude-called")).unwrap();
    assert_eq!(called.lines().collect::<Vec<_>>(), vec![env.root.path().join("work/proj").to_str().unwrap(), "--resume", "aaaa"]);
}
#[test] fn folder_gone_does_not_resume() {
    f.send("gamma"); f.wait_for("folder gone", T); f.send("\r");
    f.wait_for("folder no longer exists", T);
    assert!(!env.root.path().join("claude-called").exists());
}
#[test] fn esc_quits_and_restores_terminal() { f.send("\x1b"); let (code, _, alt) = f.wait_exit(T); assert_eq!(code, 0); assert!(!alt); }
#[test] fn second_run_picks_up_new_messages() {
    // run once, Esc; append a user message "brandnewword" to bbbb; run again; send "brandnewword"; wait_for("Deploy the gamma build")
}
#[test] fn rapid_typing_settles_on_final_query() {
    f.send("zebracorn"); f.send(&"\x7f".repeat(9)); f.send("keepalive");  // backspace x9
    f.wait_for("PlayPort reconnect debugging", T);
}
#[test] #[ignore] fn meaning_search_crosses_languages() {
    // FMS_OFFLINE unset, XDG_CACHE_HOME=<persistent dir under target/> so the model downloads once;
    // wait until the status no longer shows "embedding"; send "conexão perdida com o carro" -> "PlayPort reconnect debugging" listed first
}
```

- [ ] **Step 2:** `cargo test --test e2e` → all non-ignored pass (they fail first if any Task 7 behaviour is missing; fix in `src/`, not in the test).
- [ ] **Step 3:** `cargo test --test e2e -- --ignored` → passes (downloads the model once).
- [ ] **Step 4:** Full suite `cargo test && cargo clippy --all-targets -- -D warnings` → clean.
- [ ] **Step 5:** Commit `test: end-to-end tests in a pseudo-terminal`.
