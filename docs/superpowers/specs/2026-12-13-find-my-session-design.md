# find-my-session — design

Date: 2026-12-13 · Status: draft, awaiting approval

## Intent

Find a past Claude Code session from a vague memory of it ("that time CarPlay
reconnect stalled") and jump straight back into it with `claude --resume`.
Terminal UI, fully local, fast enough to search as you type.

**Success:** type a few words, see the right session in the top few results,
confirm it from the surrounding messages, press Enter, and be back in that
conversation in the right folder.

## Goals

- Hybrid search: exact keywords (names, paths, error strings) **and** meaning.
- Results update live while typing.
- A context pane: the matching message plus the messages just before and after.
- Enter resumes the session in the folder it ran in.
- New and changed sessions are picked up automatically, with no manual re-index.
- Searches all history, not a recent window.

## Non-goals (v1)

- A windowed GUI (terminal only).
- Editing, deleting, exporting or renaming sessions.
- claude.ai, desktop app or other agents (Codex, OpenCode…).
- Searching tool output, file contents, thinking blocks.
- Spelling correction (meaning search covers most typos; add later if missed).
- Subagent transcripts (`<session>/subagents/*.jsonl`) as separate results:
  they can't be resumed on their own. *(Our call; their text could later be
  folded into the parent session's hits.)*

## Anti-goals

- **Every session matching every query.** This is the failure in ccsearch
  issue #6: Claude Code inserts memory, CLAUDE.md, skills and hook output into
  every session. All injected text must be stripped before indexing.
- A slow start. The UI must be usable immediately on the existing index, even
  while re-indexing runs.
- Needing a server, daemon, Ollama, a GPU or network access after the
  one-time model download.

## Data (measured on this machine, 2026-12-13)

- `~/.claude/projects/<encoded-folder>/<session-id>.jsonl`: 156 sessions
  (1.7 GB incl. subagents, almost all tool output and metadata).
- 154/156 sessions carry `cwd` on their records; the folder name is a lossy
  encoding (`/` and `.` → `-`), used only as a fallback.
- Indexable text: ~7k messages, ~4 MB.
- Records of interest: `type` `user` / `assistant`; `message.content` is a
  string or a list of blocks. `ai-title` records carry `aiTitle`.

### What gets indexed

Kept: user `text` (string or `text` blocks) and assistant `text` blocks.

Dropped:
- records with `isMeta`, `isCompactSummary`, `isSidechain`, `isApiErrorMessage`
- blocks `tool_use`, `tool_result`, `thinking`, `image`, `server_tool_use`,
  `advisor_tool_result`
- `<system-reminder>…</system-reminder>` spans inside kept text, and command
  wrappers (`<command-name>`, `<command-message>`, `<command-args>`,
  `<local-command-stdout>`)
- messages left empty after stripping

Unknown record types and fields are ignored, never fatal: the format changes
often.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **Chosen** | **SQLite: FTS5 (two tables, like context-mode) + sqlite-vec + local embedding model, one row per message** | One file, few moving parts; context is "neighbouring rows"; brute-force vectors are milliseconds at this size. |
| | Tantivy + HNSW vector index | Faster at huge scale, but three stores to sync for no gain at ~7k messages. |
| | Fork ccsearch | Same stack, but unmaintained since 2026-03, chunk-level (not message-level) results, indexes injected memory (issue #6). |
| | Keyword-only (context-mode exactly) | No model, but can't find a session without its actual words. Rejected by user. |

## Design

**Language/UI:** Rust, `ratatui` + `crossterm`. Single binary `fms`.

**Storage:** `$XDG_CACHE_HOME/find-my-session/index.db` (default
`~/.cache/...`). Disposable: deleting it just triggers a full rebuild.

Schema:
- `sessions(id PK, file, file_size, file_mtime, cwd, title, started_at, updated_at)`
- `messages(rowid, session_id, seq, role, ts, text)`: `seq` is the order in
  the file, used for context neighbours.
- `fts_words`: FTS5 over `messages.text`, `tokenize='porter unicode61 remove_diacritics 2'`.
- `fts_tri`: FTS5 over `messages.text`, `tokenize='trigram'` (paths, names,
  partial words).
- `vec`: sqlite-vec `vec0` table, one embedding per message (rowid = message
  rowid). Messages longer than the model's window are embedded from their
  first ~512 tokens. *(shortcut: long messages lose meaning past the window;
  split into passages if recall suffers)*

**Embedding model:** via `fastembed` (ONNX Runtime, CPU). Default
`multilingual-e5-small` (384-dim, ~120 MB) because some work may be in
Portuguese. *(Our call; `bge-small-en-v1.5` if everything is English.)*
Downloaded once into the cache dir; if unavailable, search runs keyword-only
and the UI says so.

**Indexing:**
- On start, open the existing index and show the UI immediately.
- A background thread scans `~/.claude/projects/*/*.jsonl`, compares size and
  mtime, and fully re-parses each changed file inside one transaction (delete
  the session's rows, insert new ones). Deleted files lose their rows.
- The UI shows "indexing n/m" and re-runs the current query when it finishes.
- Embedding runs in batches after the text is in, so keyword search works
  first.

**Search (per keystroke, debounced ~80 ms):**
1. Query `fts_words` and `fts_tri` (BM25, top 200 each). The trigram table
   is only used for 3+ char terms. The query is sanitised to FTS5-safe terms
   (prefix match on each).
2. Embed the query and run a top-200 kNN on `vec` (query prefix per model
   convention, e.g. `query:` for e5).
3. Merge the three lists with Reciprocal Rank Fusion, `k = 60`.
4. Group by session: a session's score is its best message's; keep that
   message as the hit; show the number of matching messages.
5. Show the top 50 sessions.

Target: under 50 ms from keystroke to results on this machine.

**UI:**

```
┌ fms ─ carplay reconnect stalls_______________________ indexing 12/156 ┐
├ results ─────────────────────────┬ context ───────────────────────────┤
│> PlayPort reconnect debugging    │ you: the stream dies after a while │
│  nbt-cpnav · 2026-11-28 · 4 hits │ claude: checking the capture log…  │
│  Capture server stalls           │▶you: PlayPort reconnect drops 40s  │
│  ~/src/nbt-cpnav · 2026-11-02    │ claude: the keepalive isn't sent…  │
└──────────────────────────────────┴────────────────────────────────────┘
 ↑↓ select · Enter resume · Tab scroll context · Esc quit
```

- Row: AI title (else first user message, truncated), project folder, last
  activity date, hit count.
- The context pane shows the hit message and 3 messages either side, query
  terms highlighted, and scrolls through the whole session with Tab focus.
- Empty query: most recent sessions first.

**Resume:** on Enter, restore the terminal, then `exec` (replace the process
with) `claude --resume <id>` in the session's `cwd`. If `cwd` is missing,
decode the folder name by trying the `-` → `/` / `.` / `-` splits against
the disk. If no folder exists, the row is marked "folder gone" and Enter shows
that instead of resuming.

## Testing

- Fixture JSONL files (small, hand-written) covering: string vs block content,
  injected `<system-reminder>` memory, meta/sidechain/compact records, tool
  blocks, unknown types.
- **Issue #6 regression:** two fixture sessions share injected memory text; a
  query for a memory-only word must return no results.
- RRF merge and session grouping unit tests.
- Folder-name decoding test against a temp dir.
- Manual: real index on this machine, a few known sessions found in the top 3.

## Left to the builder

Crate versions, module layout, exact key bindings beyond those above, debounce
value, colours, how the "indexing" status is drawn.
