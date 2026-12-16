# find-my-session (`fms`)

A terminal app to find a past Claude Code session and resume it. It indexes your
local sessions (`~/.claude/projects/*/*.jsonl`) into SQLite and searches them by
keyword and by meaning as you type. It shows the matching messages in context,
and Enter runs `claude --resume <id>` in that session's folder.

## Install

```sh
brew tap mvmcjr/tap
brew install mvmcjr/tap/find-my-session
```

Prebuilt binaries for Apple Silicon and x86_64 Linux; the tap tracks releases.
Or build from source:

```sh
cargo install --path .
```

This installs the binary `fms`. `claude` must be on your `PATH`.

The first run downloads the multilingual embedding model (about 120 MB) once.
While it loads, the status line shows `loading model…` and search uses keywords
only. If the model can't be loaded (for example offline), search stays
keyword-only and the status line says `keyword-only: <reason>`.

## Cache

Everything lives in `$XDG_CACHE_HOME/find-my-session` (usually
`~/.cache/find-my-session`):

- `index.db` is the search index. Delete it to rebuild from scratch.
- `models/` holds the embedding model.

Only one `fms` updates the index at a time. A second `fms` started meanwhile
still searches but doesn't index; its status says `index busy (another fms)`.

## Keys

| Key | Action |
|---|---|
| type / Backspace | edit the query (empty query lists recent sessions) |
| ↑ ↓ | select a session, or scroll the context when it has focus |
| Tab | give the context pane focus and show the whole session; Tab again goes back |
| Enter | resume the selected session in its folder |
| Esc, Ctrl-C | quit |

## Environment

- `FMS_PROJECTS=<dir>` reads sessions from `<dir>` instead of `~/.claude/projects`.
- `FMS_OFFLINE=1` skips the model (keyword-only).

## Tests

```sh
cargo test                  # unit tests and end-to-end tests (fake `claude`, temp dirs)
cargo test -- --ignored     # model tests; download the model once
```
