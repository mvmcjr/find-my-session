use crate::db::{CtxMsg, Db, SessionRow};
use crate::index::{Progress, SharedEmbedder};
use crate::resume::resolve_dir;
use crate::search::search;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::Frame;
use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

const DEBOUNCE: Duration = Duration::from_millis(80);

pub struct Item {
    pub row: SessionRow,
    pub msg_rowid: i64,
    /// keyword-matched messages; `None` in the recent list
    pub hits: Option<usize>,
    pub dir: Option<PathBuf>,
}

pub struct App {
    pub query: String,
    pub items: Vec<Item>,
    pub sel: usize,
    pub ctx: Vec<CtxMsg>,
    pub ctx_focus: bool,
    /// rows scrolled relative to the hit message, which is shown at the top
    pub ctx_scroll: i16,
    pub last_input: Option<Instant>,
    pub progress: String,
    pub kw_only: Option<String>,
    pub index_err: Option<String>,
    /// another fms holds the index lock
    pub busy: bool,
    pub msg: Option<String>,
    /// resolve_dir results per session id: it can stat dead network mounts (~0.7 s each)
    dirs: HashMap<String, Option<PathBuf>>,
    /// valid range of `ctx_scroll`, recorded by the last draw
    ctx_bounds: Cell<(i16, i16)>,
}

pub enum Enter {
    Resume(PathBuf, String, String),
    Stay,
}

impl Default for App {
    fn default() -> Self {
        App::new()
    }
}

impl App {
    pub fn new() -> App {
        App {
            query: String::new(),
            items: vec![],
            sel: 0,
            ctx: vec![],
            ctx_focus: false,
            ctx_scroll: 0,
            last_input: None,
            progress: String::new(),
            kw_only: None,
            index_err: None,
            busy: false,
            msg: None,
            dirs: HashMap::new(),
            ctx_bounds: Cell::new((0, 0)),
        }
    }
    pub fn type_char(&mut self, c: char, now: Instant) {
        self.query.push(c);
        self.last_input = Some(now);
    }
    pub fn backspace(&mut self, now: Instant) {
        if self.query.pop().is_some() {
            self.last_input = Some(now);
        }
    }
    /// True once, 80 ms after the last keystroke.
    pub fn take_due(&mut self, now: Instant) -> bool {
        let due = self
            .last_input
            .is_some_and(|t| now.duration_since(t) >= DEBOUNCE);
        if due {
            self.last_input = None;
        }
        due
    }
    /// True if a debounced query was still pending; clears it so the caller can search now.
    pub fn take_pending(&mut self) -> bool {
        self.last_input.take().is_some()
    }
    pub fn set_items(&mut self, items: Vec<Item>) {
        let keep = self.items.get(self.sel).map(|i| i.row.id.clone());
        self.items = items;
        self.sel = keep
            .and_then(|id| self.items.iter().position(|i| i.row.id == id))
            .unwrap_or(self.sel)
            .min(self.items.len().saturating_sub(1));
    }
    /// Applies a search result; on error keeps the old list and reports it.
    /// A `new_query` selects the top hit; a rerun keeps the selected session.
    pub fn apply_search(&mut self, r: Result<Vec<Item>>, new_query: bool) {
        match r {
            Ok(items) if new_query => {
                self.items = items;
                self.sel = 0;
                self.ctx_scroll = 0;
            }
            Ok(items) => self.set_items(items),
            Err(e) => self.msg = Some(format!("search error: {e}")),
        }
    }
    pub fn scroll_ctx(&mut self, d: i16) {
        let (lo, hi) = self.ctx_bounds.get();
        self.ctx_scroll = (self.ctx_scroll + d).clamp(lo, hi.max(lo));
    }
    pub fn move_sel(&mut self, delta: isize) {
        let max = self.items.len().saturating_sub(1) as isize;
        self.sel = (self.sel as isize + delta).clamp(0, max) as usize;
    }
    /// `resolve` re-checks the selected row's folder, so a stale answer can't stick.
    pub fn enter(&mut self, resolve: &dyn Fn(&SessionRow) -> Option<PathBuf>) -> Enter {
        if let Some(i) = self.items.get_mut(self.sel) {
            i.dir = resolve(&i.row);
            self.dirs.insert(i.row.id.clone(), i.dir.clone());
        }
        match self.items.get(self.sel) {
            Some(Item {
                dir: Some(d), row, ..
            }) => Enter::Resume(d.clone(), row.id.clone(), row.title.clone()),
            Some(_) => {
                self.msg = Some("folder no longer exists".into());
                Enter::Stay
            }
            None => Enter::Stay,
        }
    }
    fn on_progress(&mut self, p: Progress) -> bool {
        // true when results may have changed (new files indexed, or all work done)
        let rerun = matches!(p, Progress::Files { .. } | Progress::Done);
        match p {
            Progress::Files { done, total } => self.progress = format!("indexing {done}/{total}"),
            Progress::Embeds { done, total } => self.progress = format!("embedding {done}/{total}"),
            Progress::ModelUnavailable(r) => self.kw_only = Some(r),
            Progress::Busy => self.busy = true,
            Progress::Error(e) => self.index_err = Some(e),
            Progress::LoadingModel => self.progress = "loading model…".into(),
            Progress::Done => self.progress.clear(),
        }
        rerun
    }
    /// Copy-pasteable resume line for the selected row; no `cd` if its folder no longer resolves.
    fn resume_cmd(&self) -> Option<String> {
        let i = self.items.get(self.sel)?;
        let cmd = format!("claude --resume {}", i.row.id);
        Some(match &i.dir {
            Some(d) => format!("cd {} && {cmd}", d.display()),
            None => cmd,
        })
    }
    fn status(&self) -> String {
        self.msg
            .clone()
            .or_else(|| self.index_err.as_ref().map(|e| format!("index error: {e}")))
            .or_else(|| self.busy.then(|| "index busy (another fms)".into()))
            .or_else(|| self.kw_only.as_ref().map(|r| format!("keyword-only: {r}")))
            .unwrap_or_else(|| self.progress.clone())
    }
}

/// OSC 2 escape that sets the terminal tab title; strips control chars (ESC, BEL, newlines, …)
/// so a title can't break out of the escape, and caps at 64 chars. An empty title restores
/// the terminal's default.
fn osc_title(t: &str) -> String {
    let t: String = t.chars().filter(|c| !c.is_control()).take(64).collect();
    format!("\x1b]2;{t}\x07")
}

/// Best effort: if stdout is gone there is nothing to do about it.
fn set_title(t: &str) {
    let mut out = std::io::stdout();
    let _ = write!(out, "{}", osc_title(t));
    let _ = out.flush();
}

fn query_items(
    db: &Db,
    emb: &SharedEmbedder,
    q: &str,
    dirs: &mut HashMap<String, Option<PathBuf>>,
) -> Result<Vec<Item>> {
    let found: Vec<(String, i64, Option<usize>)> = if q.trim().is_empty() {
        db.recent(50)?
            .into_iter()
            .map(|(s, r)| (s, r, None))
            .collect()
    } else {
        let qvec = emb
            .try_lock()
            .ok()
            .and_then(|mut g| g.as_mut().and_then(|e| e.query(q).ok()));
        search(db, q, qvec.as_deref(), 50)?
            .into_iter()
            .map(|h| (h.session_id, h.msg_rowid, Some(h.hits)))
            .collect()
    };
    let ids: Vec<String> = found.iter().map(|f| f.0.clone()).collect();
    let mut rows: HashMap<_, _> = db
        .session_rows(&ids)?
        .into_iter()
        .map(|r| (r.id.clone(), r))
        .collect();
    Ok(found
        .into_iter()
        .filter_map(|(id, msg_rowid, hits)| {
            let row = rows.remove(&id)?;
            let dir = dirs
                .entry(id)
                .or_insert_with(|| {
                    resolve_dir(row.cwd.as_deref(), &row.project_dir, Path::new("/"))
                })
                .clone();
            Some(Item {
                row,
                msg_rowid,
                hits,
                dir,
            })
        })
        .collect())
}

/// `new_query`: the typed query changed (select the top hit); else a rerun for new index data.
fn refresh(db: &Db, emb: &SharedEmbedder, a: &mut App, new_query: bool) {
    let r = query_items(db, emb, &a.query, &mut a.dirs);
    a.apply_search(r, new_query);
    load_ctx(db, a);
}

/// Searches the typed query once it is due: `Some(now)` after the debounce, `None` at once (Enter).
fn search_typed(db: &Db, emb: &SharedEmbedder, a: &mut App, now: Option<Instant>) -> bool {
    let due = match now {
        Some(t) => a.take_due(t),
        None => a.take_pending(),
    };
    if due {
        refresh(db, emb, a, true);
    }
    due
}

fn toggle_focus(db: &Db, a: &mut App) {
    a.ctx_focus = !a.ctx_focus;
    a.ctx_scroll = 0;
    load_ctx(db, a);
}

/// Hit ± 3 messages, or the whole session while the pane has focus; keeps the scroll while the hit stays.
fn load_ctx(db: &Db, a: &mut App) {
    let hit = a.items.get(a.sel).map(|i| i.msg_rowid);
    if a.ctx.iter().find(|m| m.is_hit).map(|m| m.rowid) != hit {
        a.ctx_scroll = 0;
    }
    let radius = if a.ctx_focus { i32::MAX.into() } else { 3 };
    a.ctx = hit
        .and_then(|h| db.context(h, radius).ok())
        .unwrap_or_default();
}

/// Runs the UI; `Some((folder, session id, title))` means resume that session.
/// Quitting with Esc/Ctrl-C prints the selected session's resume command to stdout.
pub fn run(
    db: Db,
    emb: SharedEmbedder,
    rx: Receiver<Progress>,
) -> Result<Option<(PathBuf, String, String)>> {
    let mut term = ratatui::init();
    let mut quit = None;
    let r = event_loop(&mut term, &db, &emb, &rx, &mut quit);
    ratatui::restore();
    // some terminals restore the saved title when the alt screen exits, so set it again:
    // the resumed session's name carries into claude, Esc gives the shell its default back
    match &r {
        Ok(Some((_, _, t))) => set_title(t),
        _ => set_title(""),
    }
    if let Some(cmd) = quit {
        println!("{cmd}"); // copyable resume command (Esc/Ctrl-C)
    }
    r
}

fn event_loop(
    term: &mut ratatui::DefaultTerminal,
    db: &Db,
    emb: &SharedEmbedder,
    rx: &Receiver<Progress>,
    // on Esc/Ctrl-C: the resume command to print after the terminal is restored
    quit_cmd: &mut Option<String>,
) -> Result<Option<(PathBuf, String, String)>> {
    let mut a = App::new();
    term.draw(|f| draw(f, &a))?; // first paint before any slow work
    refresh(db, emb, &mut a, false);
    let mut title = String::new();
    loop {
        term.draw(|f| draw(f, &a))?;
        // the tab title follows the selection (search, Up/Down, first refresh)
        let cur = a
            .items
            .get(a.sel)
            .map_or("", |i| i.row.title.as_str())
            .to_owned();
        if cur != title {
            title = cur;
            set_title(&title);
        }
        let wait = a.last_input.map_or(Duration::from_millis(100), |t| {
            DEBOUNCE.saturating_sub(t.elapsed())
        });
        if event::poll(wait)? {
            if let Event::Key(k) = event::read()? {
                if k.kind != KeyEventKind::Press {
                    continue;
                }
                a.msg = None;
                let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
                match k.code {
                    KeyCode::Esc => {
                        *quit_cmd = a.resume_cmd();
                        return Ok(None);
                    }
                    KeyCode::Char('c') if ctrl => {
                        *quit_cmd = a.resume_cmd();
                        return Ok(None);
                    }
                    KeyCode::Enter => {
                        search_typed(db, emb, &mut a, None); // Enter must act on the typed query, not the stale list
                        let r = |row: &SessionRow| {
                            resolve_dir(row.cwd.as_deref(), &row.project_dir, Path::new("/"))
                        };
                        if let Enter::Resume(d, id, t) = a.enter(&r) {
                            return Ok(Some((d, id, t)));
                        }
                    }
                    KeyCode::Tab => toggle_focus(db, &mut a),
                    KeyCode::Up | KeyCode::Down => {
                        let d = if k.code == KeyCode::Up { -1 } else { 1 };
                        if a.ctx_focus {
                            a.scroll_ctx(d as i16);
                        } else {
                            a.move_sel(d);
                            load_ctx(db, &mut a);
                        }
                    }
                    KeyCode::Backspace => a.backspace(Instant::now()),
                    KeyCode::Char(c) if !ctrl => a.type_char(c, Instant::now()),
                    _ => {}
                }
            }
        }
        search_typed(db, emb, &mut a, Some(Instant::now()));
        let mut rerun = false;
        while let Ok(p) = rx.try_recv() {
            rerun |= a.on_progress(p);
        }
        if rerun && a.last_input.is_none() {
            refresh(db, emb, &mut a, false);
        }
    }
}

fn short_dir(i: &Item) -> String {
    let d = i
        .row
        .cwd
        .clone()
        .unwrap_or_else(|| i.row.project_dir.clone());
    match dirs::home_dir().and_then(|h| d.strip_prefix(h.to_str()?).map(str::to_owned)) {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("~{rest}"),
        _ => d,
    }
}

fn highlighted(text: &str, words: &[String], base: Style) -> Line<'static> {
    let spans = text.split_inclusive(char::is_whitespace).map(|w| {
        let lw = w.to_lowercase();
        if words.iter().any(|q| lw.contains(q.as_str())) {
            Span::styled(w.to_string(), base.yellow().underlined())
        } else {
            Span::styled(w.to_string(), base)
        }
    });
    Line::from(spans.collect::<Vec<_>>())
}

fn draw(f: &mut Frame, a: &App) {
    let [top, mid, bot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .areas(f.area());
    let mut status = a.status();
    let cap = (top.width / 3) as usize; // the query keeps two thirds
    if status.chars().count() > cap {
        status = status
            .chars()
            .take(cap.saturating_sub(1))
            .collect::<String>()
            + "…";
    }
    let [q, st] = Layout::horizontal([
        Constraint::Min(1),
        Constraint::Length(status.chars().count() as u16 + 1),
    ])
    .areas(top);
    f.render_widget(Paragraph::new(format!("> {}", a.query)), q);
    f.render_widget(Paragraph::new(status).right_aligned().dim(), st);

    let [left, right] =
        Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)]).areas(mid);
    if a.items.is_empty() {
        let t = if a.query.trim().is_empty() {
            ""
        } else {
            "no matches"
        };
        f.render_widget(Paragraph::new(t).block(Block::bordered()), left);
    } else {
        let list: Vec<ListItem> = a
            .items
            .iter()
            .map(|i| {
                let hits = match i.hits {
                    Some(0) => " · similar".into(), // found by meaning only
                    Some(n) => format!(" · {n} hits"),
                    None => String::new(),
                };
                let gone = if i.dir.is_none() {
                    " · folder gone"
                } else {
                    ""
                };
                let sub = format!(
                    "{} · {}{hits}{gone}",
                    short_dir(i),
                    i.row.updated_at.get(..10).unwrap_or("")
                );
                ListItem::new(vec![Line::from(i.row.title.clone()), Line::from(sub).dim()])
            })
            .collect();
        let list = List::new(list)
            .block(Block::bordered())
            .highlight_style(Style::new().add_modifier(Modifier::REVERSED));
        f.render_stateful_widget(
            list,
            left,
            &mut ListState::default().with_selected(Some(a.sel)),
        );
    }

    let words: Vec<String> = a.query.split_whitespace().map(str::to_lowercase).collect();
    let width = right.width.saturating_sub(4).max(1) as usize;
    let mut before_hit = 0; // wrapped rows above the hit message (estimate)
    let mut hit_rows = 0; // wrapped rows of the hit message
    let mut seen_hit = false;
    let lines: Vec<Line> = a
        .ctx
        .iter()
        .flat_map(|m| {
            let who = if m.role == "user" { "you:" } else { "claude:" };
            let (mark, base) = if m.is_hit {
                ("▶ ", Style::new().bold())
            } else {
                ("  ", Style::new())
            };
            let text: String = if m.is_hit {
                m.text.clone()
            } else {
                m.text.chars().take(300).collect()
            };
            let full = format!("{mark}{who} {text}");
            let mut v: Vec<Line> = full.lines().map(|l| highlighted(l, &words, base)).collect();
            v.push(Line::raw(""));
            seen_hit |= m.is_hit;
            if m.is_hit {
                hit_rows = v
                    .iter()
                    .map(|l| l.width().div_ceil(width).max(1))
                    .sum::<usize>();
            }
            if !seen_hit {
                before_hit += v
                    .iter()
                    .map(|l| l.width().div_ceil(width).max(1))
                    .sum::<usize>();
            }
            v
        })
        .collect();
    let total: usize = lines.iter().map(|l| l.width().div_ceil(width).max(1)).sum();
    // Show the messages before the hit too; only scroll down when the hit wouldn't fit.
    let visible = right.height.saturating_sub(2) as usize;
    let base = (before_hit + hit_rows)
        .saturating_sub(visible)
        .min(before_hit);
    a.ctx_bounds.set((
        -(base.min(i16::MAX as usize) as i16),
        total.saturating_sub(base + 1).min(i16::MAX as usize) as i16,
    ));
    let offset = (base as i64 + a.ctx_scroll as i64).clamp(0, u16::MAX as i64) as u16;
    let title = if a.ctx_focus {
        "context (focus)"
    } else {
        "context"
    };
    f.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((offset, 0))
            .block(Block::bordered().title(title)),
        right,
    );
    f.render_widget(
        Paragraph::new("↑↓ select · Enter resume · Tab context · Esc quit").dim(),
        bot,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn item(id: &str, title: &str, dir: Option<&str>) -> Item {
        Item {
            row: SessionRow {
                id: id.into(),
                title: title.into(),
                cwd: Some("/x/y".into()),
                project_dir: "-x-y".into(),
                updated_at: "2026-11-01T10:00:00Z".into(),
            },
            msg_rowid: 1,
            hits: Some(3),
            dir: dir.map(PathBuf::from),
        }
    }
    fn app2() -> App {
        let mut a = App::new();
        a.set_items(vec![
            item("a", "Alpha title", Some("/tmp")),
            item("b", "Beta title", None),
        ]);
        a
    }

    fn fixture_db() -> Db {
        let mut db = Db::open_in_memory().unwrap();
        for n in ["-home-u-proj/aaaa.jsonl", "-home-u-other/bbbb.jsonl"] {
            let s = crate::parse::parse_session(&crate::testutil::fx(n)).unwrap();
            db.replace_session(n, 1, 1, &s).unwrap();
        }
        db
    }

    #[test]
    fn osc_title_is_the_osc2_escape() {
        assert_eq!(osc_title("Alpha title"), "\x1b]2;Alpha title\x07");
    }

    #[test]
    fn osc_title_strips_control_chars_and_caps_length() {
        // ESC/BEL/CR/LF/TAB/DEL must not reach the escape sequence
        assert_eq!(
            osc_title("a\u{1b}b\u{7}c\r\n\td\u{7f}e"),
            "\x1b]2;abcde\x07"
        );
        assert_eq!(
            osc_title(&"x".repeat(100)),
            format!("\x1b]2;{}\x07", "x".repeat(64))
        );
    }

    #[test]
    fn new_query_selects_top_hit_on_both_paths() {
        let db = fixture_db();
        let emb: SharedEmbedder = Default::default();
        let hits = search(&db, "the", None, 50).unwrap();
        assert_eq!(hits.len(), 2);
        let second = hits[1].session_id.clone();
        for enter in [false, true] {
            let mut a = App::new();
            refresh(&db, &emb, &mut a, false);
            a.sel = a.items.iter().position(|i| i.row.id == second).unwrap();
            a.ctx_scroll = 2;
            let t = Instant::now();
            "the".chars().for_each(|c| a.type_char(c, t));
            let now = (!enter).then_some(t + DEBOUNCE);
            assert!(search_typed(&db, &emb, &mut a, now));
            assert_eq!(a.sel, 0, "enter={enter}");
            assert_ne!(a.items[0].row.id, second);
            assert_eq!(a.ctx_scroll, 0);
        }
    }

    #[test]
    fn ctx_scroll_kept_while_hit_unchanged() {
        let db = fixture_db();
        let emb: SharedEmbedder = Default::default();
        let mut a = App::new();
        refresh(&db, &emb, &mut a, false);
        a.ctx_scroll = 1;
        refresh(&db, &emb, &mut a, false); // a progress rerun
        assert_eq!(a.ctx_scroll, 1);
        a.move_sel(1);
        load_ctx(&db, &mut a);
        assert_eq!(a.ctx_scroll, 0);
    }

    #[test]
    fn focus_loads_whole_session() {
        use crate::parse::{Msg, Session};
        let mut db = Db::open_in_memory().unwrap();
        let msgs = (0..20)
            .map(|i| Msg {
                seq: i,
                role: "user".into(),
                ts: format!("2026-01-01T00:00:{i:02}Z"),
                text: format!("m{i}x"),
            })
            .collect();
        let s = Session {
            id: "s".into(),
            project_dir: "-x".into(),
            cwd: None,
            title: None,
            msgs,
        };
        db.replace_session("f", 1, 1, &s).unwrap();
        let emb: SharedEmbedder = Default::default();
        let mut a = App::new();
        a.query = "m10x".into();
        refresh(&db, &emb, &mut a, true);
        assert_eq!(a.ctx.len(), 7);
        toggle_focus(&db, &mut a);
        assert_eq!(a.ctx.len(), 20);
        let hit: Vec<_> = a.ctx.iter().filter(|m| m.is_hit).collect();
        assert!(hit.len() == 1 && hit[0].text == "m10x");
        let mut t = Terminal::new(TestBackend::new(120, 12)).unwrap();
        t.draw(|f| draw(f, &a)).unwrap();
        assert!(format!("{}", t.backend()).contains("▶ you: m10x"));
        toggle_focus(&db, &mut a);
        assert_eq!(a.ctx.len(), 7);
    }

    #[test]
    fn long_status_leaves_query_visible() {
        for w in [60, 120] {
            let mut a = App::new();
            a.query = "keepalive".into();
            a.msg = Some(format!("search error: {}", "x".repeat(200)));
            let mut t = Terminal::new(TestBackend::new(w, 10)).unwrap();
            t.draw(|f| draw(f, &a)).unwrap();
            let s = format!("{}", t.backend());
            let top = s.lines().next().unwrap();
            assert!(
                top.contains("> keepalive") && top.contains('…'),
                "{w}: {top}"
            );
        }
    }

    #[test]
    fn vector_only_rows_say_similar() {
        let mut a = App::new();
        a.query = "q".into();
        let mut v = item("v", "Vec only", Some("/tmp"));
        v.hits = Some(0);
        let mut r = item("r", "Recent", Some("/tmp"));
        r.hits = None;
        a.set_items(vec![v, r]);
        let mut t = Terminal::new(TestBackend::new(120, 10)).unwrap();
        t.draw(|f| draw(f, &a)).unwrap();
        let s = format!("{}", t.backend());
        assert_eq!(s.matches("similar").count(), 1, "{s}");
        assert!(!s.contains("0 hits"));
    }

    #[test]
    fn selection_clamps_when_results_shrink() {
        let mut a = app2();
        a.move_sel(5);
        assert_eq!(a.sel, 1);
        a.set_items(vec![item("a", "A", None)]);
        assert_eq!(a.sel, 0);
        a.move_sel(-3);
        assert_eq!(a.sel, 0);
        a.set_items(vec![]);
        assert_eq!(a.sel, 0);
    }

    #[test]
    fn backspace_on_empty_is_noop() {
        let mut a = App::new();
        a.backspace(Instant::now());
        assert!(a.last_input.is_none());
        a.type_char('é', Instant::now());
        a.backspace(Instant::now());
        assert_eq!(a.query, "");
        assert!(a.last_input.is_some());
    }

    #[test]
    fn debounce_fires_after_80ms_once() {
        let mut a = App::new();
        let t = Instant::now();
        a.type_char('x', t);
        assert!(!a.take_due(t + Duration::from_millis(79)));
        a.type_char('y', t + Duration::from_millis(70));
        assert!(!a.take_due(t + Duration::from_millis(149)));
        assert!(a.take_due(t + Duration::from_millis(150)));
        assert!(!a.take_due(t + Duration::from_millis(300)));
    }

    #[test]
    fn enter_resumes_or_reports_folder_gone() {
        let mut a = app2();
        let r = |row: &SessionRow| (row.id == "a").then(|| PathBuf::from("/tmp"));
        assert!(matches!(
            a.enter(&r),
            Enter::Resume(d, id, t) if d == Path::new("/tmp") && id == "a" && t == "Alpha title"
        ));
        a.move_sel(1);
        assert!(matches!(a.enter(&r), Enter::Stay));
        assert_eq!(a.msg.as_deref(), Some("folder no longer exists"));
        let mut e = App::new();
        assert!(matches!(e.enter(&r), Enter::Stay));
    }

    #[test]
    fn resume_cmd_prints_cd_or_bare_or_nothing() {
        let mut a = app2();
        assert_eq!(
            a.resume_cmd().as_deref(),
            Some("cd /tmp && claude --resume a")
        );
        a.move_sel(1); // folder-gone row: no cd, bare command
        assert_eq!(a.resume_cmd().as_deref(), Some("claude --resume b"));
        assert_eq!(App::new().resume_cmd(), None);
    }

    #[test]
    fn take_pending_flushes_debounce_once() {
        let mut a = app2();
        assert!(!a.take_pending());
        a.type_char('x', Instant::now());
        assert!(a.take_pending());
        assert!(!a.take_pending());
        assert!(!a.take_due(Instant::now() + DEBOUNCE)); // nothing left to fire
    }

    #[test]
    fn enter_rechecks_folder() {
        let mut a = app2(); // "a" starts resolvable
        assert!(matches!(a.enter(&|_| None), Enter::Stay));
        assert_eq!(a.msg.as_deref(), Some("folder no longer exists"));
        assert!(a.items[0].dir.is_none());
        a.move_sel(1); // "b" starts gone, folder reappeared
        assert!(matches!(
            a.enter(&|_| Some("/tmp".into())),
            Enter::Resume(..)
        ));
    }

    #[test]
    fn search_error_keeps_items_and_reports() {
        let mut a = app2();
        let db = Db::open_in_memory().unwrap();
        db.conn.execute_batch("DROP TABLE messages").unwrap();
        let emb: SharedEmbedder = Default::default();
        let r = query_items(&db, &emb, "x", &mut HashMap::new());
        assert!(r.is_err());
        a.apply_search(r, false);
        assert_eq!(a.items.len(), 2);
        assert!(a.msg.as_deref().unwrap().starts_with("search error: "));
    }

    #[test]
    fn selection_follows_session_id_across_refresh() {
        let mut a = app2();
        a.move_sel(1); // "b"
        a.set_items(vec![
            item("c", "C", None),
            item("a", "A", None),
            item("b", "B", None),
        ]);
        assert_eq!(a.items[a.sel].row.id, "b");
        a.set_items(vec![item("c", "C", None)]);
        assert_eq!(a.sel, 0);
    }

    #[test]
    fn ctx_scroll_is_clamped() {
        let mut a = App::new();
        a.ctx_bounds.set((-2, 3));
        for _ in 0..10 {
            a.scroll_ctx(-1);
        }
        assert_eq!(a.ctx_scroll, -2);
        for _ in 0..10 {
            a.scroll_ctx(1);
        }
        assert_eq!(a.ctx_scroll, 3);
    }

    #[test]
    fn progress_status_strings() {
        let mut a = App::new();
        assert!(a.on_progress(Progress::Files {
            done: 12,
            total: 156
        }));
        assert_eq!(a.progress, "indexing 12/156");
        assert!(!a.on_progress(Progress::Embeds {
            done: 300,
            total: 7000
        }));
        assert_eq!(a.progress, "embedding 300/7000");
        a.on_progress(Progress::ModelUnavailable("offline".into()));
        assert!(a.on_progress(Progress::Done));
        assert_eq!(a.progress, "");
        assert_eq!(a.kw_only.as_deref(), Some("offline"));
        let mut b = App::new();
        b.kw_only = a.kw_only.clone();
        b.on_progress(Progress::Busy);
        b.on_progress(Progress::Done);
        assert_eq!(b.status(), "index busy (another fms)"); // until this fms exits
        a.on_progress(Progress::LoadingModel);
        assert_eq!(a.progress, "loading model…");
        a.on_progress(Progress::Error("no such dir".into()));
        a.on_progress(Progress::Done);
        assert_eq!(a.status(), "index error: no such dir");
    }

    #[test]
    fn draws_rows_context_and_hint() {
        let mut a = app2();
        a.query = "alpha".into();
        a.ctx = vec![
            CtxMsg {
                rowid: 0,
                role: "user".into(),
                text: "before".into(),
                is_hit: false,
            },
            CtxMsg {
                rowid: 1,
                role: "assistant".into(),
                text: "the hit text".into(),
                is_hit: true,
            },
        ];
        let mut t = Terminal::new(TestBackend::new(120, 20)).unwrap();
        t.draw(|f| draw(f, &a)).unwrap();
        let s = format!("{}", t.backend());
        for want in [
            "Alpha title",
            "Beta title",
            " · folder gone",
            "3 hits",
            "▶",
            "claude:",
            "↑↓ select · Enter resume · Tab context · Esc quit",
        ] {
            assert!(s.contains(want), "missing {want:?} in\n{s}");
        }
    }

    #[test]
    fn draws_no_matches_and_status() {
        let mut a = App::new();
        a.query = "zzz".into();
        a.kw_only = Some("offline".into());
        let mut t = Terminal::new(TestBackend::new(120, 10)).unwrap();
        t.draw(|f| draw(f, &a)).unwrap();
        let s = format!("{}", t.backend());
        assert!(
            s.contains("no matches") && s.contains("keyword-only: offline"),
            "{s}"
        );
    }
}
