use anyhow::{Context, Result};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub struct Msg {
    pub seq: i64,
    pub role: String,
    pub ts: String,
    pub text: String,
}
pub struct Session {
    pub id: String,
    pub project_dir: String,
    pub cwd: Option<String>,
    pub title: Option<String>,
    pub msgs: Vec<Msg>,
}

const TAGS: [&str; 7] = [
    "system-reminder",
    "command-name",
    "command-message",
    "command-args",
    "local-command-stdout",
    "local-command-stderr",
    "local-command-caveat",
];

/// Removes injected `<tag>...</tag>` spans (unclosed tag drops to the end), then trims.
pub fn clean_text(s: &str) -> String {
    let mut out = s.to_string();
    for t in TAGS {
        let (open, close) = (format!("<{t}>"), format!("</{t}>"));
        while let Some(i) = out.find(&open) {
            let end = out[i..]
                .find(&close)
                .map_or(out.len(), |j| i + j + close.len());
            out.replace_range(i..end, "");
        }
    }
    out.trim().to_string()
}

pub fn parse_session(path: &Path) -> Result<Session> {
    let name = |p: Option<&Path>| {
        p.and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut s = Session {
        id: path
            .file_stem()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        project_dir: name(path.parent()),
        cwd: None,
        title: None,
        msgs: vec![],
    };
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    for line in BufRead::split(BufReader::new(f), b'\n') {
        let line = line.with_context(|| format!("read {}", path.display()))?;
        let Ok(v) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        if s.cwd.is_none() {
            s.cwd = v["cwd"].as_str().map(String::from);
        }
        let role = v["type"].as_str().unwrap_or("");
        if role == "ai-title" {
            if let Some(t) = v["aiTitle"].as_str() {
                s.title = Some(t.to_string());
            }
            continue;
        }
        if role != "user" && role != "assistant" {
            continue;
        }
        if [
            "isMeta",
            "isCompactSummary",
            "isSidechain",
            "isApiErrorMessage",
        ]
        .iter()
        .any(|k| v[*k].as_bool() == Some(true))
        {
            continue;
        }
        let text = match &v["message"]["content"] {
            Value::String(t) => t.clone(),
            Value::Array(bs) => bs
                .iter()
                .filter(|b| b["type"] == "text")
                .filter_map(|b| b["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n"),
            _ => continue,
        };
        let text = clean_text(&text);
        if text.is_empty() {
            continue;
        }
        s.msgs.push(Msg {
            seq: s.msgs.len() as i64,
            role: role.into(),
            ts: v["timestamp"].as_str().unwrap_or("").into(),
            text,
        });
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::fx;

    #[test]
    fn keeps_only_human_and_assistant_text() {
        let s = parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
        let t: Vec<(&str, &str)> = s
            .msgs
            .iter()
            .map(|m| (m.role.as_str(), m.text.as_str()))
            .collect();
        assert_eq!(
            t,
            vec![
                ("user", "How do I fix the PlayPort reconnect?"),
                ("assistant", "The keepalive is not sent."),
                ("user", "conexão caiu de novo")
            ]
        );
        assert_eq!(
            s.msgs.iter().map(|m| m.seq).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
    }
    #[test]
    fn session_metadata() {
        let s = parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
        assert_eq!(
            (s.id.as_str(), s.project_dir.as_str()),
            ("aaaa", "-home-u-proj")
        );
        assert_eq!(s.cwd.as_deref(), Some("/home/u/proj"));
        assert_eq!(s.title.as_deref(), Some("PlayPort reconnect debugging"));
        assert_eq!(
            parse_session(&fx("-home-u-other/bbbb.jsonl")).unwrap().cwd,
            None
        );
    }
    #[test]
    fn skips_truncated_last_line() {
        let s = parse_session(&fx("-home-u-proj/aaaa.jsonl")).unwrap();
        assert_eq!(s.msgs.len(), 3);
        assert!(s.msgs.iter().all(|m| !m.text.contains("rol")));
    }
    #[test]
    fn drops_sidechain_and_api_error_records() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("s.jsonl");
        std::fs::write(&p, concat!(
            r#"{"type":"user","isSidechain":true,"message":{"role":"user","content":"sidechainword"}}"#, "\n",
            r#"{"type":"assistant","isApiErrorMessage":true,"message":{"role":"assistant","content":"errword"}}"#, "\n",
            r#"{"type":"user","message":{"role":"user","content":"kept"}}"#, "\n")).unwrap();
        let s = parse_session(&p).unwrap();
        assert_eq!(s.msgs.len(), 1);
        assert_eq!(s.msgs[0].text, "kept");
    }
    #[test]
    fn unclosed_tag_drops_to_end() {
        assert_eq!(clean_text("keep<system-reminder>gone forever"), "keep");
    }
    #[test]
    fn directory_path_is_an_error() {
        let d = tempfile::tempdir().unwrap();
        assert!(parse_session(d.path()).is_err());
    }
    #[test]
    fn strips_injected_blocks_in_block_content() {
        let s = parse_session(&fx("-home-u-other/bbbb.jsonl")).unwrap();
        assert_eq!(s.msgs[0].text, "Deploy the gamma build");
    }
    #[test]
    fn clean_text_strips_all_tags() {
        assert_eq!(clean_text("a<system-reminder>x\ny</system-reminder>b<local-command-stdout>z</local-command-stdout>"), "ab");
    }
}
