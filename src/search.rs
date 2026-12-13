use crate::db::Db;
use anyhow::Result;
use rusqlite::OptionalExtension;
use std::collections::{HashMap, HashSet};

pub struct Hit {
    pub session_id: String,
    pub msg_rowid: i64,
    pub score: f64,
    pub hits: usize,
}

/// Quote every word (split on non-alphanumerics, >= `min_len` chars) as an FTS5 literal.
pub fn fts_query(q: &str, min_len: usize, prefix: bool) -> Option<String> {
    let star = if prefix { "*" } else { "" };
    let words: Vec<String> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= min_len && !w.is_empty())
        .map(|w| format!("\"{w}\"{star}"))
        .collect();
    (!words.is_empty()).then(|| words.join(" AND "))
}

pub fn rrf(lists: &[Vec<i64>], k: f64) -> Vec<(i64, f64)> {
    let mut score: HashMap<i64, f64> = HashMap::new();
    for l in lists {
        for (rank, id) in l.iter().enumerate() {
            *score.entry(*id).or_default() += 1.0 / (k + rank as f64 + 1.0);
        }
    }
    let mut v: Vec<_> = score.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

fn fts_list(db: &Db, table: &str, q: Option<String>) -> Result<Vec<i64>> {
    let Some(q) = q else { return Ok(vec![]) };
    let mut st = db.conn.prepare(&format!(
        "SELECT rowid FROM {table} WHERE {table} MATCH ?1 ORDER BY rank LIMIT 200"
    ))?;
    let rows = st.query_map([q], |r| r.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn vec_list(db: &Db, qvec: &[f32]) -> Result<Vec<i64>> {
    let blob: Vec<u8> = qvec.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut st = db
        .conn
        .prepare("SELECT rowid FROM vec WHERE embedding MATCH ?1 AND k = 200 ORDER BY distance")?;
    let rows = st.query_map([blob], |r| r.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub fn search(db: &Db, q: &str, qvec: Option<&[f32]>, limit: usize) -> Result<Vec<Hit>> {
    let mut lists = vec![
        fts_list(db, "fts_words", fts_query(q, 1, true))?,
        fts_list(db, "fts_tri", fts_query(q, 3, false))?,
    ];
    let keyword: HashSet<i64> = lists.iter().flatten().copied().collect();
    if let Some(v) = qvec {
        lists.push(vec_list(db, v)?);
    }
    let mut sess = db
        .conn
        .prepare("SELECT session_id FROM messages WHERE rowid = ?1")?;
    let mut order: Vec<Hit> = Vec::new();
    let mut idx: HashMap<String, usize> = HashMap::new();
    for (rowid, score) in rrf(&lists, 60.0) {
        // a vec row can outlive its message if another fms rewrote the session meanwhile
        let Some(sid) = sess
            .query_row([rowid], |r| r.get::<_, String>(0))
            .optional()?
        else {
            continue;
        };
        let kw = usize::from(keyword.contains(&rowid)); // `hits` counts keyword matches only
        match idx.get(&sid) {
            Some(&i) => order[i].hits += kw,
            None => {
                idx.insert(sid.clone(), order.len());
                order.push(Hit {
                    session_id: sid,
                    msg_rowid: rowid,
                    score,
                    hits: kw,
                });
            }
        }
    }
    order.truncate(limit);
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::fx;

    fn db() -> Db {
        let mut db = Db::open_in_memory().unwrap();
        for (n, f) in [
            ("-home-u-proj/aaaa.jsonl", "a"),
            ("-home-u-other/bbbb.jsonl", "b"),
        ] {
            let s = crate::parse::parse_session(&fx(n)).unwrap();
            db.replace_session(f, 1, 1, &s).unwrap();
        }
        db
    }
    fn first(q: &str) -> String {
        search(&db(), q, None, 50).unwrap()[0].session_id.clone()
    }

    #[test]
    fn injected_memory_matches_nothing() {
        assert!(search(&db(), "zebracorn", None, 50).unwrap().is_empty());
    }
    #[test]
    fn tool_and_thinking_text_not_indexed() {
        for w in ["toolonlyword", "secretthought", "metaword", "compactword"] {
            assert!(search(&db(), w, None, 50).unwrap().is_empty(), "{w}");
        }
    }
    #[test]
    fn keyword_hits_right_session() {
        assert_eq!(first("keepalive"), "aaaa");
    }
    #[test]
    fn stemming() {
        assert_eq!(first("reconnecting"), "aaaa");
    }
    #[test]
    fn partial_word_via_trigram() {
        assert_eq!(first("eepali"), "aaaa");
    }
    #[test]
    fn accents_fold() {
        assert_eq!(first("conexao"), "aaaa");
        assert_eq!(first("conexão"), "aaaa");
    }
    #[test]
    fn fts_syntax_is_literal() {
        let d = db();
        for q in ["\"", "foo AND (", "-x", "a:b", "NEAR(", "*"] {
            assert!(search(&d, q, None, 50).is_ok(), "{q}");
        }
    }
    #[test]
    fn empty_query_is_empty() {
        assert!(search(&db(), "  ", None, 50).unwrap().is_empty());
    }
    #[test]
    fn search_without_vectors() {
        let q = [0.1f32; 384];
        let h = search(&db(), "keepalive", Some(&q), 50).unwrap();
        assert_eq!(h[0].session_id, "aaaa");
    }
    #[test]
    fn vector_leg_ranks_nearest() {
        let mut d = db();
        let hit: i64 = d
            .conn
            .query_row(
                "SELECT rowid FROM messages WHERE text LIKE '%Done, gamma is live.%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let all: Vec<i64> = d
            .conn
            .prepare("SELECT rowid FROM messages")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let unit = |i: usize| {
            let mut v = vec![0f32; 384];
            v[i] = 1.0;
            v
        };
        let rows: Vec<_> = all
            .iter()
            .map(|&r| {
                let text: String = d
                    .conn
                    .query_row("SELECT text FROM messages WHERE rowid = ?1", [r], |x| {
                        x.get(0)
                    })
                    .unwrap();
                (r, text, unit(usize::from(r != hit)))
            })
            .collect();
        d.store_embeddings(&rows).unwrap();
        let h = search(&d, "zzzznomatch", Some(&unit(0)), 50).unwrap();
        assert_eq!(h[0].session_id, "bbbb");
    }
    #[test]
    fn orphan_vector_rows_are_skipped() {
        let d = db();
        d.conn
            .execute(
                "INSERT INTO vec(rowid, embedding) VALUES (9999, ?1)",
                [vec![0u8; 384 * 4]],
            )
            .unwrap();
        let h = search(&d, "keepalive", Some(&[0.1f32; 384]), 50).unwrap();
        assert_eq!(h[0].session_id, "aaaa");
    }
    #[test]
    fn hits_count_keyword_matches_only() {
        let mut d = db();
        let rows: Vec<_> = d
            .pending_embeddings(100)
            .unwrap()
            .into_iter()
            .map(|(r, t)| (r, t, vec![0.1f32; 384]))
            .collect();
        d.store_embeddings(&rows).unwrap();
        let h = search(&d, "keepalive", Some(&[0.1f32; 384]), 50).unwrap();
        let hits = |id: &str| h.iter().find(|x| x.session_id == id).unwrap().hits;
        assert_eq!(hits("aaaa"), 1);
        assert_eq!(hits("bbbb"), 0);
    }
    #[test]
    fn rrf_rewards_agreement() {
        let r = rrf(&[vec![1, 2, 3], vec![3, 1]], 60.0);
        assert_eq!(r[0].0, 1);
        assert_eq!(r[1].0, 3);
        assert_eq!(r[2].0, 2);
    }
    #[test]
    fn groups_by_session() {
        let h = search(&db(), "gamma", None, 50).unwrap();
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].hits, 2);
    }
    #[test]
    fn fts_query_shapes() {
        assert_eq!(
            fts_query("foo bar", 1, true).as_deref(),
            Some("\"foo\"* AND \"bar\"*")
        );
        assert_eq!(fts_query("ab cdef", 3, false).as_deref(), Some("\"cdef\""));
        assert_eq!(fts_query("  ", 1, true), None);
        assert_eq!(
            fts_query("conexão", 3, false).as_deref(),
            Some("\"conexão\"")
        );
    }
}
