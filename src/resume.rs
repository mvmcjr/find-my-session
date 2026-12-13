use std::path::{Path, PathBuf};

/// Folder to resume in: the recorded cwd if it exists, else the project dir name decoded against disk.
pub fn resolve_dir(cwd: Option<&str>, project_dir: &str, fs_root: &Path) -> Option<PathBuf> {
    if let Some(c) = cwd.map(Path::new).filter(|p| p.is_dir()) {
        return Some(c.to_path_buf());
    }
    let toks: Vec<&str> = project_dir.strip_prefix('-')?.split('-').collect();
    search(fs_root, Path::new(""), "", &toks)
}

// `done` holds finished components, `cur` the one being built ("" = none yet).
fn search(root: &Path, done: &Path, cur: &str, toks: &[&str]) -> Option<PathBuf> {
    let Some((tok, rest)) = toks.split_first() else {
        let p = root.join(done).join(cur);
        return (!cur.is_empty() && p.is_dir()).then_some(p);
    };
    // Finishing `cur` starts a new component; prune if the parents don't exist.
    let next = |new: String, rest: &[&str]| {
        let d = done.join(cur);
        root.join(&d)
            .is_dir()
            .then(|| search(root, &d, &new, rest))
            .flatten()
    };
    if tok.is_empty() {
        // "--x" is "/.x"
        let (t, rest) = rest.split_first()?;
        return next(format!(".{t}"), rest);
    }
    next(tok.to_string(), rest)
        .or_else(|| {
            (!cur.is_empty())
                .then(|| search(root, done, &format!("{cur}-{tok}"), rest))
                .flatten()
        })
        .or_else(|| {
            (!cur.is_empty())
                .then(|| search(root, done, &format!("{cur}.{tok}"), rest))
                .flatten()
        })
}

/// Replaces this process with `claude --resume <id>` in `dir`; only returns on failure.
pub fn exec_resume(dir: &Path, session_id: &str) -> std::io::Error {
    let mut cmd = std::process::Command::new("claude");
    cmd.args(["--resume", session_id]).current_dir(dir);
    #[cfg(unix)]
    return std::os::unix::process::CommandExt::exec(&mut cmd);
    // No exec on Windows: run claude as a child and exit with its status.
    #[cfg(not(unix))]
    match cmd.status() {
        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{create_dir_all, write};

    #[test]
    fn prefers_existing_cwd() {
        let t = tempfile::tempdir().unwrap();
        let c = t.path().to_str().unwrap();
        assert_eq!(
            resolve_dir(Some(c), "-x", Path::new("/nope")),
            Some(t.path().into())
        );
    }

    #[test]
    fn decodes_dashes_dots_and_slashes() {
        let t = tempfile::tempdir().unwrap();
        let t = t.path();
        create_dir_all(t.join("home/u/find-my-session")).unwrap();
        create_dir_all(t.join("home/u/.config/x.y")).unwrap();
        assert_eq!(
            resolve_dir(None, "-home-u-find-my-session", t),
            Some(t.join("home/u/find-my-session"))
        );
        assert_eq!(
            resolve_dir(None, "-home-u--config-x-y", t),
            Some(t.join("home/u/.config/x.y"))
        );
    }

    #[test]
    fn missing_folder_is_none() {
        let t = tempfile::tempdir().unwrap();
        assert_eq!(
            resolve_dir(Some("/nope/gone"), "-nope-gone", t.path()),
            None
        );
    }

    #[test]
    fn ambiguous_prefers_new_component() {
        let t = tempfile::tempdir().unwrap();
        let t = t.path();
        create_dir_all(t.join("a/b-c")).unwrap();
        assert_eq!(resolve_dir(None, "-a-b-c", t), Some(t.join("a/b-c")));
        create_dir_all(t.join("a/b/c")).unwrap();
        assert_eq!(resolve_dir(None, "-a-b-c", t), Some(t.join("a/b/c")));
    }

    #[test]
    fn missing_cwd_falls_back_to_decoded() {
        let t = tempfile::tempdir().unwrap();
        let t = t.path();
        create_dir_all(t.join("a/b")).unwrap();
        assert_eq!(
            resolve_dir(Some("/nope/gone"), "-a-b", t),
            Some(t.join("a/b"))
        );
    }

    #[test]
    fn file_is_not_a_dir() {
        let t = tempfile::tempdir().unwrap();
        let t = t.path();
        create_dir_all(t.join("a")).unwrap();
        write(t.join("a/b"), "").unwrap();
        assert_eq!(resolve_dir(None, "-a-b", t), None);
    }
}
