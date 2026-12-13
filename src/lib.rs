pub mod db;
pub mod embed;
pub mod index;
pub mod parse;
pub mod resume;
pub mod search;
pub mod tui;

#[cfg(test)]
pub mod testutil {
    pub fn fx(p: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/projects")
            .join(p)
    }
}
