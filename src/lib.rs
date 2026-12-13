pub mod db;
pub mod parse;

#[cfg(test)]
pub mod testutil {
    pub fn fx(p: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/projects")
            .join(p)
    }
}
