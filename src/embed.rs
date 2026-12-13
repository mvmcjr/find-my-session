use anyhow::Result;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use std::path::Path;

pub const DIM: usize = 384;

pub struct Embedder(TextEmbedding);

fn with_prefix(prefix: &str, texts: &[String]) -> Vec<String> {
    texts.iter().map(|t| format!("{prefix}{t}")).collect()
}

impl Embedder {
    pub fn load(cache_dir: &Path) -> Result<Embedder> {
        let opts = TextInitOptions::new(EmbeddingModel::MultilingualE5Small)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(false);
        Ok(Embedder(TextEmbedding::try_new(opts)?))
    }

    pub fn query(&mut self, q: &str) -> Result<Vec<f32>> {
        let mut v = self
            .0
            .embed(with_prefix("query: ", &[q.to_string()]), None)?;
        Ok(v.remove(0))
    }

    pub fn passages(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(self.0.embed(with_prefix("passage: ", texts), Some(32))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_applied() {
        assert_eq!(with_prefix("passage: ", &["a".into()]), vec!["passage: a"]);
    }

    #[test]
    #[ignore = "downloads ~120 MB"]
    fn model_understands_meaning() {
        let mut e = Embedder::load(&std::env::temp_dir().join("fms-model")).unwrap();
        let q = e.query("conexão perdida com o carro").unwrap();
        let p = e
            .passages(&[
                "PlayPort reconnect drops after 40s".into(),
                "bake a chocolate cake".into(),
            ])
            .unwrap();
        let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert_eq!(q.len(), DIM);
        assert!(cos(&q, &p[0]) > cos(&q, &p[1]));
    }
}
