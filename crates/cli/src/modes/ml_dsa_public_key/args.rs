use crate::args::pattern::PatternArgs;
use clap::Args;

#[derive(Args, Clone)]
pub struct MlDsaPublicArgs {
    /// --prefix covers at most the first 32 public-key bytes (64 hex digits);
    /// --suffix is unsupported because it would need full key generation per candidate.
    #[command(flatten)]
    pub pattern: PatternArgs,
    /// Bitcoin-alphabet base58 prefix of the raw public key (instead of --prefix)
    #[arg(long, conflicts_with = "prefix")]
    pub base58_prefix: Option<String>,
}

impl MlDsaPublicArgs {
    pub fn config(&self, workers: usize) -> crate::modes::ml_dsa_public_key::PublicKeySearch {
        crate::modes::ml_dsa_public_key::PublicKeySearch {
            prefix: self.pattern.prefix.clone(),
            base58_prefix: self.base58_prefix.clone(),
            workers: self.pattern.threads.unwrap_or(workers),
        }
    }

    pub fn validate(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if !self.pattern.suffix.is_empty() {
            return Err(
                "ML-DSA searches support --prefix only: the public-key prefix is \
                        rho, one hash of the seed, while a suffix needs full key generation"
                    .into(),
            );
        }
        self.config(1).validate()?;
        Ok(())
    }

    pub fn details(&self) -> crate::args::CommandDetails {
        let mut details = self
            .pattern
            .details("Searching ML-DSA-65 public keys", "ml_dsa_public_key");
        if let Some(prefix) = &self.base58_prefix {
            details.prefix_len = prefix.len();
            details.description =
                format!("Searching ML-DSA-65 public keys with base58 prefix '{prefix}'");
        }
        details
    }
}
