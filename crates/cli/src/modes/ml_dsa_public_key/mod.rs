//! ML-DSA-65 public-key prefix search over FIPS 204 key-generation seeds.
//!
//! The first 32 public-key bytes are `rho = SHAKE256(xi || k || l)[..32]`, so
//! candidates cost one HMAC and one SHAKE256; only winners run full keygen.

pub(crate) mod args;
pub(crate) mod cpu;
#[cfg(feature = "gpu")]
pub(crate) mod cuda;

mod device;
#[cfg(test)]
mod tests;
mod verification;

use crate::runner::session::SearchControl;
use logic::{
    modes::ml_dsa_public_key::{RHO_BYTES, candidate_seed, public_rho},
    search::candidate_derivation::{CandidateDeriver, CandidateDomain},
    search::hex_pattern::HexPattern,
};
use rand::{RngCore, rngs::OsRng};
use std::{sync::Arc, thread, time::Duration};
use zeroize::Zeroizing;

pub struct PublicKeySearch {
    pub prefix: String,
    pub workers: usize,
}

pub struct SearchReport {
    pub candidates_tested: u64,
    pub elapsed: Duration,
    pub found: bool,
    pub output: Option<String>,
}

struct Winner {
    seed: Zeroizing<[u8; 32]>,
    rho: [u8; RHO_BYTES],
}

impl PublicKeySearch {
    pub fn pattern(&self) -> Result<HexPattern, String> {
        HexPattern::new(&self.prefix, "", RHO_BYTES).map_err(|e| match e {
            logic::search::hex_pattern::PatternError::TooLong => {
                "prefix may cover at most the 32 bytes of rho (64 hex digits)".into()
            }
            e => e.to_string(),
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        self.pattern()?;
        if self.workers == 0 {
            return Err("worker count must be nonzero".into());
        }
        Ok(())
    }
}

/// All workers join before output. The passed control also permits cancellation
/// by a host Ctrl-C handler; this library does not install a process-wide handler.
pub fn run_cpu(
    config: &PublicKeySearch,
    control: Arc<SearchControl>,
) -> Result<SearchReport, String> {
    run(config, control, None)
}

pub fn run_device(
    config: &PublicKeySearch,
    control: Arc<SearchControl>,
    device: &mut EvaluateBatch<'_>,
) -> Result<SearchReport, String> {
    run(config, control, Some(device))
}

struct Prepared<'a> {
    config: &'a PublicKeySearch,
    pattern: HexPattern,
    seed: Zeroizing<[u8; 32]>,
    deriver: CandidateDeriver,
}

impl<'a> Prepared<'a> {
    fn new(config: &'a PublicKeySearch) -> Result<Self, String> {
        config.validate()?;
        let pattern = config.pattern()?;
        let mut seed = Zeroizing::new([0; 32]);
        OsRng
            .try_fill_bytes(seed.as_mut())
            .map_err(|_| "OS cryptographic entropy unavailable")?;
        let deriver = CandidateDeriver::new(*seed, CandidateDomain::MlDsaSeed, [0; 32], [0; 32]);
        Ok(Self {
            config,
            pattern,
            seed,
            deriver,
        })
    }

    fn winner(&self, worker: u64, counter: u64) -> Winner {
        let seed = Zeroizing::new(candidate_seed(&self.deriver, worker, counter));
        let rho = public_rho(&seed);
        Winner { seed, rho }
    }
}

fn run(
    config: &PublicKeySearch,
    control: Arc<SearchControl>,
    device: Option<&mut EvaluateBatch<'_>>,
) -> Result<SearchReport, String> {
    let prepared = Prepared::new(config)?;
    let output = match device {
        Some(device) => prepared.search_device(&control, device)?,
        None => prepared
            .search_cpu(&control)?
            .map(|winner| prepared.format_winner(winner))
            .transpose()?,
    };
    let found = output.is_some();
    if let Some(record) = &output {
        println!("{record}");
    }
    let (candidates_tested, elapsed) = control.statistics();
    Ok(SearchReport {
        candidates_tested,
        elapsed,
        found,
        output,
    })
}

pub type EvaluateBatch<'a> = dyn FnMut(
        &logic::modes::ml_dsa_public_key::MlDsaPublicRequest,
        &logic::search::hex_pattern::HexPattern,
        &[u8],
        u64,
        u32,
    ) -> Result<logic::search::candidate_result::BatchResult, String>
    + 'a;
