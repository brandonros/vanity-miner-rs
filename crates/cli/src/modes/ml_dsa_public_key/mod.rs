//! ML-DSA-65 public-key prefix search over FIPS 204 key-generation seeds.
//!
//! The first 32 public-key bytes are `rho = SHAKE256(xi || k || l)[..32]`, so
//! candidates cost one HMAC and one SHAKE256; only winners run full keygen.

pub(crate) mod args;
pub(crate) mod base58;
pub(crate) mod cpu;
#[cfg(feature = "gpu")]
pub(crate) mod cuda;

mod device;
#[cfg(test)]
mod tests;
mod verification;

use crate::runner::session::SearchControl;
use logic::{
    modes::ml_dsa_public_key::{MlDsaPublicRequest, RHO_BYTES, candidate_seed, public_rho},
    search::candidate_derivation::{CandidateDeriver, CandidateDomain},
    search::hex_pattern::HexPattern,
};
use rand::{RngCore, rngs::OsRng};
use std::{sync::Arc, thread, time::Duration};
use zeroize::Zeroizing;

pub struct PublicKeySearch {
    /// Hex prefix of the raw key.
    pub prefix: String,
    /// Base58 prefix of the raw key; exclusive with a nonempty hex prefix.
    pub base58_prefix: Option<String>,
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

    /// Request fields that encode the base58 prefix, if any.
    pub fn ranges(&self) -> Result<Option<([[u8; RHO_BYTES]; 4], f64)>, String> {
        self.base58_prefix
            .as_deref()
            .map(base58::rho_ranges)
            .transpose()
    }

    /// Expected candidates per match, as a power of two.
    pub fn work_bits(&self) -> Result<u32, String> {
        let hex = self.pattern()?.constrained_bits();
        Ok(match self.ranges()? {
            Some((_, fraction)) => (-fraction.log2()).round() as u32 + hex,
            None => hex,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        self.pattern()?;
        if self.base58_prefix.is_some() && !self.prefix.is_empty() {
            return Err("use either a hex or a base58 prefix, not both".into());
        }
        self.ranges()?;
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
    /// Search seed and base58 ranges, as sent to the device.
    request: Zeroizing<MlDsaPublicRequest>,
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
        let mut request = Zeroizing::new(MlDsaPublicRequest::new(*seed, 0));
        if let Some((ranges, _)) = config.ranges()? {
            request.use_ranges = 1;
            request.ranges = ranges;
        }
        Ok(Self {
            config,
            pattern,
            request,
            deriver,
        })
    }

    /// The device filter: hex pattern and base58 ranges on `rho`.
    fn passes_filter(&self, rho: &[u8; RHO_BYTES]) -> bool {
        self.pattern.matches(rho) && self.request.rho_in_ranges(rho)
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
            .transpose()?
            .flatten(),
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
