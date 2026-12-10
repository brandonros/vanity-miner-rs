//! Candidate evaluation and CUDA request layout for ml-dsa-public-key.
//!
//! An ML-DSA-65 public key is `rho || t1` (FIPS 204, Algorithm 22), and
//! `rho` is the first 32 bytes of `SHAKE256(xi || k || l)` (Algorithm 6).
//! A pattern on the first 32 public-key bytes is therefore decided by one
//! hash of the seed `xi`; the host runs full key generation only on winners.
//! Owners must clear request records after synchronized device use.
use crate::{
    crypto::shake256::Shake256,
    search::candidate_derivation::{CandidateDeriver, CandidateDomain},
    search::candidate_result::CandidateResult,
    search::hex_pattern::HexPattern,
};

/// ML-DSA-65 matrix dimensions.
pub const K: u8 = 6;
pub const L: u8 = 5;
/// Bytes of the public key that `rho` determines.
pub const RHO_BYTES: usize = 32;
pub const PUBLIC_KEY_BYTES: usize = 1952;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MlDsaPublicRequest {
    pub seed: [u8; 32],
    pub worker: u64,
    /// Nonzero: `rho` must also lie in one of the inclusive big-endian ranges
    /// `ranges[0]..=ranges[1]` or `ranges[2]..=ranges[3]` and have a nonzero
    /// first byte. A base58 prefix of the whole key reduces to such ranges.
    pub use_ranges: u32,
    pub reserved: u32,
    pub ranges: [[u8; RHO_BYTES]; 4],
}

impl MlDsaPublicRequest {
    pub const fn new(seed: [u8; 32], worker: u64) -> Self {
        Self {
            seed,
            worker,
            use_ranges: 0,
            reserved: 0,
            ranges: [[0; RHO_BYTES]; 4],
        }
    }

    /// An empty range is encoded with its low bound above its high bound.
    pub fn rho_in_ranges(&self, rho: &[u8; RHO_BYTES]) -> bool {
        let r = &self.ranges;
        self.use_ranges == 0
            || (rho[0] != 0 && ((r[0] <= *rho && *rho <= r[1]) || (r[2] <= *rho && *rho <= r[3])))
    }
}

/// The seed `xi` of candidate `counter`; the derivation also used by the host.
pub fn candidate_seed(deriver: &CandidateDeriver, worker: u64, counter: u64) -> [u8; 32] {
    deriver.block(worker, u128::from(counter), 0)
}

/// `rho`, the first 32 bytes of the ML-DSA-65 public key of seed `xi`.
pub fn public_rho(xi: &[u8; 32]) -> [u8; RHO_BYTES] {
    let mut rho = [0; RHO_BYTES];
    Shake256::new().absorb(xi).absorb(&[K, L]).squeeze(&mut rho);
    rho
}

/// A match carries only public `rho`; the host rederives `xi` from the counter.
pub fn ml_dsa_public(
    request: &MlDsaPublicRequest,
    counter: u64,
    pattern: &HexPattern,
) -> CandidateResult {
    let deriver = CandidateDeriver::new(request.seed, CandidateDomain::MlDsaSeed, [0; 32], [0; 32]);
    let mut xi = candidate_seed(&deriver, request.worker, counter);
    let rho = public_rho(&xi);
    zeroize::Zeroize::zeroize(&mut xi);
    if pattern.matches(&rho) && request.rho_in_ranges(&rho) {
        CandidateResult::matched(&rho)
    } else {
        CandidateResult::MISS
    }
}

impl zeroize::Zeroize for MlDsaPublicRequest {
    fn zeroize(&mut self) {
        self.seed.zeroize();
        self.worker.zeroize();
        self.use_ranges.zeroize();
        self.reserved.zeroize();
        self.ranges.zeroize();
    }
}

// SAFETY: repr(C), padding-free integer fields and arrays; all bit patterns are valid.
unsafe impl crate::search::device_record::DeviceRecord for MlDsaPublicRequest {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_inclusive_and_reject_zero_first_byte() {
        let mut request = MlDsaPublicRequest::new([0; 32], 0);
        assert!(request.rho_in_ranges(&[0; 32]));
        request.use_ranges = 1;
        request.ranges = [[0x10; 32], [0x20; 32], [0xff; 32], [0; 32]];
        assert!(request.rho_in_ranges(&[0x10; 32]));
        assert!(request.rho_in_ranges(&[0x20; 32]));
        assert!(!request.rho_in_ranges(&[0x21; 32]));
        assert!(!request.rho_in_ranges(&[0x0f; 32]));
        request.ranges[0] = [0; 32];
        assert!(!request.rho_in_ranges(&[0; 32]));
        assert!(request.rho_in_ranges(&[1; 32]));
    }

    #[test]
    fn request_has_no_implicit_padding() {
        assert_eq!(core::mem::size_of::<super::MlDsaPublicRequest>(), 176);
    }
}
