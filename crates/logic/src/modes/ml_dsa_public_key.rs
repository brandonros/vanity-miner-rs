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
    if pattern.matches(&rho) {
        CandidateResult::matched(&rho)
    } else {
        CandidateResult::MISS
    }
}

impl zeroize::Zeroize for MlDsaPublicRequest {
    fn zeroize(&mut self) {
        self.seed.zeroize();
        self.worker.zeroize();
    }
}

// SAFETY: repr(C), padding-free integer fields and arrays; all bit patterns are valid.
unsafe impl crate::search::device_record::DeviceRecord for MlDsaPublicRequest {}

#[cfg(test)]
mod tests {
    #[test]
    fn request_has_no_implicit_padding() {
        assert_eq!(core::mem::size_of::<super::MlDsaPublicRequest>(), 40);
    }
}
