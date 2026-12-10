//! ML-DSA-65 public key: SHAKE256, seed derivation, rho, and the candidate
//! pipeline. Expected values come from Python's hashlib/hmac; the rho of
//! seed 0x42..42 matches the public key OpenSSL 3.5 generates from that seed.
use crate::crypto::shake256::Shake256;
use crate::modes::ml_dsa_public_key::{
    MlDsaPublicRequest, candidate_seed, ml_dsa_public, public_rho,
};
use crate::search::candidate_derivation::{CandidateDeriver, CandidateDomain};
use crate::search::candidate_result::CandidateResult;
use crate::search::hex_pattern::HexPattern;
use core::hint::black_box;

/// HMAC seed of worker 3, counter 4 under seed 0x42..42.
const SEED_3_4: [u8; 32] = [
    0xfa, 0xec, 0x14, 0x81, 0x8d, 0x32, 0x19, 0x39, 0x4f, 0x3d, 0x97, 0xc1, 0xb8, 0xe0, 0x96, 0xc4,
    0xa6, 0x24, 0x9f, 0xb6, 0x0c, 0x85, 0xcb, 0xd5, 0xb0, 0x93, 0xfc, 0xa5, 0xec, 0x2d, 0x77, 0x07,
];
/// rho of `SEED_3_4`.
const RHO_3_4: [u8; 32] = [
    0x0d, 0x49, 0x19, 0x49, 0xe3, 0xbc, 0xfe, 0x13, 0x39, 0x4d, 0xcb, 0x17, 0x12, 0xe6, 0xe2, 0x96,
    0x99, 0xf2, 0xb8, 0x34, 0x39, 0xfc, 0x4e, 0xd0, 0x19, 0x46, 0x44, 0xdd, 0x4e, 0x6f, 0x52, 0xf7,
];
/// First 32 public-key bytes of the ML-DSA-65 key with seed 0x42..42.
const RHO_42: [u8; 32] = [
    0xec, 0xfb, 0x11, 0x16, 0x11, 0x96, 0x3d, 0x2c, 0xd4, 0xb2, 0xdb, 0xb2, 0x9f, 0x77, 0xd7, 0x82,
    0x44, 0xa6, 0xd9, 0x9e, 0x58, 0x2a, 0xa3, 0xf8, 0x8f, 0x40, 0x6a, 0x2a, 0xc6, 0x18, 0xea, 0x54,
];

fn shake32(input: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    Shake256::new().absorb(black_box(input)).squeeze(&mut out);
    out
}

fn candidate(prefix: &str) -> CandidateResult {
    let request = black_box(MlDsaPublicRequest::new([0x42; 32], 3));
    let pattern = black_box(HexPattern::new(prefix, "", 32).unwrap());
    ml_dsa_public(&request, black_box(4), &pattern)
}

/// Candidate (3, 4) against a single range `low..=high`.
fn ranged(low: [u8; 32], high: [u8; 32]) -> CandidateResult {
    let mut request = MlDsaPublicRequest::new([0x42; 32], 3);
    request.use_ranges = 1;
    request.ranges = [low, high, [0xff; 32], [0; 32]];
    let pattern = HexPattern::new("", "", 32).unwrap();
    ml_dsa_public(&black_box(request), black_box(4), &black_box(pattern))
}

checks! {
    /// shake256 of the empty string
    fn shake256_empty() -> bool {
        shake32(b"")[..4] == [0x46, 0xb9, 0xdd, 0x2b]
            && shake32(b"")[28..] == [0x6e, 0xd5, 0x76, 0x2f]
    }

    /// shake256 of "abc"
    fn shake256_abc() -> bool {
        shake32(b"abc")[..4] == [0x48, 0x33, 0x66, 0x60]
            && shake32(b"abc")[28..] == [0xe7, 0x8b, 0x57, 0x39]
    }

    /// ml-dsa seed hmac derivation
    fn seed_derivation() -> bool {
        let deriver = CandidateDeriver::new(
            black_box([0x42; 32]),
            CandidateDomain::MlDsaSeed,
            [0; 32],
            [0; 32],
        );
        candidate_seed(&deriver, black_box(3), black_box(4)) == SEED_3_4
    }

    /// ml-dsa-65 rho matches the public key prefix
    fn rho_known_answer() -> bool {
        public_rho(&black_box([0x42; 32])) == RHO_42 && public_rho(&black_box(SEED_3_4)) == RHO_3_4
    }

    /// ml-dsa candidate pipeline matches and returns rho
    fn candidate_match() -> bool {
        let result = candidate("0d4919");
        let mut expected = [0u8; 256];
        expected[..32].copy_from_slice(&RHO_3_4);
        result.status == CandidateResult::STATUS_MATCH && result.bytes == expected
    }

    /// ml-dsa candidate pipeline misses with a zero record
    fn candidate_miss() -> bool {
        let result = candidate("0d491a");
        result.status == CandidateResult::STATUS_MISS && result.bytes == [0; 256]
    }

    /// ml-dsa base58 rho ranges are inclusive at both bounds
    fn candidate_ranges() -> bool {
        let mut above = RHO_3_4;
        above[31] += 1;
        let mut below = RHO_3_4;
        below[31] -= 1;
        ranged(RHO_3_4, RHO_3_4).status == CandidateResult::STATUS_MATCH
            && ranged(below, RHO_3_4).status == CandidateResult::STATUS_MATCH
            && ranged(above, [0xff; 32]).status == CandidateResult::STATUS_MISS
            && ranged([0; 32], below).status == CandidateResult::STATUS_MISS
    }
}
