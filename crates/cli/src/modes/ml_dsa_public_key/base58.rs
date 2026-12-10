//! Bitcoin-alphabet base58 of the raw 1952-byte public key.
//!
//! A key without a leading zero byte encodes to 2665 or 2666 digits. For each
//! length, the keys whose encoding starts with a prefix form one interval of
//! big-endian integers; its bounds, truncated to the top 32 bytes, are a range
//! on `rho`. Keys that straddle a truncated bound pass the range test and are
//! settled by the exact host check.

use logic::modes::ml_dsa_public_key::{PUBLIC_KEY_BYTES, RHO_BYTES};
use num_bigint_dig::BigUint;

pub const ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
/// Leaves at least ~20 bits of `rho` below the prefix, so truncated-bound
/// false positives stay rare.
pub const MAX_PREFIX: usize = 40;
const KEY_BITS: usize = PUBLIC_KEY_BYTES * 8;
const REST_BITS: usize = (PUBLIC_KEY_BYTES - RHO_BYTES) * 8;

pub fn encode(bytes: &[u8]) -> String {
    let zeros = bytes.iter().take_while(|&&b| b == 0).count();
    let mut out = "1".repeat(zeros);
    if zeros < bytes.len() {
        let digits = BigUint::from_bytes_be(&bytes[zeros..]).to_radix_be(58);
        out.extend(digits.iter().map(|&d| ALPHABET[d as usize] as char));
    }
    out
}

/// The two `rho` ranges (low, high, low, high) and the fraction of keys that
/// match the prefix.
pub fn rho_ranges(prefix: &str) -> Result<([[u8; RHO_BYTES]; 4], f64), String> {
    if prefix.is_empty() || prefix.len() > MAX_PREFIX {
        return Err(format!(
            "base58 prefix must have 1 to {MAX_PREFIX} characters"
        ));
    }
    let mut value = BigUint::from(0u32);
    for c in prefix.bytes() {
        let digit = ALPHABET
            .iter()
            .position(|&a| a == c)
            .ok_or("base58 prefix may use only 1-9, A-Z and a-z without 0, O, I or l")?;
        value = value * 58u32 + digit as u32;
    }
    if prefix.starts_with('1') {
        return Err("a leading '1' encodes a zero byte; start the base58 prefix with 2-z".into());
    }
    let one = BigUint::from(1u32);
    let max = (one.clone() << KEY_BITS) - 1u32;
    let min = one << (KEY_BITS - 8);
    let mut scale = BigUint::from(1u32);
    let mut ranges = [
        [0xff; RHO_BYTES],
        [0; RHO_BYTES],
        [0xff; RHO_BYTES],
        [0; RHO_BYTES],
    ];
    let mut fraction = 0.0;
    let mut length = prefix.len();
    while length < 2665 {
        scale = scale * 58u32;
        length += 1;
    }
    for slot in [0, 2] {
        let low = (&value * &scale).max(min.clone());
        let high = ((&value + 1u32) * &scale - 1u32).min(max.clone());
        if low <= high {
            fraction += top_f64(&(&high - &low + 1u32));
            ranges[slot] = top_bytes(&low);
            ranges[slot + 1] = top_bytes(&high);
        }
        scale = scale * 58u32;
    }
    if fraction == 0.0 {
        return Err("no ML-DSA-65 public key encodes with this base58 prefix".into());
    }
    Ok((ranges, fraction))
}

fn top_bytes(value: &BigUint) -> [u8; RHO_BYTES] {
    let bytes = (value >> REST_BITS).to_bytes_be();
    let mut out = [0; RHO_BYTES];
    out[RHO_BYTES - bytes.len()..].copy_from_slice(&bytes);
    out
}

/// `width / 2^KEY_BITS` as a float.
fn top_f64(width: &BigUint) -> f64 {
    let top = top_bytes(width);
    let mut fraction = 0.0;
    for (i, &b) in top.iter().enumerate() {
        fraction += f64::from(b) * 2f64.powi(-8 * (i as i32 + 1));
    }
    // Widths below one rho step still match about width / 2^KEY_BITS keys.
    fraction.max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_standard_vectors() {
        assert_eq!(encode(b"hello world"), "StV1DL6CwTryKyV");
        assert_eq!(encode(&[0, 0, 1]), "112");
        assert_eq!(encode(&[0, 0]), "11");
    }

    #[test]
    fn key_lengths_and_first_digit_limits() {
        let mut key = vec![0xff; PUBLIC_KEY_BYTES];
        assert_eq!(encode(&key).len(), 2666);
        key[0] = 1;
        assert_eq!(encode(&key).len(), 2665);
        // The largest key starts with the highest possible first digit.
        let top = encode(&[0xff; PUBLIC_KEY_BYTES]).as_bytes()[0];
        let (_, fraction) = rho_ranges(std::str::from_utf8(&[top]).unwrap()).unwrap();
        assert!(fraction > 0.0);
    }

    #[test]
    fn ranges_contain_exactly_matching_keys() {
        for prefix in ["2", "Near", "zz", "P"] {
            let (ranges, fraction) = rho_ranges(prefix).unwrap();
            assert!(fraction > 0.0 && fraction < 1.0);
            let mut request = logic::modes::ml_dsa_public_key::MlDsaPublicRequest::new([0; 32], 0);
            request.use_ranges = 1;
            request.ranges = ranges;
            for slot in [0, 2] {
                if ranges[slot] > ranges[slot + 1] {
                    continue;
                }
                // Keys strictly inside a range, at both ends, encode with the prefix.
                for mut rho in [ranges[slot], ranges[slot + 1]] {
                    let step = if rho == ranges[slot] { 1i32 } else { -1 };
                    let last = &mut rho[RHO_BYTES - 1];
                    *last = (*last as i32 + step) as u8;
                    assert!(request.rho_in_ranges(&rho));
                    let mut key = vec![0x80; PUBLIC_KEY_BYTES];
                    key[..RHO_BYTES].copy_from_slice(&rho);
                    assert!(encode(&key).starts_with(prefix), "{prefix}");
                }
            }
        }
    }

    #[test]
    fn rejects_bad_prefixes() {
        for prefix in ["", "0abc", "Oops", "l", "I", "1abc", &"2".repeat(41)] {
            assert!(rho_ranges(prefix).is_err(), "{prefix}");
        }
    }

    #[test]
    fn high_first_digits_are_rarer() {
        let (_, low) = rho_ranges("2").unwrap();
        let (_, high) = rho_ranges("z").unwrap();
        assert!(low > 10.0 * high);
    }
}
