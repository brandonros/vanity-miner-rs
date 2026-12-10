//! SHAKE256 (FIPS 202): Keccak-f[1600] sponge with a 136-byte rate.
//! No allocation, so the same code runs on host and device.

const RATE: usize = 136;

const ROUND_CONSTANTS: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// Rotation offsets and lane order of the combined rho and pi steps.
const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

pub fn keccak_f1600(state: &mut [u64; 25]) {
    for round_constant in ROUND_CONSTANTS {
        // theta
        let mut columns = [0u64; 5];
        for x in 0..5 {
            columns[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = columns[(x + 4) % 5] ^ columns[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        // rho and pi
        let mut carried = state[1];
        for i in 0..24 {
            let next = state[PI[i]];
            state[PI[i]] = carried.rotate_left(RHO[i]);
            carried = next;
        }
        // chi
        for y in 0..5 {
            let row = [
                state[5 * y],
                state[5 * y + 1],
                state[5 * y + 2],
                state[5 * y + 3],
                state[5 * y + 4],
            ];
            for x in 0..5 {
                state[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        // iota
        state[0] ^= round_constant;
    }
}

/// Incremental SHAKE256: absorb any number of times, then squeeze.
#[derive(Clone)]
pub struct Shake256 {
    state: [u64; 25],
    offset: usize,
}

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake256 {
    pub const fn new() -> Self {
        Self {
            state: [0; 25],
            offset: 0,
        }
    }

    fn xor_byte(&mut self, index: usize, byte: u8) {
        self.state[index / 8] ^= u64::from(byte) << (8 * (index % 8));
    }

    pub fn absorb(mut self, input: &[u8]) -> Self {
        for &byte in input {
            self.xor_byte(self.offset, byte);
            self.offset += 1;
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
        }
        self
    }

    /// Pads, then fills `output` from the start of the squeeze stream.
    pub fn squeeze(mut self, output: &mut [u8]) {
        self.xor_byte(self.offset, 0x1f);
        self.xor_byte(RATE - 1, 0x80);
        keccak_f1600(&mut self.state);
        let mut position = 0;
        for byte in output.iter_mut() {
            if position == RATE {
                keccak_f1600(&mut self.state);
                position = 0;
            }
            *byte = (self.state[position / 8] >> (8 * (position % 8))) as u8;
            position += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shake(input: &[u8], len: usize) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec![0; len];
        Shake256::new().absorb(input).squeeze(&mut out);
        out
    }

    #[test]
    fn nist_vectors() {
        assert_eq!(
            hex::encode(shake(b"", 32)),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
        );
        assert_eq!(
            hex::encode(shake(b"abc", 32)),
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
        );
    }

    #[test]
    fn multi_block_absorb_and_squeeze() {
        // Python: hashlib.shake_256(bytes(range(200))).hexdigest(300)[-64:]
        let input: alloc::vec::Vec<u8> = (0..200u8).collect();
        let split = Shake256::new().absorb(&input[..7]).absorb(&input[7..]);
        let mut a = [0u8; 300];
        let mut b = [0u8; 300];
        split.squeeze(&mut a);
        Shake256::new().absorb(&input).squeeze(&mut b);
        assert_eq!(a, b);
        assert_eq!(a[..32], shake(&input, 32)[..]);
        assert_eq!(
            hex::encode(&a[268..]),
            "c53c23e716c670c4db23c67901358ae64f3f0ccedfa05b29e84e1a11a635bfe7"
        );
    }
}
