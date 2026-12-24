//! FIPS-202 Keccak-f\[1600\] / SHAKE256 Fiat–Shamir transcript & deterministic SplitMix64 PRNG.
//!
//! Zero external dependencies, domain-separated, deterministic across platforms.

use crate::field::ext_field::{ExtElem, ExtFieldParams, MAX_EXT_DEG};
use crate::field::goldilocks::{GOLDILOCKS_P, Gl2};

const RC: [u64; 24] = [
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

const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Keccak-f\[1600\] permutation.
pub fn keccak_f1600(st: &mut [u64; 25]) {
    for &rc in &RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                st[x + 5 * y] ^= d;
            }
        }
        let mut cur = st[1];
        for i in 0..24 {
            let j = PI[i];
            let tmp = st[j];
            st[j] = cur.rotate_left(RHO[i]);
            cur = tmp;
        }
        for y in 0..5 {
            let base = 5 * y;
            let t = [
                st[base],
                st[base + 1],
                st[base + 2],
                st[base + 3],
                st[base + 4],
            ];
            for x in 0..5 {
                st[base + x] = t[x] ^ ((!t[(x + 1) % 5]) & t[(x + 2) % 5]);
            }
        }
        st[0] ^= rc;
    }
}

/// FIPS-202 SHAKE256 sponge (rate = 136 bytes).
#[derive(Clone)]
pub struct Shake256 {
    state: [u64; 25],
    pos: usize,
    squeezing: bool,
}

impl Shake256 {
    const RATE: usize = 136;

    pub fn new() -> Self {
        Self {
            state: [0u64; 25],
            pos: 0,
            squeezing: false,
        }
    }

    pub fn absorb(&mut self, data: &[u8]) {
        assert!(!self.squeezing);
        for &b in data {
            let lane = self.pos / 8;
            let shift = (self.pos % 8) * 8;
            self.state[lane] ^= (b as u64) << shift;
            self.pos += 1;
            if self.pos == Self::RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }
    }

    fn finalize_if_needed(&mut self) {
        if !self.squeezing {
            let lane = self.pos / 8;
            let shift = (self.pos % 8) * 8;
            self.state[lane] ^= 0x1fu64 << shift;
            let last = (Self::RATE - 1) / 8;
            let lshift = ((Self::RATE - 1) % 8) * 8;
            self.state[last] ^= 0x80u64 << lshift;
            keccak_f1600(&mut self.state);
            self.pos = 0;
            self.squeezing = true;
        }
    }

    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.finalize_if_needed();
        for b in out.iter_mut() {
            let lane = self.pos / 8;
            let shift = (self.pos % 8) * 8;
            *b = ((self.state[lane] >> shift) & 0xff) as u8;
            self.pos += 1;
            if self.pos == Self::RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }
    }

    pub fn squeeze_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.squeeze(&mut buf);
        u64::from_le_bytes(buf)
    }

    pub fn squeeze_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.squeeze(&mut buf);
        u32::from_le_bytes(buf)
    }

    /// Initialize a 256-bit SHAKE256 XOF from a 32-byte seed and 64-bit domain separator.
    pub fn from_seed_domain(seed: &[u8; 32], domain: u64) -> Self {
        let mut s = Self::new();
        s.absorb(b"TALON_XOF_V1:");
        s.absorb(seed);
        s.absorb(&domain.to_le_bytes());
        s
    }

    #[inline]
    pub fn squeeze_rademacher(&mut self) -> i32 {
        if (self.squeeze_u64() & 1) == 0 { 1 } else { -1 }
    }
}

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Domain-separated Fiat–Shamir transcript backed by SHAKE256.
#[derive(Clone)]
pub struct Transcript {
    acc: Shake256,
    counter: u64,
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        let mut acc = Shake256::new();
        acc.absorb(b"TALON_V1:");
        acc.absorb(&(domain.len() as u64).to_le_bytes());
        acc.absorb(domain);
        Self { acc, counter: 0 }
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.acc.absorb(&[0x00]);
        self.acc.absorb(&(label.len() as u64).to_le_bytes());
        self.acc.absorb(label);
        self.acc.absorb(&(data.len() as u64).to_le_bytes());
        self.acc.absorb(data);
    }

    pub fn absorb_i64_slice(&mut self, label: &[u8], data: &[i64]) {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.absorb_bytes(label, &bytes);
    }

    pub fn absorb_ext(&mut self, label: &[u8], elem: &ExtElem, fp: ExtFieldParams) {
        self.absorb_bytes(label, &elem.to_bytes(fp));
    }

    pub fn absorb_gl2(&mut self, label: &[u8], elem: &Gl2) {
        self.absorb_bytes(label, &elem.to_bytes());
    }

    fn fork_squeeze(&mut self, label: &[u8]) -> Shake256 {
        self.counter += 1;
        let label_len = (label.len() as u64).to_le_bytes();
        let ctr = self.counter.to_le_bytes();
        let mut forked = self.acc.clone();
        forked.absorb(&[0x01]);
        forked.absorb(&label_len);
        forked.absorb(label);
        forked.absorb(&ctr);
        self.acc.absorb(&[0x02]);
        self.acc.absorb(&label_len);
        self.acc.absorb(label);
        self.acc.absorb(&ctr);
        forked
    }

    /// Fork a domain-separated 256-bit SHAKE256 XOF stream from the current transcript state.
    pub fn fork_xof(&mut self, label: &[u8]) -> Shake256 {
        self.fork_squeeze(label)
    }

    pub fn challenge_seed(&mut self, label: &[u8]) -> [u8; 32] {
        let mut s = self.fork_squeeze(label);
        let mut out = [0u8; 32];
        s.squeeze(&mut out);
        out
    }

    /// Sample a uniform element of `F_{p^e}` via rejection sampling.
    pub fn challenge_ext(&mut self, label: &[u8], fp: ExtFieldParams) -> ExtElem {
        let mut s = self.fork_squeeze(label);
        let mut c = [0u32; MAX_EXT_DEG];
        let p = fp.p;
        let limit = (u32::MAX / p) * p;
        for slot in c.iter_mut().take(fp.deg) {
            loop {
                let r = s.squeeze_u32();
                if r < limit {
                    *slot = r % p;
                    break;
                }
            }
        }
        ExtElem { c }
    }

    pub fn challenge_ext_vec(
        &mut self,
        label: &[u8],
        count: usize,
        fp: ExtFieldParams,
    ) -> Vec<ExtElem> {
        let mut s = self.fork_squeeze(label);
        let p = fp.p;
        let limit = (u32::MAX / p) * p;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let mut c = [0u32; MAX_EXT_DEG];
            for slot in c.iter_mut().take(fp.deg) {
                loop {
                    let r = s.squeeze_u32();
                    if r < limit {
                        *slot = r % p;
                        break;
                    }
                }
            }
            out.push(ExtElem { c });
        }
        out
    }

    /// Sample a uniform element of Goldilocks `F_{p^2}` via rejection sampling.
    pub fn challenge_gl2(&mut self, label: &[u8]) -> Gl2 {
        let mut s = self.fork_squeeze(label);
        let mut sample_base = || loop {
            let r = s.squeeze_u64();
            if r < GOLDILOCKS_P {
                return r;
            }
        };
        Gl2 {
            c0: sample_base(),
            c1: sample_base(),
        }
    }

    pub fn challenge_gl2_vec(&mut self, label: &[u8], count: usize) -> Vec<Gl2> {
        let mut s = self.fork_squeeze(label);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let c0 = loop {
                let r = s.squeeze_u64();
                if r < GOLDILOCKS_P {
                    break r;
                }
            };
            let c1 = loop {
                let r = s.squeeze_u64();
                if r < GOLDILOCKS_P {
                    break r;
                }
            };
            out.push(Gl2 { c0, c1 });
        }
        out
    }
}

/// Non-cryptographic SplitMix64 PRNG for deterministic test and benchmark witness generation ONLY.
/// Never use for Fiat–Shamir challenges or cryptographic matrix sampling; use [`Transcript::fork_xof`]
/// or [`Shake256::from_seed_domain`] instead.
#[derive(Clone, Copy)]
pub struct FastPrng {
    state: u64,
}

impl FastPrng {
    pub fn from_seed(seed: &[u8; 32], stream_id: u64) -> Self {
        let mut s = Shake256::new();
        s.absorb(seed);
        s.absorb(&stream_id.to_le_bytes());
        let mut state = s.squeeze_u64();
        if state == 0 {
            state = 0x9e3779b97f4a7c15;
        }
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_bin1(&mut self) -> i32 {
        let b = self.next_u64() & 3;
        match b {
            0 | 1 => 0,
            2 => 1,
            _ => -1,
        }
    }

    #[inline]
    pub fn next_rademacher(&mut self) -> i32 {
        if (self.next_u64() & 1) == 0 { 1 } else { -1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shake256_nist_empty() {
        let mut s = Shake256::new();
        let mut out = [0u8; 16];
        s.squeeze(&mut out);
        assert_eq!(
            out,
            [
                0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e,
                0xeb, 0x24
            ]
        );
    }

    #[test]
    fn test_fork_squeeze_label_domain_separation() {
        let mut t1 = Transcript::new(b"dom");
        let mut t2 = Transcript::new(b"dom");
        let _ = t1.challenge_seed(b"label_a");
        let _ = t2.challenge_seed(b"label_b");
        assert_ne!(t1.challenge_seed(b"next"), t2.challenge_seed(b"next"));
    }
}
