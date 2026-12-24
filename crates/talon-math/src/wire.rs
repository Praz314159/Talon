//! Canonical binary serialization primitives and exact bit-packed signed integer codecs.
//!
//! Every proof and commitment in Talon implements deterministic `to_bytes()` / `from_bytes()`
//! over [`ByteWriter`] and [`ByteReader`] so reported proof sizes equal exact serialized byte lengths.

use crate::error::WireError;

/// Maximum unary quotient run length accepted by [`ByteReader::read_golomb_rice_i64_fixed`] (DoS guard).
pub const MAX_GOLOMB_RICE_QUOTIENT: u64 = 1_048_576;

/// ZigZag-encode a signed `i64` to `u64` (`0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, ...`).
#[inline(always)]
pub const fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Inverse of [`zigzag_encode`].
#[inline(always)]
pub const fn zigzag_decode(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

/// Choose the optimal Golomb–Rice shift parameter `k in 0..=48` minimizing exact bit length
/// of `slice` under ZigZag + Rice(`k`) coding.
pub fn optimal_golomb_rice_k(slice: &[i64]) -> u8 {
    if slice.is_empty() {
        return 0;
    }
    let mut sum: u128 = 0;
    for &v in slice {
        sum += zigzag_encode(v) as u128;
    }
    let mean = sum / (slice.len() as u128);
    let est = if mean == 0 {
        0u8
    } else {
        (127 - mean.leading_zeros()).min(48) as u8
    };
    // Check `est - 1 ..= est + 1` for the exact minimum bit length!
    let lo = est.saturating_sub(1);
    let hi = (est + 1).min(48);
    let mut best_k = est;
    let mut best_bits = u128::MAX;
    for k in lo..=hi {
        let mut bits: u128 = 0;
        for &v in slice {
            let q = zigzag_encode(v) >> k;
            bits += (k as u128) + 1 + (q as u128);
        }
        if bits < best_bits {
            best_bits = bits;
            best_k = k;
        }
    }
    best_k
}

/// Exact canonical byte length of `write_golomb_rice_i64_fixed(slice)`:
/// 1 byte Rice parameter `k` + `ceil(total_bits / 8)` payload bytes.
pub fn golomb_rice_i64_bytes(slice: &[i64]) -> usize {
    let k = optimal_golomb_rice_k(slice);
    let mut bits: u128 = 0;
    for &v in slice {
        bits += (k as u128) + 1 + ((zigzag_encode(v) >> k) as u128);
    }
    1 + bits.div_ceil(8) as usize
}

/// Exact byte count for `count` signed integers packed at `bits_per_elem` bits each.
#[inline]
pub const fn packed_signed_bytes(count: usize, bits_per_elem: u32) -> usize {
    (count * bits_per_elem as usize).div_ceil(8)
}

/// Minimum bit-width `b in 1..=64` such that every `v in slice` satisfies `|v| < 2^{b-1}`
/// (or `b = 64` for arbitrary `i64`).
#[inline]
pub fn min_signed_bit_width(slice: &[i64]) -> u8 {
    let mut max_abs = 0u64;
    for &v in slice {
        let a = v.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return 1;
    }
    let mag_bits = 64 - max_abs.leading_zeros();
    if mag_bits >= 63 {
        64
    } else {
        (mag_bits + 1) as u8
    }
}

/// Append-only canonical little-endian byte writer.
#[derive(Clone, Debug, Default)]
pub struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Write a slice of signed `i64`s using compact two's-complement bit-packing:
    /// `1` byte bit-width (`b in 1..=64`) followed by `ceil(len * b / 8)` packed bytes.
    /// Length is fixed by the protocol context (or written separately by the caller).
    pub fn write_packed_i64_fixed(&mut self, slice: &[i64]) {
        let bits = min_signed_bit_width(slice);
        self.write_u8(bits);
        if bits == 64 {
            for &v in slice {
                self.write_i64(v);
            }
            return;
        }
        let mask: u64 = (1u64 << bits) - 1;
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;
        for &v in slice {
            let enc = (v as u64) & mask;
            acc |= (enc as u128) << acc_bits;
            acc_bits += bits as u32;
            while acc_bits >= 8 {
                self.buf.push((acc & 0xFF) as u8);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
        if acc_bits > 0 {
            self.buf.push((acc & 0xFF) as u8);
        }
    }

    /// Write a length-prefixed (`u32`) bit-packed signed `i64` slice.
    pub fn write_packed_i64_vec(&mut self, slice: &[i64]) {
        self.write_u32(slice.len() as u32);
        self.write_packed_i64_fixed(slice);
    }

    /// Write a slice of signed `i64`s using canonical ZigZag + Golomb–Rice coding:
    /// 1 byte shift parameter `k in 0..=48`, followed by tightly packed LSB-first
    /// `(k raw low bits, unary quotient = q ones + single 0 bit)` for each entry.
    /// Zero-padded to the final byte boundary.
    pub fn write_golomb_rice_i64_fixed(&mut self, slice: &[i64]) {
        let k = optimal_golomb_rice_k(slice);
        self.write_u8(k);
        let mask: u64 = if k == 0 { 0 } else { (1u64 << k) - 1 };
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;
        let flush = |buf: &mut Vec<u8>, acc: &mut u128, acc_bits: &mut u32| {
            while *acc_bits >= 8 {
                buf.push((*acc & 0xFF) as u8);
                *acc >>= 8;
                *acc_bits -= 8;
            }
        };
        for &v in slice {
            let u = zigzag_encode(v);
            if k > 0 {
                acc |= ((u & mask) as u128) << acc_bits;
                acc_bits += k as u32;
                flush(&mut self.buf, &mut acc, &mut acc_bits);
            }
            let mut q = u >> k;
            // Write `q` one-bits in chunks of up to 32 bits, followed by a single zero-bit
            while q >= 32 {
                acc |= (u32::MAX as u128) << acc_bits;
                acc_bits += 32;
                q -= 32;
                flush(&mut self.buf, &mut acc, &mut acc_bits);
            }
            if q > 0 {
                acc |= (((1u64 << q) - 1) as u128) << acc_bits;
                acc_bits += q as u32;
            }
            // Terminating 0 bit
            acc_bits += 1;
            flush(&mut self.buf, &mut acc, &mut acc_bits);
        }
        if acc_bits > 0 {
            self.buf.push((acc & 0xFF) as u8);
        }
    }

    /// Write a slice of unsigned `u64`s in `[0, 2^bits)` packed tightly into `ceil(len * bits / 8)` bytes.
    pub fn write_packed_u64_fixed(&mut self, slice: &[u64], bits: u8) {
        debug_assert!((1..=64).contains(&bits));
        if bits == 64 {
            for &v in slice {
                self.write_u64(v);
            }
            return;
        }
        let mask: u64 = (1u64 << bits) - 1;
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;
        for &v in slice {
            debug_assert_eq!(v & !mask, 0);
            acc |= ((v & mask) as u128) << acc_bits;
            acc_bits += bits as u32;
            while acc_bits >= 8 {
                self.buf.push((acc & 0xFF) as u8);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
        if acc_bits > 0 {
            self.buf.push((acc & 0xFF) as u8);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// Cursor-based canonical little-endian byte reader with strict bounds & padding checks.
#[derive(Clone, Debug)]
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Assert that all bytes were consumed cleanly.
    #[inline]
    pub fn finish(self) -> Result<(), WireError> {
        let rem = self.remaining();
        if rem != 0 {
            return Err(WireError::TrailingBytes(rem));
        }
        Ok(())
    }

    #[inline]
    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        if self.remaining() < n {
            return Err(WireError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, WireError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    pub fn read_i64(&mut self) -> Result<i64, WireError> {
        Ok(self.read_u64()? as i64)
    }

    /// Decode `expected_len` bit-packed signed `i64`s written by [`ByteWriter::write_packed_i64_fixed`].
    pub fn read_packed_i64_fixed(&mut self, expected_len: usize) -> Result<Vec<i64>, WireError> {
        let bits = self.read_u8()?;
        if !(1..=64).contains(&bits) {
            return Err(WireError::InvalidBitWidth(bits));
        }
        if bits == 64 {
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..expected_len {
                out.push(self.read_i64()?);
            }
            if bits != min_signed_bit_width(&out) {
                return Err(WireError::InvalidBitWidth(bits));
            }
            return Ok(out);
        }
        let total_bytes = packed_signed_bytes(expected_len, bits as u32);
        let raw = self.read_bytes(total_bytes)?;
        let mask: u64 = (1u64 << bits) - 1;
        let sign_bit: u64 = 1u64 << (bits - 1);
        let sign_ext: u64 = !mask;
        let mut out = Vec::with_capacity(expected_len);
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;
        let mut idx = 0usize;
        for _ in 0..expected_len {
            while acc_bits < bits as u32 {
                acc |= (raw[idx] as u128) << acc_bits;
                idx += 1;
                acc_bits += 8;
            }
            let enc = (acc as u64) & mask;
            acc >>= bits as u32;
            acc_bits -= bits as u32;
            let signed = if (enc & sign_bit) != 0 {
                (enc | sign_ext) as i64
            } else {
                enc as i64
            };
            out.push(signed);
        }
        // Reject non-zero trailing padding bits for strict canonical encoding!
        if acc != 0 {
            return Err(WireError::NonZeroPadding);
        }
        if bits != min_signed_bit_width(&out) {
            return Err(WireError::InvalidBitWidth(bits));
        }
        Ok(out)
    }

    /// Decode a length-prefixed packed `i64` vector, enforcing `len <= max_len`.
    pub fn read_packed_i64_vec(&mut self, max_len: usize) -> Result<Vec<i64>, WireError> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(WireError::LengthMismatch {
                expected: max_len,
                got: len,
            });
        }
        self.read_packed_i64_fixed(len)
    }

    /// Decode `expected_len` signed `i64`s written by [`ByteWriter::write_golomb_rice_i64_fixed`],
    /// strictly verifying canonical zero-padding on the final byte.
    pub fn read_golomb_rice_i64_fixed(
        &mut self,
        expected_len: usize,
    ) -> Result<Vec<i64>, WireError> {
        let k = self.read_u8()?;
        if k > 48 {
            return Err(WireError::InvalidBitWidth(k));
        }
        let mask: u64 = if k == 0 { 0 } else { (1u64 << k) - 1 };
        let mut out = Vec::with_capacity(expected_len);
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;

        for _ in 0..expected_len {
            let rem = if k > 0 {
                while acc_bits < k as u32 {
                    acc |= (self.read_u8()? as u128) << acc_bits;
                    acc_bits += 8;
                }
                let r = (acc as u64) & mask;
                acc >>= k as u32;
                acc_bits -= k as u32;
                r
            } else {
                0u64
            };

            let mut q = 0u64;
            loop {
                if acc_bits == 0 {
                    acc = self.read_u8()? as u128;
                    acc_bits = 8;
                }
                let bit = (acc & 1) as u64;
                acc >>= 1;
                acc_bits -= 1;
                if bit == 0 {
                    break;
                }
                q += 1;
                // Guard against absurd unary runs / shift overflow
                if q > MAX_GOLOMB_RICE_QUOTIENT || q > (u64::MAX >> k) {
                    return Err(WireError::InvalidBitWidth(k));
                }
            }
            let u = (q << k) | rem;
            out.push(zigzag_decode(u));
        }
        // Strict canonical check: unused high bits of the last consumed byte must be zero
        if acc != 0 {
            return Err(WireError::NonZeroPadding);
        }
        if k != optimal_golomb_rice_k(&out) {
            return Err(WireError::InvalidBitWidth(k));
        }
        Ok(out)
    }

    /// Decode `expected_len` unsigned `u64`s packed at `bits` bits each.
    pub fn read_packed_u64_fixed(
        &mut self,
        expected_len: usize,
        bits: u8,
    ) -> Result<Vec<u64>, WireError> {
        if !(1..=64).contains(&bits) {
            return Err(WireError::InvalidBitWidth(bits));
        }
        if bits == 64 {
            let mut out = Vec::with_capacity(expected_len);
            for _ in 0..expected_len {
                out.push(self.read_u64()?);
            }
            return Ok(out);
        }
        let total_bytes = packed_signed_bytes(expected_len, bits as u32);
        let raw = self.read_bytes(total_bytes)?;
        let mask: u64 = (1u64 << bits) - 1;
        let mut out = Vec::with_capacity(expected_len);
        let mut acc: u128 = 0;
        let mut acc_bits: u32 = 0;
        let mut idx = 0usize;
        for _ in 0..expected_len {
            while acc_bits < bits as u32 {
                acc |= (raw[idx] as u128) << acc_bits;
                idx += 1;
                acc_bits += 8;
            }
            out.push((acc as u64) & mask);
            acc >>= bits as u32;
            acc_bits -= bits as u32;
        }
        if acc != 0 {
            return Err(WireError::NonZeroPadding);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_packed_i64_roundtrip_and_negative_cases() {
        let cases: &[&[i64]] = &[
            &[],
            &[0, 0, 0, 0],
            &[-1, 0, 1, -1, 1],
            &[-128, -127, 0, 127, -64, 63],
            &[-9720, 9720, -1, 1, 0, 42, -8748],
            &[i64::MIN, i64::MAX, -1, 0, 1, -123456789012345],
        ];
        for &vals in cases {
            let mut w = ByteWriter::new();
            w.write_packed_i64_vec(vals);
            let bytes = w.into_bytes();

            let mut r = ByteReader::new(&bytes);
            let got = r.read_packed_i64_vec(vals.len().max(1)).unwrap();
            r.finish().unwrap();
            assert_eq!(got, vals);

            // Truncation must fail cleanly
            if !bytes.is_empty() {
                let mut rt = ByteReader::new(&bytes[..bytes.len() - 1]);
                assert!(rt.read_packed_i64_vec(vals.len().max(1)).is_err());
            }
            // Trailing byte must fail cleanly
            let mut extra = bytes.clone();
            extra.push(0);
            let mut re = ByteReader::new(&extra);
            let _ = re.read_packed_i64_vec(vals.len().max(1)).unwrap();
            assert!(matches!(re.finish(), Err(WireError::TrailingBytes(1))));
        }
    }

    #[test]
    fn test_golomb_rice_roundtrip_and_compression() {
        let cases: &[&[i64]] = &[
            &[],
            &[0, 0, 0, 0],
            &[-1, 0, 1, -1, 1, 2, -2, 0, 0, 100],
            &[-128, -5, 0, 7, 127, -64, 63, 1000, -999],
            &[0, 1, -1, 50_000, -50_000, 12, -13, 4, -3],
        ];
        for &vals in cases {
            let mut w = ByteWriter::new();
            w.write_golomb_rice_i64_fixed(vals);
            let bytes = w.into_bytes();
            assert_eq!(bytes.len(), golomb_rice_i64_bytes(vals));

            let mut r = ByteReader::new(&bytes);
            let got = r.read_golomb_rice_i64_fixed(vals.len()).unwrap();
            r.finish().unwrap();
            assert_eq!(got, vals);

            if !vals.is_empty() {
                let mut rt = ByteReader::new(&bytes[..bytes.len() - 1]);
                assert!(rt.read_golomb_rice_i64_fixed(vals.len()).is_err());
            }
        }
    }

    #[test]
    fn test_canonical_bit_width_and_rice_k_rejected() {
        // Non-minimal packed bit width (zeros encoded with bits = 4 instead of 1)
        let bad_packed = [4u8, 0u8, 0u8];
        let mut r = ByteReader::new(&bad_packed);
        assert!(r.read_packed_i64_fixed(4).is_err());

        // Non-optimal Golomb-Rice k (zeros encoded with k = 2 instead of 0)
        // 4 zeros at k=2: each needs 2 zero bits + 1 terminating 0 bit = 12 zero bits = 2 bytes
        let bad_gr = [2u8, 0u8, 0u8];
        let mut rg = ByteReader::new(&bad_gr);
        assert!(rg.read_golomb_rice_i64_fixed(4).is_err());

        // Overflowing k=0 unary run / DoS cap rejection (all 1-bits truncated or too long)
        let bad_unary = vec![0u8, 0xFF, 0xFF, 0xFF, 0xFF];
        let mut ru = ByteReader::new(&bad_unary);
        assert!(ru.read_golomb_rice_i64_fixed(1).is_err());
    }
}
