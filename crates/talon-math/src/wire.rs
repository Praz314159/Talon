//! Canonical binary serialization primitives and exact bit-packed signed integer codecs.
//!
//! Every proof and commitment in Talon implements deterministic `to_bytes()` / `from_bytes()`
//! over [`ByteWriter`] and [`ByteReader`] so reported proof sizes equal exact serialized byte lengths.

use crate::error::WireError;

/// Exact byte count for `count` signed integers packed at `bits_per_elem` bits each.
#[inline]
pub const fn packed_signed_bytes(count: usize, bits_per_elem: u32) -> usize {
    (count * bits_per_elem as usize + 7) / 8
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
}
