//! Zero-allocation FIPS 180-4 SHA-256 implementation and streaming token hasher.

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Stack-only incremental FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Construct a fresh SHA-256 state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    /// Reset state in place without allocation.
    #[inline]
    pub fn reset(&mut self) {
        self.state = H0;
        self.buf_len = 0;
        self.total_bytes = 0;
    }

    /// Feed arbitrary bytes into the hash state with zero heap allocations.
    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            compress(&mut self.state, &block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalize a copy of the current state without mutating `self`.
    #[must_use]
    pub fn finalize_clone(&self) -> [u8; 32] {
        let mut state = self.state;
        let mut block = [0u8; 64];
        block[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        block[self.buf_len] = 0x80;

        if self.buf_len >= 56 {
            compress(&mut state, &block);
            block = [0u8; 64];
        }

        let bit_len = self.total_bytes.wrapping_mul(8);
        block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut state, &block);

        let mut out = [0u8; 32];
        for (i, word) in state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// One-shot SHA-256 digest of a byte slice.
    #[must_use]
    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize_clone()
    }
}

#[inline]
fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, slot) in w.iter_mut().enumerate().take(16) {
        let b = i * 4;
        *slot = u32::from_be_bytes([block[b], block[b + 1], block[b + 2], block[b + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// 32-byte SHA-256 digest of a generated token stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TokenHashDigest(pub [u8; 32]);

impl TokenHashDigest {
    /// Full 64-character lowercase hexadecimal digest (`recipe_kit.token_sha256`).
    #[must_use]
    pub fn hex64(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    /// 12-character lowercase hexadecimal prefix (`recipe_kit.token_sha`).
    #[must_use]
    pub fn hex12(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(12);
        for &byte in &self.0[..6] {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    /// First 8 bytes interpreted as a little-endian `u64` content hash.
    #[must_use]
    pub const fn prefix_u64(&self) -> u64 {
        u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ])
    }
}

/// Zero-allocation streaming SHA-256 hasher over generated `u32` token IDs.
#[derive(Debug, Clone, Default)]
pub struct TokenHasher {
    inner: Sha256,
    count: u64,
}

impl TokenHasher {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: Sha256::new(),
            count: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.count = 0;
    }

    /// Append one token ID in canonical little-endian byte order.
    #[inline]
    pub fn push_token(&mut self, token_id: u32) {
        self.inner.update(&token_id.to_le_bytes());
        self.count += 1;
    }

    /// Append a slice of token IDs.
    #[inline]
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    /// Number of tokens hashed so far.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Snapshot the current SHA-256 digest without consuming the hasher.
    #[must_use]
    pub fn digest(&self) -> TokenHashDigest {
        TokenHashDigest(self.inner.finalize_clone())
    }

    /// Convenience one-shot hash for a token slice.
    #[must_use]
    pub fn hash_tokens(tokens: &[u32]) -> TokenHashDigest {
        let mut h = Self::new();
        h.push_tokens(tokens);
        h.digest()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_fips_180_4_test_vectors() {
        let empty = TokenHashDigest(Sha256::digest(b"")).hex64();
        assert_eq!(
            empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let abc = TokenHashDigest(Sha256::digest(b"abc")).hex64();
        assert_eq!(
            abc,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let two_block = TokenHashDigest(Sha256::digest(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        ))
        .hex64();
        assert_eq!(
            two_block,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn streaming_token_hasher_matches_oneshot_and_detects_single_flip() {
        let tokens = [11u32, 22, 33, 44, 55, 66, 77, 88];
        let mut stream = TokenHasher::new();
        for &t in &tokens {
            stream.push_token(t);
        }
        let d1 = stream.digest();
        let d2 = TokenHasher::hash_tokens(&tokens);
        assert_eq!(d1, d2);
        assert_eq!(d1.hex12(), &d1.hex64()[..12]);

        let mut perturbed = tokens;
        perturbed[4] ^= 1;
        assert_ne!(d1, TokenHasher::hash_tokens(&perturbed));
    }
}
