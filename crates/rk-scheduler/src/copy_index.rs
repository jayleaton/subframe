//! Zero-allocation fixed-capacity n-gram (`4-gram` + `2-gram`) copy index for speculative drafting.

const COPY_TABLE_SIZE: usize = 1024;
const COPY_TABLE_MASK: usize = COPY_TABLE_SIZE - 1;

/// Zero-allocation fixed-capacity n-gram (`4-gram` + `2-gram`) copy index for speculative drafting.
#[derive(Debug, Clone)]
pub struct CopyIndex {
    history: Vec<u32>,
    len: usize,
    pos: usize,
    table4: [u32; COPY_TABLE_SIZE],
    table2: [u32; COPY_TABLE_SIZE],
    generation: u32,
    gen4: [u32; COPY_TABLE_SIZE],
    gen2: [u32; COPY_TABLE_SIZE],
}

impl CopyIndex {
    /// Allocate fixed history storage once (no further allocations during `reset` / `push` / `graft_tail`).
    #[must_use]
    pub fn with_capacity(max_history: usize) -> Self {
        let cap = max_history.max(64);
        Self {
            history: vec![0u32; cap],
            len: 0,
            pos: 0,
            table4: [0; COPY_TABLE_SIZE],
            table2: [0; COPY_TABLE_SIZE],
            generation: 1,
            gen4: [0; COPY_TABLE_SIZE],
            gen2: [0; COPY_TABLE_SIZE],
        }
    }

    /// Clear logical history in O(1) without heap allocation.
    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
        self.pos = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.gen4.fill(0);
            self.gen2.fill(0);
            self.generation = 1;
        }
    }

    /// Push one committed token into the ring history and update 4-gram / 2-gram lookup tables.
    #[inline]
    pub fn push_token(&mut self, token: u32) {
        let cap = self.history.len();
        let idx = self.pos;
        self.history[idx] = token;
        self.pos = (self.pos + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }

        if self.len >= 2 {
            let t0 = self.at_rev(1);
            let t1 = self.at_rev(0);
            let h2 = hash2(t0, t1);
            self.table2[h2] = idx as u32;
            self.gen2[h2] = self.generation;
        }
        if self.len >= 4 {
            let t0 = self.at_rev(3);
            let t1 = self.at_rev(2);
            let t2 = self.at_rev(1);
            let t3 = self.at_rev(0);
            let h4 = hash4(t0, t1, t2, t3);
            self.table4[h4] = idx as u32;
            self.gen4[h4] = self.generation;
        }
    }

    #[inline]
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    #[inline]
    fn at_rev(&self, back: usize) -> u32 {
        let cap = self.history.len();
        let idx = (self.pos + cap - 1 - back) % cap;
        self.history[idx]
    }

    /// Look up up to `max_width` continuation tokens after `anchor` using 4-gram then 2-gram match.
    #[inline]
    pub fn propose_copy(&self, anchor: u32, out: &mut [u32], max_width: usize) -> usize {
        if self.len < 2 {
            return 0;
        }
        let gram4 =
            (self.len >= 3).then(|| [self.at_rev(2), self.at_rev(1), self.at_rev(0), anchor]);
        let gram2 = Some([self.at_rev(0), anchor]);
        self.propose_copy_context(gram4, gram2, out, max_width)
    }

    #[inline]
    fn propose_copy_context(
        &self,
        gram4: Option<[u32; 4]>,
        gram2: Option<[u32; 2]>,
        out: &mut [u32],
        max_width: usize,
    ) -> usize {
        let cap = self.history.len();
        let limit = max_width.min(out.len());
        if limit == 0 || self.len < 2 {
            return 0;
        }

        let mut match_end: Option<usize> = None;
        if self.len >= 4
            && let Some([t0, t1, t2, t3]) = gram4
        {
            let h4 = hash4(t0, t1, t2, t3);
            if self.gen4[h4] == self.generation {
                let end_idx = self.table4[h4] as usize;
                if self.history[end_idx] == t3
                    && self.history[(end_idx + cap - 1) % cap] == t2
                    && self.history[(end_idx + cap - 2) % cap] == t1
                    && self.history[(end_idx + cap - 3) % cap] == t0
                {
                    match_end = Some(end_idx);
                }
            }
        }

        if match_end.is_none()
            && let Some([t0, t1]) = gram2
        {
            let h2 = hash2(t0, t1);
            if self.gen2[h2] == self.generation {
                let end_idx = self.table2[h2] as usize;
                if self.history[end_idx] == t1 && self.history[(end_idx + cap - 1) % cap] == t0 {
                    match_end = Some(end_idx);
                }
            }
        }

        let Some(end_idx) = match_end else {
            return 0;
        };

        let mut written = 0usize;
        let mut cursor = (end_idx + 1) % cap;
        let newest = self.pos;
        while written < limit && cursor != newest {
            out[written] = self.history[cursor];
            written += 1;
            cursor = (cursor + 1) % cap;
        }
        written
    }

    /// Graft n-gram copy continuation onto a draft buffer after the high-confidence prefix.
    ///
    /// Returns the resulting draft width `<= max_width`.
    #[inline]
    pub fn graft_tail(
        &self,
        anchor: u32,
        draft_buf: &mut [u32],
        current_len: usize,
        max_width: usize,
        confidences: Option<&[f32]>,
        min_conf: f32,
    ) -> usize {
        let limit = max_width.min(draft_buf.len());
        if limit == 0 {
            return 0;
        }
        let keep_len = if let Some(confs) = confidences {
            let mut k = 0usize;
            while k < current_len.min(confs.len()).min(limit) && confs[k] >= min_conf {
                k += 1;
            }
            k
        } else {
            current_len.min(limit)
        };

        let rem = limit.saturating_sub(keep_len);
        if rem == 0 {
            return keep_len;
        }

        let ctx_at = |offset: usize| -> Option<u32> {
            if offset < keep_len {
                Some(draft_buf[keep_len - 1 - offset])
            } else if offset == keep_len {
                Some(anchor)
            } else {
                let hist_back = offset - keep_len - 1;
                (hist_back < self.len).then(|| self.at_rev(hist_back))
            }
        };
        let gram4 = match (ctx_at(3), ctx_at(2), ctx_at(1), ctx_at(0)) {
            (Some(t0), Some(t1), Some(t2), Some(t3)) => Some([t0, t1, t2, t3]),
            _ => None,
        };
        let gram2 = match (ctx_at(1), ctx_at(0)) {
            (Some(t0), Some(t1)) => Some([t0, t1]),
            _ => None,
        };
        let grafted = self.propose_copy_context(gram4, gram2, &mut draft_buf[keep_len..limit], rem);
        if grafted > 0 {
            keep_len + grafted
        } else {
            current_len.min(limit)
        }
    }
}

#[inline]
const fn hash2(a: u32, b: u32) -> usize {
    let x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((x ^ (x >> 32)) as usize) & COPY_TABLE_MASK
}

#[inline]
const fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
    let x = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (d as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    ((x ^ (x >> 33)) as usize) & COPY_TABLE_MASK
}
