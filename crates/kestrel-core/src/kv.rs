//! Paged Q8 KV cache for the QSA layers (§3, §5.5): 64-token pages,
//! Q8A32 quantization (one f32 scale per 32 elements), copy-on-write
//! page sharing for fork/branch, mean-pooled K summaries per page for
//! sparse block selection.

use crate::config::ModelConfig;

/// Quantize `src` into Q8A32: per 32-element group, `scale = max|x|/127`,
/// bytes are `round(x/scale)` clamped to [-127,127] (0 scale → zeros).
///
/// # Panics
/// Panics if `out_q.len() != src.len()` or the scale slice length is wrong.
pub fn quantize_q8a32(src: &[f32], out_q: &mut [i8], out_scales: &mut [f32]) {
    assert_eq!(out_q.len(), src.len());
    assert_eq!(out_scales.len(), src.len().div_ceil(32));
    for (g, chunk) in src.chunks(32).enumerate() {
        let max = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if max > 0.0 { max / 127.0 } else { 0.0 };
        out_scales[g] = scale;
        for (i, &x) in chunk.iter().enumerate() {
            out_q[g * 32 + i] = if scale > 0.0 {
                (x / scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
        }
    }
}

/// Inverse of [`quantize_q8a32`].
#[must_use]
pub fn dequantize_q8a32(q: &[i8], scales: &[f32]) -> Vec<f32> {
    q.iter()
        .enumerate()
        .map(|(i, &v)| f32::from(v) * scales[i / 32])
        .collect()
}

/// Raw contents of one physical page, exported/imported by
/// [`PagedKv::export_page`]/[`PagedKv::import_page`] so a snapshot can
/// move KV state between stores byte-exactly (§8.2 snapshot object).
#[derive(Debug, Clone, PartialEq)]
pub struct KvPageBytes {
    /// Quantized K+V bytes: `page_tokens` × `n_qsa` × `kv_elems`.
    pub data: Vec<i8>,
    /// Per-group Q8A32 scales parallel to `data`.
    pub scales: Vec<f32>,
    /// Physical tokens written into this page (max over sharers).
    pub filled: usize,
}

/// Committed Q8 KV view of one QSA layer in compact per-slot layout
/// (§5.5 decode-graph staging): the raw quantized slots the paged store
/// holds for the layer, rebuilt per position, plus the per-page running
/// K sums the §5.5 `qsa_block_select` page scoring consumes
/// (mean-pooled K = sum / committed count). This is the exact view the
/// daemon stages into the GPU KV buffers and the CPU oracle reads — one
/// structure, one source of truth.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaLayerKv {
    /// KV heads of the layer's KV geometry.
    pub kv_heads: usize,
    /// Head dim of the layer's KV geometry.
    pub head_dim: usize,
    /// Tokens per KV page.
    pub page_tokens: usize,
    /// Quantized K per committed slot: `kv_len × kv_half` bytes
    /// (`kv_half` = `kv_heads × head_dim`), slot = absolute position.
    pub k_data: Vec<i8>,
    /// Per-32-group Q8A32 scales parallel to `k_data` (`kv_len × groups`).
    pub k_scales: Vec<f32>,
    /// Quantized V per committed slot: `kv_len × kv_half` bytes.
    pub v_data: Vec<i8>,
    /// Per-32-group Q8A32 scales parallel to `v_data`.
    pub v_scales: Vec<f32>,
    /// Per-page running K sum over the page's committed slots (commit
    /// order), flat `[page][kv_half]` over the committed pages.
    pub page_k_sum: Vec<f32>,
    /// Committed slot count per logical page (commit order).
    pub page_counts: Vec<u32>,
    /// Committed KV length in slots (tokens).
    pub kv_len: u32,
}

impl QsaLayerKv {
    /// K (or V) elements per slot (`kv_heads × head_dim`).
    #[must_use]
    pub fn kv_half(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Q8A32 scale groups per slot (`ceil(kv_half / 32)`).
    #[must_use]
    pub fn k_groups(&self) -> usize {
        self.kv_half().div_ceil(32)
    }

    /// Dequantized K of committed slot `slot` (`kv_half` values) — the
    /// exact values attention consumes (`flash_decode_sparse` dequants
    /// inline; Axiom 5).
    ///
    /// # Panics
    /// Panics if `slot >= kv_len` (caller contract, like slice indexing).
    #[must_use]
    pub fn k_dequant(&self, slot: usize) -> Vec<f32> {
        let half = self.kv_half();
        let g = self.k_groups();
        dequantize_q8a32(
            &self.k_data[slot * half..(slot + 1) * half],
            &self.k_scales[slot * g..(slot + 1) * g],
        )
    }

    /// Dequantized V of committed slot `slot`.
    ///
    /// # Panics
    /// Panics if `slot >= kv_len` (caller contract, like slice indexing).
    #[must_use]
    pub fn v_dequant(&self, slot: usize) -> Vec<f32> {
        let half = self.kv_half();
        let g = self.k_groups();
        dequantize_q8a32(
            &self.v_data[slot * half..(slot + 1) * half],
            &self.v_scales[slot * g..(slot + 1) * g],
        )
    }
}

#[derive(Debug)]
struct Page {
    /// Quantized K+V bytes: `tokens` × `qsa_layers` × `kv_elems`.
    data: Vec<i8>,
    /// Per-group scales parallel to `data` groups of 32.
    scales: Vec<f32>,
    /// Physical tokens written into this page (max over sharers).
    filled: usize,
    refcount: u32,
}

/// Paged KV store. Sessions own block tables (`Vec<u32>` physical page
/// ids + token length) referencing pages here.
#[derive(Debug)]
pub struct PagedKv {
    n_qsa: usize,
    kv_heads: usize,
    head_dim: usize,
    page_tokens: usize,
    pages: Vec<Page>,
    free: Vec<u32>,
}

impl PagedKv {
    /// Store sized from a [`ModelConfig`].
    #[must_use]
    pub fn from_config(c: &ModelConfig) -> Self {
        Self::with_dims(
            c.n_qsa_layers,
            c.qsa_kv_heads,
            c.qsa_head_dim,
            c.page_tokens,
        )
    }

    /// Store with explicit dimensions (tests).
    #[must_use]
    pub fn with_dims(n_qsa: usize, kv_heads: usize, head_dim: usize, page_tokens: usize) -> Self {
        Self {
            n_qsa,
            kv_heads,
            head_dim,
            page_tokens,
            pages: Vec::new(),
            free: Vec::new(),
        }
    }

    /// K+V elements per token per QSA layer.
    #[must_use]
    pub fn kv_elems(&self) -> usize {
        2 * self.kv_heads * self.head_dim
    }

    /// Physical pages currently allocated (including free-listed slots in `pages`).
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Refcount of a physical page (0 if free/unknown).
    #[must_use]
    pub fn page_refcount(&self, id: u32) -> u32 {
        self.pages.get(id as usize).map_or(0, |p| p.refcount)
    }

    /// K (or V) elements per token per layer.
    fn half(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn groups_per_block(&self) -> usize {
        self.half().div_ceil(32)
    }

    /// Scale range for one (slot, layer, half) block in a page.
    fn scale_range(&self, slot: usize, layer: usize, half: usize) -> std::ops::Range<usize> {
        let per_token = self.n_qsa * 2 * self.groups_per_block();
        let base = slot * per_token + (layer * 2 + half) * self.groups_per_block();
        base..base + self.groups_per_block()
    }

    fn alloc_page(&mut self) -> u32 {
        let elems = self.page_tokens * self.n_qsa * self.kv_elems();
        let layout_scales = self.page_tokens * self.n_qsa * 2 * self.groups_per_block();
        if let Some(id) = self.free.pop() {
            let page = &mut self.pages[id as usize];
            page.data.iter_mut().for_each(|b| *b = 0);
            page.scales.iter_mut().for_each(|s| *s = 0.0);
            page.filled = 0;
            page.refcount = 1;
            id
        } else {
            self.pages.push(Page {
                data: vec![0; elems],
                scales: vec![0.0; layout_scales],
                filled: 0,
                refcount: 1,
            });
            u32::try_from(self.pages.len() - 1).unwrap_or(u32::MAX)
        }
    }

    fn release_page(&mut self, id: u32) {
        let page = &mut self.pages[id as usize];
        page.refcount = page.refcount.saturating_sub(1);
        if page.refcount == 0 {
            page.filled = 0;
            self.free.push(id);
        }
    }

    /// Fork a block table: shared pages gain a reference (`CoW` on `write`).
    pub fn fork_table(&mut self, table: &[u32]) -> Vec<u32> {
        for &id in table {
            self.pages[id as usize].refcount += 1;
        }
        table.to_vec()
    }

    fn token_offset(&self, slot: usize, layer: usize) -> usize {
        slot * self.n_qsa * self.kv_elems() + layer * self.kv_elems()
    }

    /// Append one token's K/V (per QSA layer, `n_qsa × kv_heads × head_dim`
    /// each) to a session. Allocates a page at boundaries; copies on write
    /// if the last page is shared (fork).
    ///
    /// # Panics
    /// Panics if `k`/`v` lengths do not match the store geometry.
    pub fn append_token(&mut self, table: &mut Vec<u32>, len: &mut u32, k: &[f32], v: &[f32]) {
        let half = self.half();
        assert_eq!(k.len(), self.n_qsa * half);
        assert_eq!(v.len(), self.n_qsa * half);
        let slot = (*len as usize) % self.page_tokens;
        if slot == 0 || table.is_empty() {
            let id = self.alloc_page();
            table.push(id);
        } else if self.pages[*table.last().unwrap() as usize].refcount > 1 {
            // CoW: shared last page gets a private copy before writing.
            let old_id = *table.last().unwrap();
            let new_id = self.alloc_page();
            let (old_data, old_scales, old_filled) = {
                let old = &self.pages[old_id as usize];
                (old.data.clone(), old.scales.clone(), old.filled)
            };
            self.pages[new_id as usize].data.clone_from(&old_data);
            self.pages[new_id as usize].scales.clone_from(&old_scales);
            self.pages[new_id as usize].filled = old_filled;
            self.release_page(old_id);
            *table.last_mut().unwrap() = new_id;
        }
        let page_id = *table.last().unwrap();
        for layer in 0..self.n_qsa {
            let off = self.token_offset(slot, layer);
            let src_k = &k[layer * half..(layer + 1) * half];
            let src_v = &v[layer * half..(layer + 1) * half];
            // K block then V block, each Q8A32-quantized in place.
            let range_k = self.scale_range(slot, layer, 0);
            let range_v = self.scale_range(slot, layer, 1);
            let page = &mut self.pages[page_id as usize];
            quantize_q8a32(
                src_k,
                &mut page.data[off..off + half],
                &mut page.scales[range_k],
            );
            quantize_q8a32(
                src_v,
                &mut page.data[off + half..off + 2 * half],
                &mut page.scales[range_v],
            );
        }
        let page = &mut self.pages[page_id as usize];
        page.filled = page.filled.max(slot + 1);
        *len += 1;
    }

    /// Truncate a session to `to` tokens, releasing pages past the cut
    /// (refcount-aware: shared pages survive for other sessions).
    ///
    /// # Panics
    /// Panics if a page id in `table` is out of range for this pool.
    pub fn truncate(&mut self, table: &mut Vec<u32>, len: &mut u32, to: u32) {
        let pt = u32::try_from(self.page_tokens).unwrap_or(u32::MAX);
        let keep = usize::try_from(to.div_ceil(pt)).unwrap_or(usize::MAX);
        while table.len() > keep {
            let id = table.pop().unwrap();
            self.release_page(id);
        }
        *len = to;
    }

    /// Read back token `pos` dequantized `(k, v)`, each
    /// `n_qsa × kv_heads × head_dim`.
    #[must_use]
    pub fn read_token(&self, table: &[u32], pos: u32) -> (Vec<f32>, Vec<f32>) {
        let slot = (pos as usize) % self.page_tokens;
        let page = &self.pages[table[pos as usize / self.page_tokens] as usize];
        let half = self.half();
        let mut k = Vec::with_capacity(self.n_qsa * half);
        let mut v = Vec::with_capacity(self.n_qsa * half);
        for layer in 0..self.n_qsa {
            let off = self.token_offset(slot, layer);
            k.extend(dequantize_q8a32(
                &page.data[off..off + half],
                &page.scales[self.scale_range(slot, layer, 0)],
            ));
            v.extend(dequantize_q8a32(
                &page.data[off + half..off + 2 * half],
                &page.scales[self.scale_range(slot, layer, 1)],
            ));
        }
        (k, v)
    }

    /// Export one physical page's raw contents (bytes, scales, fill
    /// level) for a snapshot capture; `None` if `id` is unknown.
    #[must_use]
    pub fn export_page(&self, id: u32) -> Option<KvPageBytes> {
        self.pages.get(id as usize).map(|p| KvPageBytes {
            data: p.data.clone(),
            scales: p.scales.clone(),
            filled: p.filled,
        })
    }

    /// Fallible check that a foreign page's byte counts match this
    /// store's geometry — the guard a snapshot-restore path runs before
    /// [`PagedKv::import_page`] (whose geometry asserts must never
    /// fire on corrupt or third-party `.kpfx` files).
    ///
    /// # Errors
    /// `Err((expected, actual))` of the first mismatching length.
    pub fn validate_page_bytes(&self, page: &KvPageBytes) -> Result<(), (usize, usize)> {
        let elems = self.page_tokens * self.n_qsa * self.kv_elems();
        let layout_scales = self.page_tokens * self.n_qsa * 2 * self.groups_per_block();
        if page.data.len() != elems {
            return Err((elems, page.data.len()));
        }
        if page.scales.len() != layout_scales {
            return Err((layout_scales, page.scales.len()));
        }
        Ok(())
    }

    /// Import exported page bytes as a fresh physical page (refcount 1)
    /// and return its new id. The source store is untouched, so import
    /// builds an independent copy (host-side snapshot resume; the plan's
    /// `CoW` page sharing is a GPU-memory optimization, §8.4).
    ///
    /// # Panics
    /// Panics if `page.data`/`page.scales` lengths disagree with this
    /// store's geometry (capture came from a different config). Validate
    /// foreign pages with [`PagedKv::validate_page_bytes`] first.
    pub fn import_page(&mut self, page: KvPageBytes) -> u32 {
        let elems = self.page_tokens * self.n_qsa * self.kv_elems();
        let layout_scales = self.page_tokens * self.n_qsa * 2 * self.groups_per_block();
        assert_eq!(
            page.data.len(),
            elems,
            "page data len {} != store geometry {elems}",
            page.data.len()
        );
        assert_eq!(
            page.scales.len(),
            layout_scales,
            "page scales len {} != store geometry {layout_scales}",
            page.scales.len()
        );
        self.pages.push(Page {
            data: page.data,
            scales: page.scales,
            filled: page.filled,
            refcount: 1,
        });
        u32::try_from(self.pages.len() - 1).unwrap_or(u32::MAX)
    }

    /// Export one QSA layer's committed KV in the compact per-slot
    /// [`QsaLayerKv`] layout (§5.5 decode-graph staging): the raw Q8
    /// bytes and scales of slots `0..len`, plus each committed page's
    /// running K sum (slot-ascending accumulation — the same order the
    /// forward's page cache builds, so the values are bitwise identical)
    /// and committed counts. This is the exact view the daemon stages
    /// into the GPU KV buffers and the decode-stack CPU oracle reads.
    #[must_use]
    pub fn export_layer_kv(&self, table: &[u32], len: u32, qsa_layer: usize) -> QsaLayerKv {
        let half = self.half();
        let groups = self.groups_per_block();
        let pt = self.page_tokens;
        let kv_len = len as usize;
        let mut k_data = vec![0i8; kv_len * half];
        let mut k_scales = vec![0.0f32; kv_len * groups];
        let mut v_data = vec![0i8; kv_len * half];
        let mut v_scales = vec![0.0f32; kv_len * groups];
        for pos in 0..kv_len {
            let slot = pos % pt;
            let page = &self.pages[table[pos / pt] as usize];
            let off = self.token_offset(slot, qsa_layer);
            k_data[pos * half..(pos + 1) * half].copy_from_slice(&page.data[off..off + half]);
            k_scales[pos * groups..(pos + 1) * groups]
                .copy_from_slice(&page.scales[self.scale_range(slot, qsa_layer, 0)]);
            v_data[pos * half..(pos + 1) * half]
                .copy_from_slice(&page.data[off + half..off + 2 * half]);
            v_scales[pos * groups..(pos + 1) * groups]
                .copy_from_slice(&page.scales[self.scale_range(slot, qsa_layer, 1)]);
        }
        let mut page_k_sum = vec![0.0f32; table.len() * half];
        let mut page_counts = vec![0u32; table.len()];
        for (p, &id) in table.iter().enumerate() {
            let start = p * pt;
            let count = kv_len.saturating_sub(start).min(pt);
            page_counts[p] = u32::try_from(count).unwrap_or(u32::MAX);
            let page = &self.pages[id as usize];
            let sum = &mut page_k_sum[p * half..(p + 1) * half];
            for slot in 0..count {
                let off = self.token_offset(slot, qsa_layer);
                let deq = dequantize_q8a32(
                    &page.data[off..off + half],
                    &page.scales[self.scale_range(slot, qsa_layer, 0)],
                );
                for (s, x) in sum.iter_mut().zip(&deq) {
                    *s += *x;
                }
            }
        }
        QsaLayerKv {
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            page_tokens: pt,
            k_data,
            k_scales,
            v_data,
            v_scales,
            page_k_sum,
            page_counts,
            kv_len: len,
        }
    }

    /// Mean-pooled K for one logical page of one QSA layer over the
    /// tokens present in this session (`kv_heads × head_dim`).
    #[must_use]
    pub fn page_mean_k(
        &self,
        table: &[u32],
        len: u32,
        logical_page: usize,
        qsa_layer: usize,
    ) -> Vec<f32> {
        let half = self.kv_heads * self.head_dim;
        let mut mean = vec![0.0f32; half];
        let start = logical_page * self.page_tokens;
        let count = (len as usize).saturating_sub(start).min(self.page_tokens);
        if count == 0 {
            return mean;
        }
        let page = &self.pages[table[logical_page] as usize];
        for slot in 0..count {
            let off = self.token_offset(slot, qsa_layer);
            let deq = dequantize_q8a32(
                &page.data[off..off + half],
                &page.scales[self.scale_range(slot, qsa_layer, 0)],
            );
            for (m, x) in mean.iter_mut().zip(&deq) {
                *m += x;
            }
        }
        let count_f = count as f32;
        for m in &mut mean {
            *m /= count_f;
        }
        mean
    }

    /// Sparse selection (§5.5): score each page by `q · meanK` for one
    /// QSA layer and return up to `top` logical page indices, best first.
    #[must_use]
    pub fn select_pages(
        &self,
        table: &[u32],
        len: u32,
        qsa_layer: usize,
        q: &[f32],
        top: usize,
    ) -> Vec<u32> {
        let mut scored: Vec<(usize, f32)> = (0..table.len())
            .map(|lp| {
                let mean = self.page_mean_k(table, len, lp, qsa_layer);
                let score: f32 = mean.iter().zip(q).map(|(m, x)| m * x).sum();
                (lp, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        scored.truncate(top);
        scored
            .iter()
            .map(|&(lp, _)| u32::try_from(lp).unwrap_or(u32::MAX))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> PagedKv {
        PagedKv::with_dims(1, 1, 4, 4)
    }

    #[test]
    fn quantize_round_trip_bounded() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 7.0).collect();
        let mut q = vec![0i8; 64];
        let mut s = vec![0.0f32; 2];
        quantize_q8a32(&src, &mut q, &mut s);
        let back = dequantize_q8a32(&q, &s);
        for (a, b) in src.iter().zip(&back) {
            assert!((a - b).abs() <= s[0].max(s[1]) * 0.51 + 1e-6);
        }
    }

    #[test]
    fn append_allocates_pages_and_reads_back() {
        let mut kv = store();
        let (mut table, mut len) = (Vec::new(), 0u32);
        for t in 0..10u32 {
            let k = vec![t as f32; 4];
            let v = vec![(t * 2) as f32; 4];
            kv.append_token(&mut table, &mut len, &k, &v);
        }
        assert_eq!(len, 10);
        assert_eq!(table.len(), 3); // ceil(10/4)
        let (k, v) = kv.read_token(&table, 9);
        assert!((k[0] - 9.0).abs() < 0.2);
        assert!((v[0] - 18.0).abs() < 0.4);
    }

    #[test]
    fn fork_shares_then_cow_on_write() {
        let mut kv = store();
        let (mut table, mut len) = (Vec::new(), 0u32);
        for t in 0..6u32 {
            kv.append_token(&mut table, &mut len, &[t as f32; 4], &[0.0; 4]);
        }
        let mut fork = kv.fork_table(&table);
        let mut fork_len = len;
        let shared = fork[1];
        assert_eq!(kv.page_refcount(shared), 2);
        // Writing into the fork's last (shared, partially filled) page copies it.
        kv.append_token(&mut fork, &mut fork_len, &[99.0; 4], &[0.0; 4]);
        assert_ne!(fork[1], shared);
        assert_eq!(kv.page_refcount(shared), 1);
        let (k, _) = kv.read_token(&fork, 6);
        assert!((k[0] - 99.0).abs() < 0.5);
    }

    #[test]
    fn truncate_releases_pages() {
        let mut kv = store();
        let (mut table, mut len) = (Vec::new(), 0u32);
        for _ in 0..12u32 {
            kv.append_token(&mut table, &mut len, &[1.0; 4], &[1.0; 4]);
        }
        assert_eq!(table.len(), 3);
        kv.truncate(&mut table, &mut len, 5);
        assert_eq!((table.len(), len), (2, 5));
        kv.truncate(&mut table, &mut len, 0);
        assert_eq!(table.len(), 0);
        assert_eq!(kv.page_refcount(0), 0);
    }

    #[test]
    fn sparse_select_picks_matching_page() {
        let mut kv = store();
        let (mut table, mut len) = (Vec::new(), 0u32);
        // Page 0: K near +x; page 1: K near -x.
        for _ in 0..4 {
            kv.append_token(&mut table, &mut len, &[10.0, 0.0, 0.0, 0.0], &[0.0; 4]);
        }
        for _ in 0..4 {
            kv.append_token(&mut table, &mut len, &[-10.0, 0.0, 0.0, 0.0], &[0.0; 4]);
        }
        let best = kv.select_pages(&table, len, 0, &[1.0, 0.0, 0.0, 0.0], 1);
        assert_eq!(best, vec![0]);
    }

    #[test]
    fn export_import_preserves_page_bytes() {
        let mut src = store();
        let (mut table, mut len) = (Vec::new(), 0u32);
        for t in 0..6u32 {
            kv_append(&mut src, &mut table, &mut len, t);
        }
        // Move every page into an independent store; contents identical.
        let mut dst = store();
        let mut moved = Vec::new();
        for (i, &id) in table.iter().enumerate() {
            let bytes = src.export_page(id).expect("page exists");
            assert_eq!(
                bytes.filled,
                if i == 0 { 4 } else { 2 },
                "fill level preserved"
            );
            moved.push(dst.import_page(bytes));
        }
        // Physical ids are store-local (fresh store also allocates 0..n);
        // the byte read-back below proves the independent copy.
        for pos in 0..6u32 {
            let (k_src, v_src) = src.read_token(&table, pos);
            let (k_dst, v_dst) = dst.read_token(&moved, pos);
            assert_eq!(k_src, k_dst);
            assert_eq!(v_src, v_dst);
        }
        // Import continues appending correctly (next token lands on the
        // fresh page and CoW does not touch the source store).
        kv_append(&mut dst, &mut moved, &mut len, 99);
        assert_eq!(len, 7);
        let (k, _) = dst.read_token(&moved, 6);
        assert_eq!(k[0], 99.0);
    }

    fn kv_append(kv: &mut PagedKv, table: &mut Vec<u32>, len: &mut u32, t: u32) {
        kv.append_token(table, len, &[t as f32; 4], &[t as f32 * 2.0; 4]);
    }

    #[test]
    fn import_rejects_foreign_geometry() {
        let mut kv = PagedKv::with_dims(1, 1, 4, 4);
        let foreign = KvPageBytes {
            data: vec![0; 8],
            scales: vec![0.0; 2],
            filled: 0,
        };
        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kv.import_page(foreign)));
        assert!(err.is_err(), "mismatched page geometry must panic");
    }
}
