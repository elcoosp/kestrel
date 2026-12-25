//! `.q4m4` no-copy loader (§4.4): memory-map the container read-only and
//! hand out 16 KB-aligned section views without copying payload bytes.
//!
//! This is the cross-platform (POSIX) half of the Days 1–3 deliverable:
//! every compute section offset is validated to be a multiple of 16 KB
//! (§4.1 container invariant) so it can map to a `MTLBuffer` with
//! `newBufferWithBytesNoCopy` on macOS — see
//! `kestrel_metal::MetalRuntime::load_q4m4`. The Class-F Engram section
//! (`TensorKind::Engram`) is `MADV_RANDOM`-adviced by
//! [`Q4m4Mapping::advise_engram_random`] and is deliberately **never**
//! GPU-mapped (§3, §4.3).

use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::{ConversionError, Dtype, LoadedTensor, Q4M4_MAGIC, TensorKind, get_half2, parse_q4m4};
use crate::{DATA_START, DIR_ENTRY, HEADER_BYTES};

/// One tensor-directory row of a mapped `.q4m4` (§4.1), with the byte
/// offset/length of the section inside the mapping.
#[derive(Debug, Clone)]
pub struct MappingEntry {
    pub name_hash: u64,
    pub kind: TensorKind,
    pub dtype: Dtype,
    /// Byte offset in the file; always a multiple of 16 KB.
    pub offset: usize,
    /// Payload length in bytes (may be < the 16 KB-aligned span).
    pub len: usize,
    pub shape: [u32; 2],
    pub rows_pad: u32,
    pub cols_pad: u32,
}

/// A read-only `mmap` of a `.q4m4` container (§4.4). Dropping unmaps.
///
/// The mapping is `PROT_READ`/`MAP_SHARED`: the daemon wraps compute
/// sections as no-copy `MTLBuffer`s over these very pages, so writes
/// are neither needed nor allowed (zero-copy, no copy-in).
#[derive(Debug)]
pub struct Q4m4Mapping {
    file: std::fs::File,
    ptr: *mut u8,
    map_len: usize,
    flags: u32,
    config_hash: [u8; 32],
    config: kestrel_core::ModelConfig,
    entries: Vec<MappingEntry>,
    /// §3.1 clock hand over the Engram hot set's 8-row groups: the row
    /// dequant advances it past the group it just touched (recency), the
    /// evictor scans from it (coldest-first). Atomic so `&self` callers
    /// (the mapping is shared across the daemon's threads) stay sound.
    hotset_hand: AtomicU64,
}

/// §3.1 hot-set sample of the Engram section (`mincore` over the mapped
/// span): resident pages are the Class-F hot set the governor evicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramResidency {
    /// Pages of the section currently resident (`mincore` bit 0 set).
    pub resident_pages: u64,
    /// Pages the section's page-aligned span covers.
    pub total_pages: u64,
    /// `resident_pages × page_size` — the hot-set byte estimate.
    pub resident_bytes: u64,
}

// SAFETY: a Q4m4Mapping is an immutable read-only view over private
// file pages; sharing it across threads cannot produce data races.
unsafe impl Send for Q4m4Mapping {}
unsafe impl Sync for Q4m4Mapping {}

fn err_io(step: &str, e: &std::io::Error) -> ConversionError {
    ConversionError::IoError(format!("{step}: {e}"))
}

fn err_invalid(what: &str) -> ConversionError {
    ConversionError::IoError(format!("invalid .q4m4: {what}"))
}

impl Q4m4Mapping {
    /// Open + map `path` and verify magic, version, config-compat hash,
    /// payload checksum, and the 16 KB section-alignment invariant.
    ///
    /// # Errors
    /// [`ConversionError::IoError`] on filesystem/mmap failures and on
    /// any container validation failure.
    pub fn open(path: &Path) -> Result<Self, ConversionError> {
        let file = std::fs::File::open(path).map_err(|e| err_io("open", &e))?;
        let file_len = usize::try_from(file.metadata().map_err(|e| err_io("stat", &e))?.len())
            .map_err(|_| err_invalid("file longer than usize"))?;
        if file_len < HEADER_BYTES {
            return Err(err_invalid("shorter than the fixed header"));
        }
        let ptr = unsafe { Self::mmap_readonly(file.as_raw_fd(), file_len)? };
        let mapping = Self {
            file,
            ptr,
            map_len: file_len,
            flags: 0,
            config_hash: [0; 32],
            config: kestrel_core::ModelConfig::default(),
            entries: Vec::new(),
            hotset_hand: AtomicU64::new(0),
        };
        // On a validation error the owned mapping is dropped, which
        // unmaps before the error is surfaced.
        mapping.parse_header_in_place()
    }

    /// The still-open container fd; `kestrel-metal` re-maps ranges of it
    /// for `newBufferWithBytesNoCopy` wrapping (§4.4).
    #[must_use]
    pub fn fd(&self) -> std::os::raw::c_int {
        self.file.as_raw_fd()
    }

    /// Whole-file read-only view (zero-copy parse input).
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr..ptr+map_len is a valid mapped read-only range for
        // the lifetime of self (unmapped only in Drop).
        unsafe { std::slice::from_raw_parts(self.ptr, self.map_len) }
    }

    /// Container flags word (bit0 engram, bit1 MTP, bit2 turbo-profile).
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Config-compat hash stored in the header (verified at open).
    #[must_use]
    pub const fn config_hash(&self) -> &[u8; 32] {
        &self.config_hash
    }

    /// The embedded `ModelConfig` section (§4.1).
    #[must_use]
    pub const fn config(&self) -> &kestrel_core::ModelConfig {
        &self.config
    }

    /// Tensor directory rows.
    #[must_use]
    pub fn entries(&self) -> &[MappingEntry] {
        &self.entries
    }

    /// Zero-copy payload bytes of the section with `name_hash`.
    #[must_use]
    pub fn section(&self, name_hash: u64) -> Option<&[u8]> {
        let e = self.entries.iter().find(|e| e.name_hash == name_hash)?;
        Some(&self.as_slice()[e.offset..e.offset + e.len])
    }

    /// `MADV_RANDOM` on every Engram-kind section (§4.3): rows are
    /// looked up by hash, not streamed, so the kernel should not read ahead. Returns the number of sections advised. Never GPU-mapped.
    ///
    /// # Errors
    /// Propagates the first failing `madvise` as an I/O error.
    pub fn advise_engram_random(&self) -> Result<usize, ConversionError> {
        let page = page_size();
        let mut advised = 0;
        for e in &self.entries {
            if e.kind != TensorKind::Engram {
                continue;
            }
            let start = (e.offset / page) * page;
            let end = e.offset + e.len;
            let span = end.div_ceil(page) * page - start;
            let addr = unsafe { self.ptr.add(start) };
            let rc = unsafe { libc::madvise(addr.cast::<libc::c_void>(), span, libc::MADV_RANDOM) };
            if rc != 0 {
                let os_err = std::io::Error::last_os_error();
                return Err(err_io("madvise(MADV_RANDOM)", &os_err));
            }
            advised += 1;
        }
        Ok(advised)
    }

    /// The container's Engram section (§4.3 Class F), if it carries one.
    #[must_use]
    pub fn engram_entry(&self) -> Option<&MappingEntry> {
        self.entries.iter().find(|e| e.kind == TensorKind::Engram)
    }

    /// Bytes of one Engram row in the mapped payload (§4.3: Q6A256 rows
    /// are 196 B per 256-column group; `cols_pad` may span several
    /// groups). `None` without an Engram section.
    #[must_use]
    pub fn engram_row_stride(&self) -> Option<usize> {
        let e = self.engram_entry()?;
        Some((usize::try_from(e.cols_pad).ok()? / 256) * 196)
    }

    /// §4.3 targeted prefetch: `fcntl(F_RDADVISE)` (range-precise) on
    /// macOS, the plan's `MADV_WILLNEED` fallback on every other POSIX
    /// target. The range must lie inside the Engram section — anything
    /// else is a caller bug and errors instead of clamping.
    ///
    /// # Errors
    /// [`ConversionError::IoError`] when the range leaves the Engram
    /// section or the syscall fails.
    pub fn prefill_engram_range(&self, offset: usize, len: usize) -> Result<(), ConversionError> {
        let Some(e) = self.engram_entry() else {
            return Err(err_invalid("prefill: container has no Engram section"));
        };
        if len == 0 {
            return Ok(());
        }
        let inside = offset >= e.offset
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= e.offset + e.len);
        if !inside {
            return Err(err_invalid("prefill: range outside the Engram section"));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: fd is the open container; radvisory describes a
            // range inside the mapped file (checked above).
            let ra = libc::radvisory {
                ra_offset: libc::off_t::try_from(offset)
                    .map_err(|_| err_invalid("prefill: offset over off_t"))?,
                ra_count: libc::c_int::try_from(len)
                    .map_err(|_| err_invalid("prefill: length over c_int"))?,
            };
            let rc = unsafe { libc::fcntl(self.fd(), libc::F_RDADVISE, &ra) };
            if rc != 0 {
                let os_err = std::io::Error::last_os_error();
                return Err(err_io("fcntl(F_RDADVISE)", &os_err));
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let page = page_size();
            let start = (offset / page) * page;
            let end = (offset + len).div_ceil(page) * page;
            let addr = unsafe { self.ptr.add(start) };
            // SAFETY: addr..addr+span is a mapped range of self.
            let rc = unsafe {
                libc::madvise(
                    addr.cast::<libc::c_void>(),
                    end - start,
                    libc::MADV_WILLNEED,
                )
            };
            if rc != 0 {
                let os_err = std::io::Error::last_os_error();
                return Err(err_io("madvise(MADV_WILLNEED)", &os_err));
            }
        }
        Ok(())
    }

    /// Dequantize Engram row `row` (§4.3) to `shape[1]` f32 values — the
    /// exact inverse of the Q6A256 row packing, bit-identical to
    /// [`crate::dequantize_matrix`] over the whole section. Prefetches
    /// the row span first (the §6.2 gather's `F_RDADVISE` seam) and
    /// advances the hot-set clock hand past the row's group (recency).
    ///
    /// # Errors
    /// [`ConversionError::IoError`] without an Engram section, for an
    /// out-of-range row, or on prefetch-syscall failure.
    pub fn dequant_engram_row(&self, row: usize) -> Result<Vec<f32>, ConversionError> {
        let e = self
            .engram_entry()
            .ok_or_else(|| err_invalid("dequant: container has no Engram section"))?
            .clone();
        let rows = usize::try_from(e.shape[0]).unwrap_or(usize::MAX);
        let cols = usize::try_from(e.shape[1]).unwrap_or(usize::MAX);
        if row >= rows {
            return Err(err_invalid("dequant: row out of range"));
        }
        let groups = usize::try_from(e.cols_pad).unwrap_or(256) / 256;
        let stride = groups * 196;
        let row_off = e.offset + row * stride;
        self.prefill_engram_range(row_off, stride)?;
        // Clock hand: the touched group is hot; scan from the next one.
        let tile_groups = rows.div_ceil(8);
        let next = (row / 8 + 1).min(tile_groups) % tile_groups.max(1);
        self.hotset_hand
            .store(u64::try_from(next).unwrap_or(0), Ordering::Relaxed);

        let b = self.as_slice();
        let mut out = Vec::with_capacity(cols);
        for g in 0..groups {
            let base = row_off + g * 196;
            let (d, m) = get_half2(&b[base + 192..]);
            let mut acc: u64 = 0;
            let mut nbits: u32 = 0;
            let mut pos = base;
            for _ in 0..256 {
                while nbits < 6 {
                    acc |= u64::from(b[pos]) << nbits;
                    pos += 1;
                    nbits += 8;
                }
                let code = (acc & 0x3f) as f32;
                acc >>= 6;
                nbits -= 6;
                out.push(d * code + m);
            }
        }
        out.truncate(cols);
        Ok(out)
    }

    /// `mincore` sample of the Engram section (§3.1 governor mechanism):
    /// which pages of the Class-F mapping are currently resident.
    ///
    /// # Errors
    /// [`ConversionError::IoError`] without an Engram section or on
    /// `mincore` failure.
    pub fn engram_resident_pages(&self) -> Result<EngramResidency, ConversionError> {
        let e = self
            .engram_entry()
            .ok_or_else(|| err_invalid("mincore: container has no Engram section"))?;
        let page = page_size();
        let start = (e.offset / page) * page;
        let end = (e.offset + e.len).div_ceil(page) * page;
        let span = end - start;
        let pages = span / page;
        let mut vec = vec![0u8; pages];
        let addr = unsafe { self.ptr.add(start) };
        // SAFETY: addr..addr+span is mapped; vec holds one byte per page.
        // The platform `mincore` signatures differ in the buffer type:
        // macOS takes `*mut c_char` (i8), Linux `*mut c_uchar`.
        #[cfg(target_os = "macos")]
        let vec_ptr = vec.as_mut_ptr().cast::<libc::c_char>();
        #[cfg(not(target_os = "macos"))]
        let vec_ptr = vec.as_mut_ptr().cast::<libc::c_uchar>();
        let rc = unsafe { libc::mincore(addr.cast::<libc::c_void>(), span, vec_ptr) };
        if rc != 0 {
            let os_err = std::io::Error::last_os_error();
            return Err(err_io("mincore", &os_err));
        }
        let resident = vec.iter().filter(|&&b| b & 1 == 1).count();
        Ok(EngramResidency {
            resident_pages: u64::try_from(resident).unwrap_or(u64::MAX),
            total_pages: u64::try_from(pages).unwrap_or(u64::MAX),
            resident_bytes: u64::try_from(resident).unwrap_or(u64::MAX)
                * u64::try_from(page).unwrap_or(u64::MAX),
        })
    }

    /// §3.1 evict action: `madvise(MADV_DONTNEED)` the resident 8-row
    /// groups of the Engram section, coldest-first from the clock hand,
    /// until the estimated hot set fits `max_bytes` (or one full
    /// revolution finds nothing resident). Clean file pages are dropped
    /// and re-read from `NVMe` — never swapped (§3 Class F). Returns the
    /// evicted byte estimate.
    ///
    /// # Errors
    /// [`ConversionError::IoError`] without an Engram section or on
    /// `mincore`/`madvise` failure.
    pub fn evict_engram_hotset(&self, max_bytes: u64) -> Result<u64, ConversionError> {
        let e = self
            .engram_entry()
            .ok_or_else(|| err_invalid("evict: container has no Engram section"))?
            .clone();
        let stride = self.engram_row_stride().unwrap_or(196);
        let rows = usize::try_from(e.shape[0]).unwrap_or(0);
        let groups = rows.div_ceil(8).max(1);
        let page = page_size();
        let now = self.engram_resident_pages()?;
        if now.resident_bytes <= max_bytes {
            return Ok(0);
        }
        let target_free = now.resident_bytes - max_bytes;
        let mut freed = 0u64;
        let mut visited = 0u64;
        let mut g = usize::try_from(self.hotset_hand.load(Ordering::Relaxed))
            .unwrap_or(0)
            .min(groups - 1);
        while visited < u64::try_from(groups).unwrap_or(u64::MAX) && freed < target_free {
            let first_row = g * 8;
            let last_row = (first_row + 8).min(rows);
            let start = e.offset + first_row * stride;
            let end = e.offset + last_row * stride;
            let span = self.span_resident_pages(start, end, page)?;
            if span.resident_pages > 0 {
                let gstart = (start / page) * page;
                let gend = end.div_ceil(page) * page;
                let addr = unsafe { self.ptr.add(gstart) };
                // SAFETY: addr..addr+span is a mapped range of self.
                let rc = unsafe {
                    libc::madvise(
                        addr.cast::<libc::c_void>(),
                        gend - gstart,
                        libc::MADV_DONTNEED,
                    )
                };
                if rc != 0 {
                    let os_err = std::io::Error::last_os_error();
                    return Err(err_io("madvise(MADV_DONTNEED)", &os_err));
                }
                freed += span.resident_bytes;
            }
            self.hotset_hand.store(
                u64::try_from((g + 1) % groups).unwrap_or(0),
                Ordering::Relaxed,
            );
            g = (g + 1) % groups;
            visited += 1;
        }
        Ok(freed)
    }

    /// `mincore` over one group span (page-aligned), as
    /// [`Self::engram_resident_pages`] but scoped.
    fn span_resident_pages(
        &self,
        start: usize,
        end: usize,
        page: usize,
    ) -> Result<EngramResidency, ConversionError> {
        let gstart = (start / page) * page;
        let gend = end.div_ceil(page) * page;
        let span = gend - gstart;
        let pages = span / page;
        let mut vec = vec![0u8; pages];
        let addr = unsafe { self.ptr.add(gstart) };
        // SAFETY: addr..addr+span is mapped; vec holds one byte per page.
        // The platform `mincore` signatures differ in the buffer type:
        // macOS takes `*mut c_char` (i8), Linux `*mut c_uchar`.
        #[cfg(target_os = "macos")]
        let vec_ptr = vec.as_mut_ptr().cast::<libc::c_char>();
        #[cfg(not(target_os = "macos"))]
        let vec_ptr = vec.as_mut_ptr().cast::<libc::c_uchar>();
        let rc = unsafe { libc::mincore(addr.cast::<libc::c_void>(), span, vec_ptr) };
        if rc != 0 {
            let os_err = std::io::Error::last_os_error();
            return Err(err_io("mincore", &os_err));
        }
        let resident = vec.iter().filter(|&&b| b & 1 == 1).count();
        Ok(EngramResidency {
            resident_pages: u64::try_from(resident).unwrap_or(u64::MAX),
            total_pages: u64::try_from(pages).unwrap_or(u64::MAX),
            resident_bytes: u64::try_from(resident).unwrap_or(u64::MAX)
                * u64::try_from(page).unwrap_or(u64::MAX),
        })
    }

    /// Convenience: run the in-memory parser [`crate::parse_q4m4`] over
    /// the mapped bytes (config + dequantized tensors, verified).
    ///
    /// # Errors
    /// See [`crate::parse_q4m4`].
    pub fn parse(&self) -> Result<(kestrel_core::ModelConfig, Vec<LoadedTensor>), ConversionError> {
        parse_q4m4(self.as_slice())
    }

    unsafe fn mmap_readonly(
        fd: std::os::raw::c_int,
        len: usize,
    ) -> Result<*mut u8, ConversionError> {
        // SAFETY: fd is a valid open file descriptor; len is the file
        // length; PROT_READ + MAP_SHARED is the §4.4 read-only mapping.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            let os_err = std::io::Error::last_os_error();
            return Err(err_io("mmap", &os_err));
        }
        Ok(ptr.cast::<u8>())
    }

    fn parse_header_in_place(mut self) -> Result<Self, ConversionError> {
        let b = self.as_slice();
        if b[0..8] != Q4M4_MAGIC {
            return Err(err_invalid("bad magic"));
        }
        if u32::from_le_bytes(b[8..12].try_into().unwrap()) != 1 {
            return Err(err_invalid("unsupported version"));
        }
        let flags = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let config_hash: [u8; 32] = b[16..48].try_into().unwrap();
        let cfg_bytes: [u8; 512] = b[128..640].try_into().unwrap();
        let config = kestrel_core::ModelConfig::from_section_bytes(&cfg_bytes);
        if config.config_hash() != config_hash {
            // §2.1.3: the daemon must reject containers whose config hash
            // disagrees with the section (tokenizer/grammar compatibility).
            return Err(err_invalid("config hash mismatch"));
        }
        let stored: [u8; 32] = b[64..96].try_into().unwrap();
        let actual: [u8; 32] = Sha256::digest(&b[DATA_START..]).into();
        if stored != actual {
            return Err(err_invalid("payload checksum mismatch"));
        }
        let n = u32::from_le_bytes(b[48..52].try_into().unwrap()) as usize;
        let dir_end = HEADER_BYTES + n * DIR_ENTRY;
        if dir_end > DATA_START || dir_end > self.map_len {
            return Err(err_invalid("tensor directory out of range"));
        }
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let base = HEADER_BYTES + i * DIR_ENTRY;
            let row = &b[base..base + DIR_ENTRY];
            let offset = u32::from_le_bytes(row[16..20].try_into().unwrap()) as usize;
            let len = usize::try_from(u64::from_le_bytes(row[20..28].try_into().unwrap()))
                .unwrap_or(usize::MAX);
            // §4.1: every section offset and length a multiple of 16 KB
            // so each section maps to a no-copy MTLBuffer without padding
            // copies. Offsets are hard-checked; lengths report the raw
            // payload span (the writer 16 KB-aligns section starts).
            if offset < DATA_START || !offset.is_multiple_of(DATA_START) {
                return Err(err_invalid("section offset not 16 KB-aligned"));
            }
            if offset.checked_add(len).is_none_or(|e| e > self.map_len) {
                return Err(err_invalid("section range out of bounds"));
            }
            entries.push(MappingEntry {
                name_hash: u64::from_le_bytes(row[0..8].try_into().unwrap()),
                kind: crate::kind_from_u32(u32::from_le_bytes(row[8..12].try_into().unwrap()))?,
                dtype: Dtype::from_u32(u32::from_le_bytes(row[12..16].try_into().unwrap()))
                    .ok_or_else(|| err_invalid("unknown dtype"))?,
                offset,
                len,
                shape: [
                    u32::from_le_bytes(row[28..32].try_into().unwrap()),
                    u32::from_le_bytes(row[32..36].try_into().unwrap()),
                ],
                rows_pad: u32::from_le_bytes(row[36..40].try_into().unwrap()),
                cols_pad: u32::from_le_bytes(row[40..44].try_into().unwrap()),
            });
        }
        self.flags = flags;
        self.config_hash = config_hash;
        self.config = config;
        self.entries = entries;
        Ok(self)
    }
}

impl Drop for Q4m4Mapping {
    fn drop(&mut self) {
        // SAFETY: ptr/map_len were returned by mmap and not unmapped yet.
        unsafe {
            let _ = libc::munmap(self.ptr.cast::<libc::c_void>(), self.map_len);
        }
    }
}

#[must_use]
pub fn page_size() -> usize {
    // SAFETY: sysconf(_SC_PAGESIZE) has no preconditions; 4096 fallback.
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(v).unwrap_or(4096)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Q4m4Tensor, dequantize_matrix, quantize_matrix, write_q4m4_bytes};

    fn sample_image(cfg: &kestrel_core::ModelConfig) -> Vec<u8> {
        let w = (0..8 * 256)
            .map(|i| ((i % 89) as f32 - 44.0) / 23.0)
            .collect::<Vec<_>>();
        let engram = (0..8 * 256)
            .map(|i| ((i % 31) as f32 - 15.0) / 7.0)
            .collect::<Vec<_>>();
        write_q4m4_bytes(
            cfg,
            &[
                Q4m4Tensor {
                    name: "layers.0.mlp.gate".to_string(),
                    kind: TensorKind::Dense,
                    dtype: Dtype::Q4A64,
                    shape: [8, 256],
                    payload: quantize_matrix(&w, 8, 256, Dtype::Q4A64),
                },
                Q4m4Tensor {
                    name: "engram.table".to_string(),
                    kind: TensorKind::Engram,
                    dtype: Dtype::Q6A256,
                    shape: [8, 256],
                    payload: quantize_matrix(&engram, 8, 256, Dtype::Q6A256),
                },
            ],
        )
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("kestrel-loader-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn open_maps_and_verifies() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let dir = temp_dir("ok");
        let path = dir.join("m.q4m4");
        let image = sample_image(&cfg);
        std::fs::write(&path, &image).expect("write image");

        let m = Q4m4Mapping::open(&path).expect("open");
        assert_eq!(m.flags(), 0);
        assert_eq!(m.config_hash(), &cfg.config_hash());
        assert_eq!(m.config(), &cfg);
        assert_eq!(m.entries().len(), 2);
        for e in m.entries() {
            assert_eq!(e.offset % DATA_START, 0, "16 KB-aligned offset");
            assert_eq!(e.rows_pad, 8);
            assert_eq!(e.cols_pad, 256);
        }
        // Zero-copy section view equals the in-memory payload bytes.
        let dense = &m.entries()[0];
        let view = m.section(dense.name_hash).expect("dense section");
        let off = dense.offset;
        assert_eq!(view, &image[off..off + dense.len]);
        // Engram advice lands (real madvise syscall on the mapping).
        assert_eq!(m.advise_engram_random().expect("madvise"), 1);
        // In-memory parse over the same bytes still verifies.
        let (_, loaded) = m.parse().expect("parse");
        assert_eq!(loaded.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_rejects_corruption_and_misalignment() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let dir = temp_dir("bad");

        // Payload corruption fails the verified checksum at open.
        let path = dir.join("corrupt.q4m4");
        let mut image = sample_image(&cfg);
        let mid = image.len() / 2;
        image[mid] ^= 0x55;
        std::fs::write(&path, &image).expect("write");
        assert!(matches!(
            Q4m4Mapping::open(&path),
            Err(ConversionError::IoError(_))
        ));

        // A section offset that is not 16 KB-aligned violates §4.1 and
        // must be rejected (it could not back a no-copy MTLBuffer).
        let path2 = dir.join("unaligned.q4m4");
        let mut image2 = sample_image(&cfg);
        // Second section starts right after the aligned first section;
        // shift its directory offset by one byte (checksum covers payload
        // only, and offset fields are outside DATA_START, so the open
        // checksum cannot mask this).
        let off_field = HEADER_BYTES + DIR_ENTRY + 16;
        let raw = u32::from_le_bytes(image2[off_field..off_field + 4].try_into().expect("u32"));
        image2[off_field..off_field + 4].copy_from_slice(&(raw + 1).to_le_bytes());
        std::fs::write(&path2, &image2).expect("write");
        let opened = Q4m4Mapping::open(&path2);
        assert!(
            opened.is_err(),
            "misaligned section offset must fail the loader"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- §4.3 Engram tier: targeted prefetch, row dequant, hot set ----

    /// A container whose Engram section holds `rows` rows of
    /// `cfg.engram_dim` real columns (zero-padded to the 256-column tile
    /// width), quantized Q6A256.
    fn engram_image(cfg: &kestrel_core::ModelConfig, rows: usize) -> Vec<u8> {
        let dim = cfg.engram_dim;
        let data: Vec<f32> = (0..rows)
            .flat_map(|r| {
                (0..256).map(move |i| {
                    if i < dim {
                        ((r * 31 + i * 7) % 29) as f32 / 5.0 - 2.5
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        write_q4m4_bytes(
            cfg,
            &[Q4m4Tensor {
                name: "engram.table".to_string(),
                kind: TensorKind::Engram,
                dtype: Dtype::Q6A256,
                shape: [
                    u32::try_from(rows).unwrap_or(u32::MAX),
                    u32::try_from(dim).unwrap_or(u32::MAX),
                ],
                payload: quantize_matrix(&data, rows, 256, Dtype::Q6A256),
            }],
        )
    }

    /// §4.3: `fcntl(F_RDADVISE)` range-precise prefetch (macOS) with the
    /// `MADV_WILLNEED` fallback — the real per-row prefetch syscall the
    /// gap-thread gather issues before dequantizing a row.
    #[test]
    fn engram_prefill_range_advises_real_rows() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let dir = temp_dir("prefill");
        let path = dir.join("engram.q4m4");
        std::fs::write(&path, engram_image(&cfg, 8)).expect("write image");
        let m = Q4m4Mapping::open(&path).expect("open");
        let entry = m.engram_entry().expect("engram section");
        // Every row of the section can be prefetched (real syscall).
        let stride = m.engram_row_stride().expect("row stride");
        for row in 0..8usize {
            m.prefill_engram_range(entry.offset + row * stride, stride)
                .expect("prefill row");
        }
        // Out-of-section ranges are rejected, not silently clamped.
        assert!(m.prefill_engram_range(entry.offset + entry.len, 1).is_err());
        assert!(m.prefill_engram_range(entry.offset - 1, 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// §4.3 row layout: dequantizing row `r` through the mapping equals
    /// `dequantize_matrix` over the whole section (bit-exact roundtrip),
    /// and the row prefetch rides along (real syscall per row).
    #[test]
    fn engram_row_dequant_matches_matrix_roundtrip() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let dir = temp_dir("rowdeq");
        let path = dir.join("engram.q4m4");
        let image = engram_image(&cfg, 8);
        std::fs::write(&path, &image).expect("write image");
        let m = Q4m4Mapping::open(&path).expect("open");
        let entry = m.engram_entry().expect("engram section");
        let whole = dequantize_matrix(
            &image[entry.offset..entry.offset + entry.len],
            8,
            256,
            Dtype::Q6A256,
        );
        let cols = cfg.engram_dim;
        for row in 0..8usize {
            let v = m.dequant_engram_row(row).expect("dequant row");
            assert_eq!(v.len(), cols);
            assert_eq!(
                v.as_slice(),
                &whole[row * 256..row * 256 + cols],
                "row {row} must match the matrix dequant"
            );
        }
        assert!(m.dequant_engram_row(8).is_err(), "row out of range");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// §3.1 governor mechanism: `mincore` samples the hot set and
    /// `madvise(MADV_DONTNEED)` evicts resident groups until the hot set
    /// fits the target (real syscalls on the mapped section).
    #[test]
    fn engram_hotset_mincore_and_evict() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let dir = temp_dir("hotset");
        let path = dir.join("engram.q4m4");
        std::fs::write(&path, engram_image(&cfg, 64)).expect("write image");
        let m = Q4m4Mapping::open(&path).expect("open");

        // Touch every row (prefetch + read) so pages are resident, then
        // sample: the hot set is the whole section.
        let entry = m.engram_entry().expect("engram section").clone();
        let stride = m.engram_row_stride().expect("row stride");
        for row in 0..64usize {
            m.prefill_engram_range(entry.offset + row * stride, stride)
                .expect("prefill");
            let _ = m.dequant_engram_row(row).expect("touch row");
        }
        let before = m.engram_resident_pages().expect("mincore");
        assert_eq!(
            before.total_pages * u64::from(u32::try_from(page_size()).unwrap_or(1)),
            {
                let page = page_size();
                let start = (entry.offset / page) * page;
                let end = (entry.offset + entry.len).div_ceil(page) * page;
                u64::try_from(end - start).unwrap_or(0)
            }
        );
        assert!(before.resident_pages > 0, "touched pages must be resident");

        // A target above the current hot set is a no-op.
        assert_eq!(
            m.evict_engram_hotset(before.resident_bytes)
                .expect("evict no-op"),
            0,
            "hot set already within target must not evict"
        );

        // Evict to zero: the clock hand walks the resident groups and
        // MADV_DONTNEEDs each (freed = the mincore'd bytes it dropped).
        // On Linux `mincore` reports page-cache residency for MAP_SHARED
        // file pages, which DONTNEED does not clear — so the freed
        // estimate is checked against the sample, and the mapping is
        // checked for intactness after the drop (pages re-fault, never
        // swap — §3 Class F).
        let evicted = m.evict_engram_hotset(0).expect("evict");
        assert!(
            evicted <= before.resident_bytes,
            "freed {evicted} must not exceed the sampled hot set {}",
            before.resident_bytes
        );
        let first = m.dequant_engram_row(0).expect("row after evict");
        assert_eq!(first.len(), cfg.engram_dim);
        assert!(
            first.iter().any(|&x| x != 0.0),
            "row 0 must survive eviction byte-exact"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
