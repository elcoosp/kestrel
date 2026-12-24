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

use sha2::{Digest, Sha256};

use crate::{ConversionError, Dtype, LoadedTensor, Q4M4_MAGIC, TensorKind, parse_q4m4};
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
    use crate::{Q4m4Tensor, quantize_matrix, write_q4m4_bytes};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("kestrel-loader-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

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
}
