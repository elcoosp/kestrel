//! kestrel-sdk: Rust + C ABI bindings.
//! # Purpose
//! Foreign function interface and ABI bindings between Rust and C for the kestrel runtime.
//!
//! # FFI Bindings
//!
//! Provides Foreign Function Interface and ABI bindings between Rust and C for the kestrel runtime.
//!
//! Ownership rules (violating them is UB):
//! - Strings from [`ffi::rust_to_c_string`] / [`ffi::try_rust_to_c_string`]
//!   own a leaked `CString` buffer; release with [`ffi::free_c_string`]
//!   exactly once. On interior-NUL input the plain constructor returns a
//!   null/empty string instead of panicking across the boundary.
//! - Error messages from [`ffi::from_rust_error`] / [`ffi::call_c_function`]
//!   are owned the same way; release with [`ffi::free_c_error`].
//! - Segments from [`shm::create_segment`] are freed when the refcount
//!   reaches zero via [`shm::dec_ref`]; never free `base_ptr` directly.

use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicPtr, Ordering};

/// Represents a C-compatible string type for FFI
#[repr(C)]
pub struct CString {
    pub data: *const c_char,
    pub length: usize,
}

/// Represents a C-compatible error type for FFI
#[derive(Debug)]
#[repr(C)]
pub struct CError {
    pub code: c_int,
    pub message: *const c_char,
}

/// Trait for objects that can be passed across the Rust/C FFI boundary
pub trait AsCRef {
    fn as_cref(&self) -> *const c_void;
    fn from_cref(ptr: *const c_void) -> Self;
}

pub mod ffi {
    use super::{CError, CString, c_int};
    use std::ffi::CString as StdCString;

    fn into_c_error(code: c_int, err: &str) -> CError {
        match StdCString::new(err) {
            Ok(c_str) => CError {
                code,
                message: c_str.into_raw(),
            },
            // Static fallback would need a leaked literal; null + code -2
            // signals "message unavailable (interior NUL)" without panicking.
            Err(_) => CError {
                code: -2,
                message: std::ptr::null(),
            },
        }
    }

    /// Run `func`, mapping its `Err(String)` into a heap [`CError`] message
    /// (owned; release with [`free_c_error`]). Interior NULs in the error
    /// text yield code `-2` with a null message instead of a panic.
    ///
    /// # Errors
    /// Returns the [`CError`] described above when `func` fails.
    pub fn call_c_function<R, F>(func: F) -> Result<R, CError>
    where
        F: FnOnce() -> Result<R, String>,
    {
        match func() {
            Ok(result) => Ok(result),
            Err(err) => Err(into_c_error(-1, &err)),
        }
    }

    /// Convert `s` to an owned C string (leaked buffer; see crate docs).
    /// Interior NUL yields a null/empty [`CString`] — never panics.
    /// Prefer [`try_rust_to_c_string`] where the caller can handle errors.
    #[must_use]
    pub fn rust_to_c_string(s: &str) -> CString {
        try_rust_to_c_string(s).unwrap_or(CString {
            data: std::ptr::null(),
            length: 0,
        })
    }

    /// Fallible version of [`rust_to_c_string`].
    ///
    /// # Errors
    /// Returns code `-2` (null message) if `s` contains an interior NUL.
    pub fn try_rust_to_c_string(s: &str) -> Result<CString, CError> {
        let c_str = StdCString::new(s).map_err(|_| CError {
            code: -2,
            message: std::ptr::null(),
        })?;
        let length = c_str.to_bytes().len();
        let data = c_str.into_raw();
        Ok(CString { data, length })
    }

    /// Release a string created by [`rust_to_c_string`] /
    /// [`try_rust_to_c_string`] and reset it to null/empty.
    /// Safe on a null/empty string; must not be called on foreign pointers.
    pub fn free_c_string(c: &mut CString) {
        if !c.data.is_null() {
            // SAFETY: pointer came from `StdCString::into_raw` above and is
            // freed exactly once here (data is reset immediately).
            let _ = unsafe { StdCString::from_raw(c.data.cast_mut()) };
            c.data = std::ptr::null();
            c.length = 0;
        }
    }

    /// Copy `c` into a Rust `String`, reading exactly `c.length` bytes
    /// (the previous version ignored `length` and scanned for a NUL,
    /// over-reading non-terminated buffers).
    ///
    /// # Errors
    /// Code `1` (null message) if `c.data` is null; code `2` if the bytes
    /// are not valid UTF-8.
    pub fn c_to_rust_string(c: &CString) -> Result<String, CError> {
        if c.data.is_null() {
            return Err(CError {
                code: 1,
                message: std::ptr::null(),
            });
        }
        // SAFETY: caller guarantees `length` readable bytes at `data`
        // (true for strings produced by `rust_to_c_string`).
        let bytes = unsafe { std::slice::from_raw_parts(c.data.cast::<u8>(), c.length) };
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| CError {
                code: 2,
                message: std::ptr::null(),
            })
    }

    /// Build an owned [`CError`] from a Rust message (release with
    /// [`free_c_error`]). Interior NUL yields code `-2`, null message.
    #[must_use]
    pub fn from_rust_error(msg: &str) -> CError {
        into_c_error(-1, msg)
    }

    /// Release a [`CError`] message created by [`from_rust_error`] /
    /// [`call_c_function`] and null it out. Safe on a null message.
    pub fn free_c_error(err: &mut CError) {
        if !err.message.is_null() {
            // SAFETY: message came from `StdCString::into_raw` and is freed
            // exactly once here (pointer reset immediately).
            let _ = unsafe { StdCString::from_raw(err.message.cast_mut()) };
            err.message = std::ptr::null();
        }
    }
}

pub mod shm {
    use super::{AtomicI32, AtomicPtr, CError, Ordering, c_int, c_void};

    /// Reference-counted heap segment.
    ///
    /// `base_ptr`/`ref_count` are atomic so `inc_ref`/`dec_ref` can take
    /// `&self` and be shared across threads (the previous plain `c_int`
    /// refcount raced, the allocation was 0 bytes regardless of `size`,
    /// and `dec_ref` reconstructed a `Box` from a `*mut c_void`, aborting).
    #[derive(Debug)]
    pub struct SHMSegment {
        pub base_ptr: AtomicPtr<c_void>,
        pub size: usize,
        pub ref_count: AtomicI32,
        pub is_mapped: c_int,
    }

    impl SHMSegment {
        /// Current base pointer (null after the segment is freed).
        #[must_use]
        pub fn base_ptr(&self) -> *const c_void {
            self.base_ptr.load(Ordering::SeqCst)
        }

        /// Current reference count.
        #[must_use]
        pub fn ref_count(&self) -> i32 {
            self.ref_count.load(Ordering::SeqCst)
        }
    }

    /// Allocate a zeroed segment of exactly `size` bytes, refcount 1.
    ///
    /// # Errors
    /// Code `-3` if `size` is 0; code `-4` if the allocation fails
    /// (checked reserve, never an unchecked overflow/abort).
    pub fn create_segment(size: usize) -> Result<SHMSegment, CError> {
        if size == 0 {
            return Err(CError {
                code: -3,
                message: std::ptr::null(),
            });
        }
        let mut buf: Vec<u8> = Vec::new();
        buf.try_reserve_exact(size).map_err(|_| CError {
            code: -4,
            message: std::ptr::null(),
        })?;
        buf.resize(size, 0);
        let raw = Box::into_raw(buf.into_boxed_slice());
        Ok(SHMSegment {
            base_ptr: AtomicPtr::new(raw.cast::<u8>().cast::<c_void>()),
            size,
            ref_count: AtomicI32::new(1),
            is_mapped: 1,
        })
    }

    /// Increment the reference count (no-op once freed).
    pub fn inc_ref(segment: &SHMSegment) {
        if !segment.base_ptr().is_null() {
            segment.ref_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Decrement the reference count; at zero the buffer is freed with the
    /// exact `Box<[u8]>` type/layout it was allocated with and the base
    /// pointer is nulled. Safe to call again afterwards (no double free).
    pub fn dec_ref(segment: &SHMSegment) {
        if segment.base_ptr().is_null() {
            return;
        }
        let prev = segment.ref_count.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 {
            let ptr = segment
                .base_ptr
                .swap(std::ptr::null_mut(), Ordering::SeqCst);
            if !ptr.is_null() {
                // SAFETY: ptr/size came from `create_segment`'s boxed slice;
                // swapped out above so it can be reconstructed once only.
                let slice =
                    unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), segment.size) };
                drop(unsafe { Box::from_raw(slice) });
            }
        } else if prev <= 0 {
            // Underflow guard: restore the count, free nothing.
            segment.ref_count.fetch_add(1, Ordering::SeqCst);
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal exported C ABI. Previously the crate exported nothing at all
// despite the documented "Rust + C ABI" surface. Ownership: strings are
// released with `kestrel_free_c_string`; segments created here are released
// with `kestrel_segment_dec_ref` (the struct value itself is caller-owned
// storage written by `kestrel_segment_create`).
// ---------------------------------------------------------------------------

/// ABI version of the exported C surface.
#[unsafe(no_mangle)]
#[must_use]
pub extern "C" fn kestrel_abi_version() -> u32 {
    1
}

/// Convert a NUL-terminated C string into an owned [`CString`] written to
/// `out`. `s` must be null-terminated (caller contract).
///
/// Returns 0 on success, `-1` on null arguments, `-2` if the text is not
/// valid UTF-8 or contains bytes `CString` cannot represent.
///
/// # Safety
/// `s` must be a valid NUL-terminated string and `out` a valid writable
/// `CString` (or null, for the `-1` path).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_rust_to_c_string(s: *const c_char, out: *mut CString) -> c_int {
    if s.is_null() || out.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees `s` is a valid NUL-terminated string.
    let Ok(text) = (unsafe { std::ffi::CStr::from_ptr(s) }).to_str() else {
        return -2;
    };
    match ffi::try_rust_to_c_string(text) {
        Ok(c) => {
            // SAFETY: `out` is a valid writable `CString` per caller contract.
            unsafe { std::ptr::write(out, c) };
            0
        }
        Err(_) => -2,
    }
}

/// Release a string created by [`kestrel_rust_to_c_string`]. Null-safe.
///
/// # Safety
/// `c` must be null or point at a live `CString` from
/// `kestrel_rust_to_c_string` that has not been freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_free_c_string(c: *mut CString) {
    if c.is_null() {
        return;
    }
    // SAFETY: caller guarantees `c` points at a live `CString` from
    // `kestrel_rust_to_c_string` that has not been freed yet.
    ffi::free_c_string(unsafe { &mut *c });
}

/// Allocate a segment of `size` bytes into caller-owned storage `out`.
///
/// Returns 0 on success, `-1` on null `out`, `-3` if `size` is 0, `-4` on
/// allocation failure.
///
/// # Safety
/// `out` must be null or valid writable storage for a `SHMSegment`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_segment_create(size: usize, out: *mut shm::SHMSegment) -> c_int {
    if out.is_null() {
        return -1;
    }
    match shm::create_segment(size) {
        Ok(seg) => {
            // SAFETY: `out` is valid writable caller storage per contract.
            unsafe { std::ptr::write(out, seg) };
            0
        }
        Err(e) => e.code,
    }
}

/// Decrement a segment's refcount (freeing at zero). Null-safe.
/// After the count reaches zero the segment must not be used again.
///
/// # Safety
/// `seg` must be null or point at a live segment from
/// `kestrel_segment_create` with no outstanding borrows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_segment_dec_ref(seg: *mut shm::SHMSegment) {
    if seg.is_null() {
        return;
    }
    // SAFETY: caller guarantees `seg` points at a live segment from
    // `kestrel_segment_create` whose refcount has not reached zero yet.
    shm::dec_ref(unsafe { &*seg });
}

/// Connect a daemon client. On success `*out` owns a heap `Client`
/// (release with [`kestrel_client_free`]); returns 0, `-1` null args,
/// `-2` on connect/handshake failure.
///
/// # Safety
/// `path` must be a valid NUL-terminated string, `hash` (if non-null) 32
/// readable bytes, `out` valid writable storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_client_connect(
    path: *const c_char,
    hash: *const u8,
    out: *mut *mut Client,
) -> c_int {
    if path.is_null() || out.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees NUL-terminated `path` (checked above).
    let Ok(path_str) = unsafe { std::ffi::CStr::from_ptr(path) }.to_str() else {
        return -2;
    };
    let config_hash: [u8; 32] = if hash.is_null() {
        [0u8; 32]
    } else {
        // SAFETY: caller guarantees 32 readable bytes at `hash`.
        unsafe { std::ptr::read(hash.cast::<[u8; 32]>()) }
    };
    match Client::connect(path_str, config_hash) {
        Ok(client) => {
            // SAFETY: `out` valid writable per caller contract.
            unsafe { std::ptr::write(out, Box::into_raw(Box::new(client))) };
            0
        }
        Err(_) => -2,
    }
}

/// Open a session on a connected client. Returns 0 or `-1` on error/null.
///
/// # Safety
/// `handle` must be null or a live client from [`kestrel_client_connect`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_client_open_session(handle: *mut Client, sid: u64) -> c_int {
    if handle.is_null() {
        return -1;
    }
    // SAFETY: caller guarantees a live client handle.
    match unsafe { &mut *handle }.open_session(sid) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Append prompt tokens. Returns 0 or `-1` on error/null.
///
/// # Safety
/// `handle` as above; `tokens` must be `n` readable u32s (or null if n=0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_client_append(
    handle: *mut Client,
    sid: u64,
    tokens: *const u32,
    n: usize,
    final_: c_int,
) -> c_int {
    if handle.is_null() || (tokens.is_null() && n > 0) {
        return -1;
    }
    // SAFETY: caller guarantees `n` readable u32s at `tokens`.
    let slice = if n == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    match unsafe { &mut *handle }.append_tokens(sid, slice, final_ != 0) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Generate up to `max_out` tokens into `out_tokens` (capacity `cap`).
/// Returns the number written (≤ cap), or `-1` on error/null.
///
/// # Safety
/// `handle` as above; `out_tokens` must hold `cap` writable u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_client_generate(
    handle: *mut Client,
    sid: u64,
    max_out: u32,
    out_tokens: *mut u32,
    cap: usize,
) -> c_int {
    if handle.is_null() || out_tokens.is_null() {
        return -1;
    }
    match unsafe { &mut *handle }.generate(sid, max_out, 0, 0, 0) {
        Ok(tokens) => {
            let n = tokens.len().min(cap);
            // SAFETY: caller guarantees `cap` writable u32s.
            unsafe {
                std::ptr::copy_nonoverlapping(tokens.as_ptr(), out_tokens, n);
            }
            {
                // `n <= cap` is bounded well below `c_int::MAX`.
                c_int::try_from(n).unwrap_or(c_int::MAX)
            }
        }
        Err(_) => -1,
    }
}

/// Release a client from [`kestrel_client_connect`]. Null-safe.
///
/// # Safety
/// `handle` must be null or a live client not freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_client_free(handle: *mut Client) {
    if !handle.is_null() {
        // SAFETY: caller guarantees a live, unfreed client handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_call_wrapper() {
        let result = ffi::call_c_function(|| Ok::<String, String>("test".to_string()));
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test");
    }

    #[test]
    fn test_rust_to_c_string_readback_after_churn() {
        // Regression: the returned pointer used to dangle into a dropped
        // CString. Read back after allocating/freeing other strings.
        let mut c_str = ffi::rust_to_c_string("hello world");
        for i in 0..16 {
            let mut junk = ffi::rust_to_c_string(&format!("junk {i}"));
            ffi::free_c_string(&mut junk);
        }
        assert_eq!(ffi::c_to_rust_string(&c_str).unwrap(), "hello world");
        ffi::free_c_string(&mut c_str);
        assert!(c_str.data.is_null());
        assert_eq!(c_str.length, 0);
    }

    #[test]
    fn test_interior_nul_never_panics() {
        let bad = ffi::rust_to_c_string("a\0b");
        assert!(bad.data.is_null());
        assert!(ffi::try_rust_to_c_string("a\0b").is_err());
        let err = ffi::call_c_function::<(), _>(|| Err("x\0y".to_string())).unwrap_err();
        assert_eq!(err.code, -2);
        let err2 = ffi::from_rust_error("x\0y");
        assert_eq!(err2.code, -2);
        assert!(err2.message.is_null());
    }

    #[test]
    fn test_c_error_creation_and_free() {
        let mut err = ffi::from_rust_error("test error");
        assert_eq!(err.code, -1);
        assert!(!err.message.is_null());
        ffi::free_c_error(&mut err);
        assert!(err.message.is_null());
    }

    #[test]
    fn test_c_to_rust_string_is_length_bounded() {
        // Bytes contain an interior NUL with no terminator in range; the
        // length field alone must bound the read.
        let bytes = b"a\0b".as_slice();
        let c = CString {
            data: bytes.as_ptr().cast::<c_char>(),
            length: bytes.len(),
        };
        assert_eq!(ffi::c_to_rust_string(&c).unwrap(), "a\0b");
        let null = CString {
            data: std::ptr::null(),
            length: 0,
        };
        assert_eq!(ffi::c_to_rust_string(&null).unwrap_err().code, 1);
    }

    #[test]
    fn test_shm_segment_allocates_requested_size() {
        let seg = shm::create_segment(1024).unwrap();
        assert_eq!(seg.size, 1024);
        assert_eq!(seg.ref_count(), 1);
        assert_eq!(seg.is_mapped, 1);
        assert!(!seg.base_ptr().is_null());
        // Writing the full advertised size must be in-bounds.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(seg.base_ptr().cast_mut().cast::<u8>(), seg.size)
        };
        slice.fill(0xAB);
        assert!(slice.iter().all(|&b| b == 0xAB));
        shm::inc_ref(&seg);
        assert_eq!(seg.ref_count(), 2);
        shm::dec_ref(&seg);
        assert_eq!(seg.ref_count(), 1);
        shm::dec_ref(&seg);
        assert_eq!(seg.ref_count(), 0);
        assert!(seg.base_ptr().is_null());
        // Double dec_ref is a safe no-op (previously aborted).
        shm::dec_ref(&seg);
        assert!(shm::create_segment(0).is_err());
    }

    #[test]
    fn test_c_abi_surface() {
        assert_eq!(kestrel_abi_version(), 1);
        let mut out = CString {
            data: std::ptr::null(),
            length: 0,
        };
        let input = b"via abi\0";
        assert_eq!(
            unsafe {
                kestrel_rust_to_c_string(
                    input.as_ptr().cast::<c_char>(),
                    std::ptr::addr_of_mut!(out),
                )
            },
            0
        );
        assert_eq!(ffi::c_to_rust_string(&out).unwrap(), "via abi");
        unsafe { kestrel_free_c_string(std::ptr::addr_of_mut!(out)) };
        assert!(out.data.is_null());
        assert_eq!(
            unsafe { kestrel_rust_to_c_string(std::ptr::null(), std::ptr::addr_of_mut!(out)) },
            -1
        );

        let mut seg = shm::SHMSegment {
            base_ptr: AtomicPtr::new(std::ptr::null_mut()),
            size: 0,
            ref_count: AtomicI32::new(0),
            is_mapped: 0,
        };
        assert_eq!(
            unsafe { kestrel_segment_create(64, std::ptr::addr_of_mut!(seg)) },
            0
        );
        assert_eq!(seg.size, 64);
        unsafe { kestrel_segment_dec_ref(std::ptr::addr_of_mut!(seg)) };
        assert!(seg.base_ptr().is_null());
        unsafe { kestrel_segment_dec_ref(std::ptr::null_mut()) };
        unsafe { kestrel_free_c_string(std::ptr::null_mut()) };
    }

    #[test]
    fn client_handshake_fd_pass_and_open_session() {
        use std::io::Read as _;
        use std::os::fd::AsRawFd as _;
        use std::os::unix::net::UnixStream;
        let name = format!("sdk-client-test-{}", std::process::id());
        let (set, shm_fd) = kestrel_shm::transport::create_and_unlink_named_with_fd(&name).unwrap();
        let (a, b) = UnixStream::pair().unwrap();
        let server = std::thread::spawn(move || {
            let mut a = a;
            kestrel_shm::transport::uds_server_hello(a.as_raw_fd()).unwrap();
            kestrel_shm::transport::send_fd(a.as_raw_fd(), shm_fd).unwrap();
            let mut buf = [0u8; 128];
            a.read_exact(&mut buf).unwrap();
            let session: kestrel_shm::protocol::OpenSession =
                unsafe { std::ptr::read_unaligned(buf.as_ptr().cast()) };
            assert_eq!(session.kind, kestrel_shm::protocol::KIND_OPEN_SESSION);
            assert_eq!(session.sid, 7);
            unsafe {
                let _ = libc::close(shm_fd);
            }
        });
        let mut client = Client::from_stream(b, [3u8; 32]).unwrap();
        client.open_session(7).unwrap();
        server.join().unwrap();
        // Coherence: write via client mapping, read via server mapping.
        unsafe {
            *client.shm_ptr().add(kestrel_shm::transport::BLOB_OFFSET) = 0x5A;
            assert_eq!(*set.ptr().add(kestrel_shm::transport::BLOB_OFFSET), 0x5A);
        }
    }
}

/// Synchronous client for the kestreld control socket (§2.1, §10.2):
/// `Hello`/`HelloAck`, `SCM_RIGHTS` fd passing, memory-map of the shared
/// regions, then 128-byte control frames + ring token streams.
pub mod client {
    use std::io::{self, Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    use kestrel_shm::protocol::{
        APPEND_FINAL, APPEND_STREAM, Append, BLOB_BYTES, Cancel, Checkpoint, DropSnapshot,
        Error as ErrorFrame, Fork, Generate, KIND_ERROR, KIND_PREFIX_PINNED, KIND_STATS,
        OpenSession, PinPrefix, PrefixPinned, Restore, Rewind, Shutdown, Stats,
    };
    use kestrel_shm::ring::{A2eSlot, E2aSlot, RingHeader, SpscRing};
    use kestrel_shm::transport::{
        ShmRegion, ShmSet, TOTAL_SHM_BYTES, map_fd, recv_fd, uds_client_hello,
    };

    /// Connected daemon client with the shared-memory mapping held open.
    pub struct Client {
        stream: UnixStream,
        shm: ShmSet,
        arena_off: usize,
        config_hash: [u8; 32],
    }

    impl std::fmt::Debug for Client {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Client")
                .field("arena_off", &self.arena_off)
                .finish_non_exhaustive()
        }
    }

    impl Client {
        /// Connect to the daemon at `path`, handshake, receive + map SHM.
        ///
        /// # Errors
        /// I/O errors from connect/handshake/fd-passing/mmap.
        pub fn connect(path: &str, config_hash: [u8; 32]) -> io::Result<Self> {
            let stream = UnixStream::connect(path)?;
            Self::from_stream(stream, config_hash)
        }

        /// Wrap an already-connected stream (tests use socketpairs).
        ///
        /// # Errors
        /// As [`Client::connect`].
        pub fn from_stream(stream: UnixStream, config_hash: [u8; 32]) -> io::Result<Self> {
            uds_client_hello(stream.as_raw_fd())?;
            let fd = recv_fd(stream.as_raw_fd())?;
            let shm = match map_fd(fd, TOTAL_SHM_BYTES) {
                Ok(set) => {
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    set
                }
                Err(e) => {
                    unsafe {
                        let _ = libc::close(fd);
                    }
                    return Err(e);
                }
            };
            Ok(Self {
                stream,
                shm,
                arena_off: 0,
                config_hash,
            })
        }

        /// Raw fd of the control stream.
        #[must_use]
        pub fn fd(&self) -> std::os::raw::c_int {
            self.stream.as_raw_fd()
        }

        /// Shared mapping base pointer.
        #[must_use]
        pub fn shm_ptr(&self) -> *mut u8 {
            self.shm.ptr()
        }

        fn write_frame<T>(&mut self, frame: &T) -> io::Result<()> {
            debug_assert_eq!(core::mem::size_of::<T>(), 128);
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    std::ptr::addr_of!(*frame).cast::<u8>(),
                    core::mem::size_of::<T>(),
                )
            };
            self.stream.write_all(bytes)
        }

        fn read_frame_raw(&mut self) -> io::Result<[u8; 128]> {
            let mut buf = [0u8; 128];
            self.stream.read_exact(&mut buf)?;
            Ok(buf)
        }

        fn check_error(raw: &[u8; 128]) -> io::Result<()> {
            let kind = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if kind == KIND_ERROR {
                let frame = unsafe { std::ptr::read_unaligned(raw.as_ptr().cast::<ErrorFrame>()) };
                let dlen = (frame.detail_len as usize).min(frame.detail.len());
                let detail = String::from_utf8_lossy(&frame.detail[..dlen]);
                return Err(io::Error::other(format!(
                    "daemon error {}: {detail}",
                    frame.code
                )));
            }
            Ok(())
        }

        /// Open a session bound to this client's config hash.
        ///
        /// # Errors
        /// I/O errors; daemon `Error` frames map to `Other`.
        pub fn open_session(&mut self, sid: u64) -> io::Result<()> {
            self.write_frame(&OpenSession::new(sid, self.config_hash))
        }

        /// Append prompt tokens via the blob arena. `final_` marks the
        /// last chunk of the prompt (prefill completes on the daemon).
        ///
        /// # Errors
        /// `InvalidInput` if the arena overflows; I/O errors otherwise.
        pub fn append_tokens(&mut self, sid: u64, tokens: &[u32], final_: bool) -> io::Result<()> {
            let byte_len = tokens
                .len()
                .checked_mul(4)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "append overflow"))?;
            let end = self
                .arena_off
                .checked_add(byte_len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "append overflow"))?;
            if end > BLOB_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "blob arena full",
                ));
            }
            let blob = self
                .shm
                .region_ptr(ShmRegion::Blob)
                .ok_or_else(|| io::Error::other("no blob region"))?;
            // SAFETY: arena_off..end is inside the blob region (checked above).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens.as_ptr().cast::<u8>(),
                    blob.add(self.arena_off),
                    byte_len,
                );
            }
            let flags = if final_ { APPEND_FINAL } else { APPEND_STREAM };
            let frame = Append::new(
                sid,
                u64::try_from(self.arena_off).unwrap_or(u64::MAX),
                u32::try_from(tokens.len()).unwrap_or(u32::MAX),
                flags,
            );
            self.arena_off = end;
            self.write_frame(&frame)
        }

        /// Generate up to `max_out` tokens, streaming them from the E2A
        /// ring. Returns early when the daemon marks `finish`.
        ///
        /// # Errors
        /// Timeout (10 s) waiting on the ring, or daemon `Error` frames
        /// surfaced as `Other` if the stream closes mid-generation.
        pub fn generate(
            &mut self,
            sid: u64,
            max_out: u32,
            sampler: u32,
            grammar_id: u32,
            think_mode: u32,
        ) -> io::Result<Vec<u32>> {
            self.write_frame(&Generate::new(
                sid, max_out, sampler, grammar_id, think_mode,
            ))?;
            let header_ptr = self
                .shm
                .region_ptr(ShmRegion::E2aRing)
                .ok_or_else(|| io::Error::other("no e2a region"))?;
            let (count, slot_bytes) = unsafe {
                let h = &*header_ptr.cast::<RingHeader>();
                (h.slot_count as usize, h.slot_bytes as usize)
            };
            if slot_bytes != core::mem::size_of::<E2aSlot>() || count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "e2a ring not initialized",
                ));
            }
            let slots: &mut [E2aSlot] = unsafe {
                std::slice::from_raw_parts_mut(header_ptr.add(512).cast::<E2aSlot>(), count)
            };
            let header: &RingHeader = unsafe { &*header_ptr.cast::<RingHeader>() };
            let mut ring = SpscRing::new(header, slots, count);
            // A Generate round ends at the `finish` slot, not at
            // `max_out`: burst rounds carry their tokens per iteration
            // (§2.2, `accepted_depth` bursts included) and end at an
            // empty `finish` terminator, and stopping early would leave
            // it for the next round (which would then return 0 tokens).
            // The daemon ends every round at `finish` — exactly
            // `max_out` committed tokens, fewer only when the grammar
            // dead-ends — so popping to `finish` never overshoots.
            let mut out: Vec<u32> = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                match ring.try_pop() {
                    Ok(Some(slot)) => {
                        let n = (slot.n_tokens as usize).min(8);
                        out.extend_from_slice(&slot.tokens[..n]);
                        if slot.finish != 0 {
                            break;
                        }
                    }
                    Ok(None) => {
                        if Instant::now() > deadline {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "generation timed out",
                            ));
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(e) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("ring pop: {e}"),
                        ));
                    }
                }
            }
            Ok(out)
        }

        /// Cancel in-flight generation for `sid` (epoch bump on daemon).
        ///
        /// # Errors
        /// I/O errors.
        pub fn cancel(&mut self, sid: u64) -> io::Result<()> {
            self.write_frame(&Cancel::new(sid))
        }

        /// Fork session `src` into `dst` (`CoW` `KV` pages).
        ///
        /// # Errors
        /// I/O errors.
        pub fn fork(&mut self, src: u64, dst: u64) -> io::Result<()> {
            self.write_frame(&Fork::new(src, dst))
        }

        /// Rewind session `sid` to token position `to_pos`.
        ///
        /// # Errors
        /// I/O errors.
        pub fn rewind(&mut self, sid: u64, to_pos: u64) -> io::Result<()> {
            self.write_frame(&Rewind::new(sid, to_pos))
        }

        /// Pin the connection's current session prefix as a snapshot;
        /// returns the pinned reply. (`PinPrefix` has no sid field: the
        /// daemon pins the session from the latest `open_session` on
        /// this connection. `sid` is accepted for API symmetry.)
        ///
        /// # Errors
        /// Daemon `Error` frames or I/O errors.
        pub fn pin_prefix(
            &mut self,
            sid: u64,
            tier: u32,
            parent_snapshot: u64,
            blob_off: u64,
            n: u32,
        ) -> io::Result<PrefixPinned> {
            let _ = sid;
            self.write_frame(&PinPrefix::new(tier, parent_snapshot, blob_off, n))?;
            let raw = self.read_frame_raw()?;
            Self::check_error(&raw)?;
            if !raw.starts_with(&KIND_PREFIX_PINNED.to_le_bytes()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected PrefixPinned reply",
                ));
            }
            Ok(unsafe { std::ptr::read_unaligned(raw.as_ptr().cast::<PrefixPinned>()) })
        }

        /// Checkpoint session `sid` to `path` on the daemon (`.kpfx`).
        /// The daemon replies with an `Error` frame on failure.
        ///
        /// # Errors
        /// I/O errors writing the frame.
        pub fn checkpoint(&mut self, sid: u64) -> io::Result<()> {
            self.write_frame(&Checkpoint::new(sid))
        }

        /// Restore a `.kpfx` snapshot from `path` (adopted by the next
        /// `open_session` on the daemon — see daemon docs).
        ///
        /// # Errors
        /// I/O errors, or `InvalidInput` for over-long paths.
        pub fn restore(&mut self, path: &[u8]) -> io::Result<()> {
            if path.len() > 104 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "restore path too long",
                ));
            }
            self.write_frame(&Restore::new(0, path))
        }

        /// Drop a snapshot by session/snapshot id bits.
        ///
        /// # Errors
        /// I/O errors.
        pub fn drop_snapshot(&mut self, sid: u64) -> io::Result<()> {
            self.write_frame(&DropSnapshot::new(sid))
        }

        /// Fetch daemon stats.
        ///
        /// # Errors
        /// Daemon `Error` frames or I/O errors.
        pub fn stats(&mut self) -> io::Result<Stats> {
            let mut frame = Stats::new();
            frame.kind = KIND_STATS;
            self.write_frame(&frame)?;
            let raw = self.read_frame_raw()?;
            Self::check_error(&raw)?;
            if !raw.starts_with(&KIND_STATS.to_le_bytes()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected Stats reply",
                ));
            }
            let stats: Stats = unsafe { std::ptr::read_unaligned(raw.as_ptr().cast::<Stats>()) };
            Ok(stats)
        }

        /// Ask the daemon to shut down (best-effort; stream may close).
        ///
        /// # Errors
        /// I/O errors.
        pub fn shutdown(&mut self) -> io::Result<()> {
            self.write_frame(&Shutdown::new())?;
            let _ = self.stream.flush();
            Ok(())
        }

        /// Push one raw A2E slot (used by tests/tools driving the ring directly).
        ///
        /// # Errors
        /// `WouldBlock` when the ring is full.
        pub fn push_a2e(&mut self, slot: A2eSlot) -> io::Result<()> {
            let header_ptr = self
                .shm
                .region_ptr(ShmRegion::A2eRing)
                .ok_or_else(|| io::Error::other("no a2e region"))?;
            let (count, slot_bytes) = unsafe {
                let h = &*header_ptr.cast::<RingHeader>();
                (h.slot_count as usize, h.slot_bytes as usize)
            };
            if slot_bytes != core::mem::size_of::<A2eSlot>() || count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "a2e ring not initialized",
                ));
            }
            let slots: &mut [A2eSlot] = unsafe {
                std::slice::from_raw_parts_mut(header_ptr.add(512).cast::<A2eSlot>(), count)
            };
            let header: &RingHeader = unsafe { &*header_ptr.cast::<RingHeader>() };
            let mut ring = SpscRing::new(header, slots, count);
            ring.try_push(slot)
                .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "a2e ring full"))
        }
    }
}

pub use client::Client;
