//! kestrel-sdk: Rust + C ABI bindings.
//! # Purpose
//! Foreign function interface and ABI bindings between Rust and C for the kestrel runtime.

//! # FFI Bindings
//! 
//! Provides Foreign Function Interface and ABI bindings between Rust and C for the kestrel runtime.

use std::os::raw::{c_char, c_int, c_void};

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
    use super::*;
    use std::ffi::CStr;
    use std::ffi::CString as StdCString;

    pub fn call_c_function<R, F>(func: F) -> Result<R, CError>
    where
        F: FnOnce() -> Result<R, String>,
    {
        match func() {
            Ok(result) => Ok(result),
            Err(err) => {
                let c_str = StdCString::new(err).unwrap();
                let message = c_str.into_raw();
                Err(CError { code: -1, message })
            }
        }
    }

    pub fn rust_to_c_string(s: &str) -> CString {
        let c_str = StdCString::new(s).unwrap();
        let data = c_str.as_ptr();
        let length = c_str.to_bytes().len();
        CString { data, length }
    }

    pub fn c_to_rust_string(c: &CString) -> Result<String, CError> {
        if c.data.is_null() {
            return Err(CError { code: 1, message: std::ptr::null() });
        }
        unsafe {
            let c_str = CStr::from_ptr(c.data);
            c_str.to_str().ok()
                .map(|s| s.to_string())
                .ok_or_else(|| CError { code: 2, message: std::ptr::null() })
        }
    }

    pub fn from_rust_error(msg: &str) -> CError {
        let c_str = StdCString::new(msg).unwrap();
        let message = c_str.into_raw();
        CError { code: -1, message }
    }

    pub fn free_c_error(err: &mut CError) {
        if !err.message.is_null() {
            let _ = unsafe { StdCString::from_raw(err.message as *mut c_char) };
            err.message = std::ptr::null();
        }
    }
}

pub mod shm {
    use super::*;
    
    #[repr(C)]
    pub struct SHMSegment {
        pub base_ptr: *const c_void,
        pub size: usize,
        pub ref_count: c_int,
        pub is_mapped: c_int,
    }
    
    pub fn create_segment(size: usize) -> Result<SHMSegment, CError> {
        let base_ptr = Box::into_raw(Box::new([0u8; 0])) as *const c_void;
        Ok(SHMSegment {
            base_ptr,
            size,
            ref_count: 1,
            is_mapped: 0,
        })
    }
    
    pub fn inc_ref(segment: &mut SHMSegment) {
        if !segment.base_ptr.is_null() {
            segment.ref_count += 1;
        }
    }
    
    pub fn dec_ref(segment: &mut SHMSegment) {
        if !segment.base_ptr.is_null() && segment.ref_count > 0 {
            segment.ref_count -= 1;
            if segment.ref_count == 0 {
                let _ = unsafe { Box::from_raw(segment.base_ptr as *mut c_void) };
                segment.base_ptr = std::ptr::null();
            }
        }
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
    fn test_rust_to_c_string() {
        let c_str = ffi::rust_to_c_string("hello world");
        assert_eq!(c_str.length, 11);
        assert!(!c_str.data.is_null());
    }

    #[test]
    fn test_c_error_creation() {
        let err = ffi::from_rust_error("test error");
        assert_eq!(err.code, -1);
        assert!(!err.message.is_null());
    }

    #[test]
    fn test_shm_segment_creation() {
        let segment = shm::create_segment(1024);
        assert!(segment.is_ok());
        let seg = segment.unwrap();
        assert_eq!(seg.size, 1024);
        assert_eq!(seg.ref_count, 1);
        assert_eq!(seg.is_mapped, 0);
    }
}