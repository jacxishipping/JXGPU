use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

use jxvgpu_core::{JxError, JxResult};

/// Default alignment (64 bytes = cache line & AVX-512 vector width).
pub const DEFAULT_ALIGNMENT_BYTES: usize = 64;
/// Page alignment (4096 bytes) for large tensor buffers (>= 1 MiB).
pub const PAGE_ALIGNMENT_BYTES: usize = 4096;
/// Threshold at which allocations automatically upgrade to page alignment.
pub const LARGE_BUFFER_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Low-level RAII block of aligned host System RAM.
#[derive(Debug)]
pub struct AlignedBlock {
    ptr: NonNull<u8>,
    layout: Layout,
    requested_bytes: usize,
}

// SAFETY: `AlignedBlock` uniquely owns its heap allocation and exposes synchronized access through higher layers.
unsafe impl Send for AlignedBlock {}
unsafe impl Sync for AlignedBlock {}

impl AlignedBlock {
    /// Allocates a zero-initialized block of host System RAM with the specified alignment.
    pub fn allocate(requested_bytes: usize, alignment: usize) -> JxResult<Self> {
        if requested_bytes == 0 {
            return Err(JxError::InvalidArgument(
                "cannot allocate a 0-byte device buffer".to_string(),
            ));
        }
        if !alignment.is_power_of_two() || alignment < DEFAULT_ALIGNMENT_BYTES {
            return Err(JxError::InvalidArgument(format!(
                "alignment ({alignment}) must be a power of two >= {DEFAULT_ALIGNMENT_BYTES}"
            )));
        }

        // Round capacity up to a multiple of alignment for SIMD tail safety.
        let capacity = requested_bytes
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| {
                JxError::InvalidArgument("buffer size overflow during alignment rounding".into())
            })?;

        let layout = Layout::from_size_align(capacity, alignment).map_err(|e| {
            JxError::InvalidArgument(format!(
                "invalid memory layout ({capacity}, {alignment}): {e}"
            ))
        })?;

        // SAFETY: `layout.size() > 0` is guaranteed since `requested_bytes > 0`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(JxError::OutOfMemory {
            requested_bytes: capacity as u64,
            available_bytes: 0,
        })?;

        debug_assert_eq!((ptr.as_ptr() as usize) % alignment, 0);

        Ok(Self {
            ptr,
            layout,
            requested_bytes,
        })
    }

    /// Updates the logical requested size when a pooled block is reused.
    pub(crate) fn set_requested_bytes(&mut self, requested_bytes: usize) {
        debug_assert!(requested_bytes <= self.layout.size());
        self.requested_bytes = requested_bytes;
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub fn capacity_bytes(&self) -> usize {
        self.layout.size()
    }

    pub fn alignment(&self) -> usize {
        self.layout.align()
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `requested_bytes <= layout.size()` and initialized.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.requested_bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely borrowed here and valid for `requested_bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.requested_bytes) }
    }

    pub fn zero_fill(&mut self) {
        // SAFETY: `ptr` is valid for `layout.size()` bytes.
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr(), 0, self.layout.size());
        }
    }
}

impl Drop for AlignedBlock {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}
