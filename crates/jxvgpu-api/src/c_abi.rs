use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_device::DeviceConfig;
use jxvgpu_memory::DeviceBuffer;

use crate::{
    ComputeKernel, JxVgpu, VirtualCommandQueue, VirtualDeviceHandle, SDK_API_VERSION_MAJOR,
    SDK_API_VERSION_MINOR, SDK_API_VERSION_PATCH,
};

pub const JXVGPU_OK: i32 = 0;
pub const JXVGPU_ERR_INVALID_ARG: i32 = 1;
pub const JXVGPU_ERR_RUNTIME: i32 = 2;
pub const JXVGPU_ERR_PANIC: i32 = 3;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    let cstr = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("jxvgpu internal error").expect("static CString"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

fn ffi_guard<F>(f: F) -> i32
where
    F: FnOnce() -> JxResult<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => JXVGPU_OK,
        Ok(Err(err)) => {
            let code = match err {
                JxError::InvalidArgument(_) => JXVGPU_ERR_INVALID_ARG,
                _ => JXVGPU_ERR_RUNTIME,
            };
            set_last_error(err.to_string());
            code
        }
        Err(_) => {
            set_last_error("unexpected Rust panic across JX-VGPU C ABI boundary");
            JXVGPU_ERR_PANIC
        }
    }
}

/// Opaque C handle to a JX-VGPU virtual compute device.
pub struct JxVgpuDeviceHandle(VirtualDeviceHandle);

/// Opaque C handle to a JX-VGPU virtual device buffer backed by aligned host RAM.
pub struct JxVgpuBufferHandle(DeviceBuffer);

/// Opaque C handle to a JX-VGPU command queue.
pub struct JxVgpuQueueHandle(VirtualCommandQueue);

#[repr(C)]
pub struct JxVgpuVersionC {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[repr(C)]
pub struct JxVgpuDeviceInfoC {
    pub is_physical_gpu: u8,
    pub cuda_compatible: u8,
    pub max_threads: u32,
    pub memory_budget_bytes: u64,
    pub active_memory_bytes: u64,
}

#[no_mangle]
pub extern "C" fn jxvgpu_sdk_version() -> JxVgpuVersionC {
    JxVgpuVersionC {
        major: SDK_API_VERSION_MAJOR,
        minor: SDK_API_VERSION_MINOR,
        patch: SDK_API_VERSION_PATCH,
    }
}

/// Returns a thread-local NUL-terminated error message from the last failed C ABI call
/// on the calling thread, or NULL if the last call succeeded.
/// The returned pointer remains valid until the next JX-VGPU C ABI call on the same thread.
#[no_mangle]
pub extern "C" fn jxvgpu_last_error() -> *const c_char {
    catch_unwind(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => std::ptr::null(),
        })
    })
    .unwrap_or(std::ptr::null())
}

/// Returns a newly allocated JSON string with live host CPU capabilities.
/// Caller must free it via `jxvgpu_string_free`.
#[no_mangle]
pub extern "C" fn jxvgpu_discover_host_json() -> *mut c_char {
    clear_last_error();
    let res = catch_unwind(|| {
        let caps = JxVgpu::discover_host()?;
        let json = serde_json::to_string(&caps)
            .map_err(|e| JxError::Config(format!("failed to serialize host capabilities: {e}")))?;
        CString::new(json)
            .map(CString::into_raw)
            .map_err(|e| JxError::Config(format!("invalid CString in host JSON: {e}")))
    });
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            set_last_error(err.to_string());
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("unexpected Rust panic in jxvgpu_discover_host_json");
            std::ptr::null_mut()
        }
    }
}

/// Frees a string returned by `jxvgpu_*_json()` functions.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `jxvgpu_*_json()`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_string_free(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            let _ = CString::from_raw(ptr);
        }
    }));
}

/// Creates a native CPU virtual device. `max_threads == 0` uses all available host threads;
/// `memory_budget_bytes == 0` uses the default safe host RAM budget cap.
///
/// # Safety
/// `out_device` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_create_cpu(
    max_threads: u32,
    memory_budget_bytes: u64,
    out_device: *mut *mut JxVgpuDeviceHandle,
) -> i32 {
    ffi_guard(|| {
        if out_device.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_device_create_cpu: out_device pointer is null".into(),
            ));
        }
        let mut cfg = DeviceConfig::cpu();
        if max_threads > 0 {
            cfg = cfg.with_max_threads(max_threads as usize);
        }
        if memory_budget_bytes > 0 {
            cfg = cfg.with_memory_budget_bytes(memory_budget_bytes);
        }
        let dev = JxVgpu::create_device(cfg)?;
        *out_device = Box::into_raw(Box::new(JxVgpuDeviceHandle(dev)));
        Ok(())
    })
}

/// Destroys a virtual device handle and reclaims its worker threads and host RAM quota.
///
/// # Safety
/// `device` must be null or a pointer created by `jxvgpu_device_create_cpu`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_destroy(device: *mut JxVgpuDeviceHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !device.is_null() {
            let _ = Box::from_raw(device);
        }
    }));
}

/// Queries device capabilities and current memory usage.
///
/// # Safety
/// `device` and `out_info` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_get_info(
    device: *const JxVgpuDeviceHandle,
    out_info: *mut JxVgpuDeviceInfoC,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_info.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_device_get_info: device or out_info pointer is null".into(),
            ));
        }
        let dev = &(*device).0;
        let caps = dev.capabilities();
        let mem = dev.memory_status();
        *out_info = JxVgpuDeviceInfoC {
            is_physical_gpu: u8::from(caps.is_physical_gpu),
            cuda_compatible: u8::from(caps.cuda_compatible),
            max_threads: caps.max_threads as u32,
            memory_budget_bytes: caps.memory_budget_bytes,
            active_memory_bytes: mem.active_capacity_bytes,
        };
        Ok(())
    })
}

/// Allocates a virtual device buffer backed by aligned host System RAM.
///
/// # Safety
/// `device` and `out_buffer` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_allocate(
    device: *const JxVgpuDeviceHandle,
    size_bytes: usize,
    out_buffer: *mut *mut JxVgpuBufferHandle,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_buffer.is_null() || size_bytes == 0 {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_allocate: null pointer or zero size_bytes".into(),
            ));
        }
        let buf = (*device).0.allocate(size_bytes)?;
        *out_buffer = Box::into_raw(Box::new(JxVgpuBufferHandle(buf)));
        Ok(())
    })
}

/// Destroys a virtual device buffer handle and returns its memory block to the slab pool/OS.
///
/// # Safety
/// `buffer` must be null or created by `jxvgpu_buffer_allocate`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_free(buffer: *mut JxVgpuBufferHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buffer.is_null() {
            let _ = Box::from_raw(buffer);
        }
    }));
}

/// Copies `count` `float` elements from host memory into `buffer`.
///
/// # Safety
/// `buffer` and `src` (valid for `count` floats) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_write_f32(
    buffer: *const JxVgpuBufferHandle,
    src: *const f32,
    count: usize,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() || (count > 0 && src.is_null()) {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_write_f32: null buffer or source pointer".into(),
            ));
        }
        let slice = if count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(src, count)
        };
        (*buffer).0.write_f32(slice)
    })
}

/// Copies `count` `float` elements from `buffer` into host memory `dst`.
///
/// # Safety
/// `buffer` and `dst` (valid for `count` mutable floats) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_read_f32(
    buffer: *const JxVgpuBufferHandle,
    dst: *mut f32,
    count: usize,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() || (count > 0 && dst.is_null()) {
            return Err(JxError::InvalidArgument(
                "jxvgpu_buffer_read_f32: null buffer or destination pointer".into(),
            ));
        }
        let vals = (*buffer).0.read_f32(count)?;
        if count > 0 {
            std::ptr::copy_nonoverlapping(vals.as_ptr(), dst, count);
        }
        Ok(())
    })
}

/// Creates a command queue bound to `device`.
///
/// # Safety
/// `device` and `out_queue` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_create(
    device: *const JxVgpuDeviceHandle,
    out_queue: *mut *mut JxVgpuQueueHandle,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_queue.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_create: null device or out_queue pointer".into(),
            ));
        }
        let q = (*device).0.create_command_queue()?;
        *out_queue = Box::into_raw(Box::new(JxVgpuQueueHandle(q)));
        Ok(())
    })
}

/// Destroys a command queue handle.
///
/// # Safety
/// `queue` must be null or created by `jxvgpu_queue_create`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_destroy(queue: *mut JxVgpuQueueHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !queue.is_null() {
            let _ = Box::from_raw(queue);
        }
    }));
}

/// Enqueues FP32 vector addition `out = a + b` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_vec_add_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_vec_add_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::VectorAddF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 elementwise vector multiplication `out = a * b` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_vec_mul_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_vec_mul_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::VectorMulF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 ReLU activation `out[i] = max(0, input[i])` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_relu_f32(
    queue: *const JxVgpuQueueHandle,
    input: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || input.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_relu_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::ReluF32 {
            input: (*input).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues FP32 dot product `out[0] = sum(a[i] * b[i])` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null; `out` must hold at least 4 bytes.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_dot_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    out: *const JxVgpuBufferHandle,
    elements: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_dot_f32: null handle argument".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::DotProductF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            out: (*out).0.clone(),
            elements,
        })
    })
}

/// Enqueues dense FP32 matrix multiplication `c[m, n] = a[m, k] * b[k, n]` on `queue`.
///
/// # Safety
/// All handle pointers must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_matmul_f32(
    queue: *const JxVgpuQueueHandle,
    a: *const JxVgpuBufferHandle,
    b: *const JxVgpuBufferHandle,
    c: *const JxVgpuBufferHandle,
    m: usize,
    k: usize,
    n: usize,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || a.is_null() || b.is_null() || c.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_matmul_f32: null handle argument".into(),
            ));
        }
        if m.checked_mul(k).is_none() || k.checked_mul(n).is_none() || m.checked_mul(n).is_none() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_matmul_f32: matrix dimension multiplication overflow".into(),
            ));
        }
        (*queue).0.execute(ComputeKernel::MatMulF32 {
            a: (*a).0.clone(),
            b: (*b).0.clone(),
            c: (*c).0.clone(),
            m,
            k,
            n,
        })
    })
}

/// Synchronizes all enqueued work on `queue`.
///
/// # Safety
/// `queue` must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_synchronize(queue: *const JxVgpuQueueHandle) -> i32 {
    ffi_guard(|| {
        if queue.is_null() {
            return Err(JxError::InvalidArgument(
                "jxvgpu_queue_synchronize: null queue pointer".into(),
            ));
        }
        let _ = (*queue).0.synchronize()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn c_abi_reports_last_error_and_clears_on_success() {
        let _guard = crate::TEST_RUNTIME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: Passing null triggers INVALID_ARG without dereferencing.
        let rc = unsafe { jxvgpu_device_create_cpu(0, 0, std::ptr::null_mut()) };
        assert_eq!(rc, JXVGPU_ERR_INVALID_ARG);

        let err_ptr = jxvgpu_last_error();
        assert!(!err_ptr.is_null());
        // SAFETY: `jxvgpu_last_error` returns a valid NUL-terminated thread-local string.
        let err_str = unsafe { CStr::from_ptr(err_ptr) }
            .to_str()
            .expect("utf8 error");
        assert!(err_str.contains("out_device"));

        // Subsequent valid call clears thread-local last error.
        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: `&mut dev` is a valid pointer.
        let ok = unsafe { jxvgpu_device_create_cpu(1, 32 * 1024 * 1024, &mut dev) };
        assert_eq!(ok, JXVGPU_OK);
        assert!(jxvgpu_last_error().is_null());
        // SAFETY: `dev` was created by `jxvgpu_device_create_cpu`.
        unsafe { jxvgpu_device_destroy(dev) };
    }

    #[test]
    fn r6_4_c_abi_rejects_null_handles_zero_alloc_and_dimension_overflow() {
        let _guard = crate::TEST_RUNTIME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let mut dev: *mut JxVgpuDeviceHandle = std::ptr::null_mut();
        // SAFETY: Valid pointer to receive device handle.
        assert_eq!(
            unsafe { jxvgpu_device_create_cpu(1, 32 * 1024 * 1024, &mut dev) },
            JXVGPU_OK
        );

        let mut buf: *mut JxVgpuBufferHandle = std::ptr::null_mut();
        // Zero-byte allocation rejected cleanly.
        assert_eq!(
            unsafe { jxvgpu_buffer_allocate(dev, 0, &mut buf) },
            JXVGPU_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { jxvgpu_buffer_allocate(dev, 64, &mut buf) },
            JXVGPU_OK
        );

        let mut queue: *mut JxVgpuQueueHandle = std::ptr::null_mut();
        assert_eq!(unsafe { jxvgpu_queue_create(dev, &mut queue) }, JXVGPU_OK);

        // Overflowing matmul dimensions rejected before enqueuing.
        assert_eq!(
            unsafe { jxvgpu_queue_matmul_f32(queue, buf, buf, buf, usize::MAX, 2, 2) },
            JXVGPU_ERR_INVALID_ARG
        );
        assert!(!jxvgpu_last_error().is_null());

        // Null handle checks on all queue operations.
        assert_eq!(
            unsafe { jxvgpu_queue_vec_mul_f32(std::ptr::null(), buf, buf, buf, 4) },
            JXVGPU_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { jxvgpu_queue_relu_f32(queue, std::ptr::null(), buf, 4) },
            JXVGPU_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { jxvgpu_queue_dot_f32(queue, buf, std::ptr::null(), buf, 4) },
            JXVGPU_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { jxvgpu_queue_synchronize(std::ptr::null()) },
            JXVGPU_ERR_INVALID_ARG
        );

        // Freeing null pointers is a safe no-op.
        unsafe {
            jxvgpu_string_free(std::ptr::null_mut());
            jxvgpu_buffer_free(std::ptr::null_mut());
            jxvgpu_queue_destroy(std::ptr::null_mut());
            jxvgpu_device_destroy(std::ptr::null_mut());

            // Proper allocator pairing cleanup.
            jxvgpu_queue_destroy(queue);
            jxvgpu_buffer_free(buf);
            jxvgpu_device_destroy(dev);
        }
    }
}
