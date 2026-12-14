use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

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

/// Returns a newly allocated JSON string with live host CPU capabilities.
/// Caller must free it via `jxvgpu_string_free`.
#[no_mangle]
pub extern "C" fn jxvgpu_discover_host_json() -> *mut c_char {
    let res = catch_unwind(|| {
        let caps = JxVgpu::discover_host().ok()?;
        let json = serde_json::to_string(&caps).ok()?;
        CString::new(json).ok().map(CString::into_raw)
    });
    match res {
        Ok(Some(ptr)) => ptr,
        _ => std::ptr::null_mut(),
    }
}

/// Frees a string returned by `jxvgpu_*_json()` functions.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `jxvgpu_*_json()`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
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
    if out_device.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut cfg = DeviceConfig::cpu();
        if max_threads > 0 {
            cfg = cfg.with_max_threads(max_threads as usize);
        }
        if memory_budget_bytes > 0 {
            cfg = cfg.with_memory_budget_bytes(memory_budget_bytes);
        }
        let dev = JxVgpu::create_device(cfg)?;
        *out_device = Box::into_raw(Box::new(JxVgpuDeviceHandle(dev)));
        Ok::<(), jxvgpu_core::JxError>(())
    }));
    match res {
        Ok(Ok(())) => JXVGPU_OK,
        Ok(Err(_)) => JXVGPU_ERR_RUNTIME,
        Err(_) => JXVGPU_ERR_PANIC,
    }
}

/// Destroys a virtual device handle and reclaims its worker threads and host RAM quota.
///
/// # Safety
/// `device` must be null or a pointer created by `jxvgpu_device_create_cpu`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_device_destroy(device: *mut JxVgpuDeviceHandle) {
    if !device.is_null() {
        let _ = Box::from_raw(device);
    }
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
    if device.is_null() || out_info.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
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
    JXVGPU_OK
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
    if device.is_null() || out_buffer.is_null() || size_bytes == 0 {
        return JXVGPU_ERR_INVALID_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let buf = (*device).0.allocate(size_bytes)?;
        *out_buffer = Box::into_raw(Box::new(JxVgpuBufferHandle(buf)));
        Ok::<(), jxvgpu_core::JxError>(())
    }));
    match res {
        Ok(Ok(())) => JXVGPU_OK,
        Ok(Err(_)) => JXVGPU_ERR_RUNTIME,
        Err(_) => JXVGPU_ERR_PANIC,
    }
}

/// Destroys a virtual device buffer handle and returns its memory block to the slab pool/OS.
///
/// # Safety
/// `buffer` must be null or created by `jxvgpu_buffer_allocate`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_buffer_free(buffer: *mut JxVgpuBufferHandle) {
    if !buffer.is_null() {
        let _ = Box::from_raw(buffer);
    }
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
    if buffer.is_null() || (count > 0 && src.is_null()) {
        return JXVGPU_ERR_INVALID_ARG;
    }
    let slice = if count == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(src, count)
    };
    match (*buffer).0.write_f32(slice) {
        Ok(()) => JXVGPU_OK,
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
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
    if buffer.is_null() || (count > 0 && dst.is_null()) {
        return JXVGPU_ERR_INVALID_ARG;
    }
    match (*buffer).0.read_f32(count) {
        Ok(vals) => {
            if count > 0 {
                std::ptr::copy_nonoverlapping(vals.as_ptr(), dst, count);
            }
            JXVGPU_OK
        }
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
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
    if device.is_null() || out_queue.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
    }
    match (*device).0.create_command_queue() {
        Ok(q) => {
            *out_queue = Box::into_raw(Box::new(JxVgpuQueueHandle(q)));
            JXVGPU_OK
        }
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
}

/// Destroys a command queue handle.
///
/// # Safety
/// `queue` must be null or created by `jxvgpu_queue_create`.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_destroy(queue: *mut JxVgpuQueueHandle) {
    if !queue.is_null() {
        let _ = Box::from_raw(queue);
    }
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
    if queue.is_null() || a.is_null() || b.is_null() || out.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
    }
    match (*queue).0.execute(ComputeKernel::VectorAddF32 {
        a: (*a).0.clone(),
        b: (*b).0.clone(),
        out: (*out).0.clone(),
        elements,
    }) {
        Ok(()) => JXVGPU_OK,
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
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
    if queue.is_null() || a.is_null() || b.is_null() || c.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
    }
    match (*queue).0.execute(ComputeKernel::MatMulF32 {
        a: (*a).0.clone(),
        b: (*b).0.clone(),
        c: (*c).0.clone(),
        m,
        k,
        n,
    }) {
        Ok(()) => JXVGPU_OK,
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
}

/// Synchronizes all enqueued work on `queue`.
///
/// # Safety
/// `queue` must be valid and non-null.
#[no_mangle]
pub unsafe extern "C" fn jxvgpu_queue_synchronize(queue: *const JxVgpuQueueHandle) -> i32 {
    if queue.is_null() {
        return JXVGPU_ERR_INVALID_ARG;
    }
    match (*queue).0.synchronize() {
        Ok(_) => JXVGPU_OK,
        Err(_) => JXVGPU_ERR_RUNTIME,
    }
}
