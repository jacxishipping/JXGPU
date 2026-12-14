/// Attempts to pin the calling worker thread to a specific logical CPU index `core_index`.
/// Returns `true` if the OS accepted the affinity mask, or `false` if unsupported/out-of-range.
pub fn pin_current_thread_to_core(core_index: usize) -> bool {
    if core_index >= 64 {
        return false;
    }

    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(
                hthread: *mut core::ffi::c_void,
                dwthreadaffinitymask: usize,
            ) -> usize;
        }

        let mask: usize = 1usize << core_index;
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for the calling thread.
        let prev = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
        prev != 0
    }

    #[cfg(not(windows))]
    {
        let _ = core_index;
        false
    }
}
