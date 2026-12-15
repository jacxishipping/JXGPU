"""JX-VGPU Python SDK bindings backed by the native `jxvgpu_api` C ABI shared library."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


class _VersionC(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("patch", ctypes.c_uint32),
    ]


class _DeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("is_physical_gpu", ctypes.c_uint8),
        ("cuda_compatible", ctypes.c_uint8),
        ("max_threads", ctypes.c_uint32),
        ("memory_budget_bytes", ctypes.c_uint64),
        ("active_memory_bytes", ctypes.c_uint64),
    ]


def _default_library_names() -> List[str]:
    if sys.platform.startswith("win"):
        return ["jxvgpu_api.dll"]
    if sys.platform == "darwin":
        return ["libjxvgpu_api.dylib"]
    return ["libjxvgpu_api.so"]


def _load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates: List[Path] = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("JXVGPU_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))

    repo_root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        for name in _default_library_names():
            candidates.append(repo_root / "target" / profile / name)

    for path in candidates:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib

    raise FileNotFoundError(
        "Could not locate native jxvgpu_api shared library. "
        "Build it with `cargo build -p jxvgpu-api` or set JXVGPU_LIB_PATH."
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.jxvgpu_sdk_version.argtypes = []
    lib.jxvgpu_sdk_version.restype = _VersionC

    lib.jxvgpu_last_error.argtypes = []
    lib.jxvgpu_last_error.restype = ctypes.c_char_p

    lib.jxvgpu_discover_host_json.argtypes = []
    lib.jxvgpu_discover_host_json.restype = ctypes.c_void_p

    lib.jxvgpu_string_free.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_string_free.restype = None

    lib.jxvgpu_device_create_cpu.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_device_create_cpu.restype = ctypes.c_int32

    lib.jxvgpu_device_destroy.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_device_destroy.restype = None

    lib.jxvgpu_device_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_DeviceInfoC),
    ]
    lib.jxvgpu_device_get_info.restype = ctypes.c_int32

    lib.jxvgpu_buffer_allocate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_buffer_allocate.restype = ctypes.c_int32

    lib.jxvgpu_buffer_free.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_buffer_free.restype = None

    lib.jxvgpu_buffer_write_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.jxvgpu_buffer_write_f32.restype = ctypes.c_int32

    lib.jxvgpu_buffer_read_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.jxvgpu_buffer_read_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_queue_create.restype = ctypes.c_int32

    lib.jxvgpu_queue_destroy.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_queue_destroy.restype = None

    lib.jxvgpu_queue_vec_add_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.jxvgpu_queue_vec_add_f32.restype = ctypes.c_int32
    lib.jxvgpu_queue_vec_mul_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.jxvgpu_queue_vec_mul_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_matmul_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.jxvgpu_queue_matmul_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_relu_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.jxvgpu_queue_relu_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_dot_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.jxvgpu_queue_dot_f32.restype = ctypes.c_int32

    for _name in ("jxvgpu_queue_softmax_f32", "jxvgpu_queue_gelu_f32"):
        _fn = getattr(lib, _name)
        _fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        _fn.restype = ctypes.c_int32

    lib.jxvgpu_queue_layer_norm_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,
    ]
    lib.jxvgpu_queue_layer_norm_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_rms_norm_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_float,
    ]
    lib.jxvgpu_queue_rms_norm_f32.restype = ctypes.c_int32

    lib.jxvgpu_queue_synchronize.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_queue_synchronize.restype = ctypes.c_int32


def _float32_view(values: object) -> Tuple[object, ctypes.POINTER(ctypes.c_float), int]:
    """Returns ``(owner, pointer, count)`` for a float32 sequence.

    Contiguous NumPy ``float32`` arrays are passed through without copying. Any other
    sequence is materialized into a ctypes array whose owner keeps it alive for the call.
    """
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    if np is not None and isinstance(values, np.ndarray):
        arr = np.ascontiguousarray(values, dtype=np.float32)
        return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.size)
    seq = list(values)  # type: ignore[call-overload]
    arr = (ctypes.c_float * len(seq))(*seq)
    return arr, arr, len(seq)


def _check_status(lib: ctypes.CDLL, fn_name: str, status: int) -> None:
    if status != 0:
        raw = lib.jxvgpu_last_error()
        detail = f": {raw.decode('utf-8', errors='replace')}" if raw else ""
        raise RuntimeError(f"{fn_name} failed with status {status}{detail}")


class Buffer:
    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p) -> None:
        self._lib = lib
        self._handle = handle

    def write_f32(self, values: Sequence[float]) -> None:
        """Uploads float32 values. Contiguous NumPy float32 arrays are used zero-copy."""
        _owner, ptr, count = _float32_view(values)
        status = self._lib.jxvgpu_buffer_write_f32(self._handle, ptr, count)
        _check_status(self._lib, "jxvgpu_buffer_write_f32", status)

    def read_f32(self, count: int) -> List[float]:
        arr = (ctypes.c_float * count)()
        status = self._lib.jxvgpu_buffer_read_f32(self._handle, arr, count)
        _check_status(self._lib, "jxvgpu_buffer_read_f32", status)
        return [arr[i] for i in range(count)]

    def read_into_f32(self, out: object) -> None:
        """Downloads into a writable sequence or contiguous float32 NumPy array."""
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            np = None
        if np is not None and isinstance(out, np.ndarray):
            if out.dtype != np.float32 or not out.flags["C_CONTIGUOUS"] or not out.flags["WRITEABLE"]:
                raise ValueError("out must be a writable contiguous float32 NumPy array")
            ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            status = self._lib.jxvgpu_buffer_read_f32(self._handle, ptr, int(out.size))
            _check_status(self._lib, "jxvgpu_buffer_read_f32", status)
            return
        count = len(out)  # type: ignore[arg-type]
        arr = (ctypes.c_float * count)()
        status = self._lib.jxvgpu_buffer_read_f32(self._handle, arr, count)
        _check_status(self._lib, "jxvgpu_buffer_read_f32", status)
        for i in range(count):
            out[i] = arr[i]  # type: ignore[index]

    def close(self) -> None:
        if self._handle:
            self._lib.jxvgpu_buffer_free(self._handle)
            self._handle = None

    def __enter__(self) -> "Buffer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class CommandQueue:
    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p) -> None:
        self._lib = lib
        self._handle = handle

    def vec_add_f32(self, a: Buffer, b: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_vec_add_f32(
            self._handle, a._handle, b._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_vec_add_f32", status)

    def vec_mul_f32(self, a: Buffer, b: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_vec_mul_f32(
            self._handle, a._handle, b._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_vec_mul_f32", status)

    def relu_f32(self, input: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_relu_f32(
            self._handle, input._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_relu_f32", status)

    def dot_f32(self, a: Buffer, b: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_dot_f32(
            self._handle, a._handle, b._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_dot_f32", status)

    def softmax_f32(self, input: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_softmax_f32(
            self._handle, input._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_softmax_f32", status)

    def gelu_f32(self, input: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_gelu_f32(
            self._handle, input._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_gelu_f32", status)

    def layer_norm_f32(
        self,
        input: Buffer,
        weight: Buffer,
        out: Buffer,
        elements: int,
        eps: float = 1e-5,
        bias: Optional[Buffer] = None,
    ) -> None:
        status = self._lib.jxvgpu_queue_layer_norm_f32(
            self._handle,
            input._handle,
            weight._handle,
            bias._handle if bias is not None else None,
            out._handle,
            elements,
            eps,
        )
        _check_status(self._lib, "jxvgpu_queue_layer_norm_f32", status)

    def rms_norm_f32(
        self,
        input: Buffer,
        weight: Buffer,
        out: Buffer,
        elements: int,
        eps: float = 1e-5,
    ) -> None:
        status = self._lib.jxvgpu_queue_rms_norm_f32(
            self._handle, input._handle, weight._handle, out._handle, elements, eps
        )
        _check_status(self._lib, "jxvgpu_queue_rms_norm_f32", status)

    def matmul_f32(self, a: Buffer, b: Buffer, c: Buffer, m: int, k: int, n: int) -> None:
        status = self._lib.jxvgpu_queue_matmul_f32(
            self._handle, a._handle, b._handle, c._handle, m, k, n
        )
        _check_status(self._lib, "jxvgpu_queue_matmul_f32", status)

    def synchronize(self) -> None:
        status = self._lib.jxvgpu_queue_synchronize(self._handle)
        _check_status(self._lib, "jxvgpu_queue_synchronize", status)

    def close(self) -> None:
        if self._handle:
            self._lib.jxvgpu_queue_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CommandQueue":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Device:
    def __init__(
        self,
        max_threads: int = 0,
        memory_budget_bytes: int = 0,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = _load_library(lib_path)
        handle = ctypes.c_void_p()
        status = self._lib.jxvgpu_device_create_cpu(
            max_threads, memory_budget_bytes, ctypes.byref(handle)
        )
        _check_status(self._lib, "jxvgpu_device_create_cpu", status)
        self._handle = handle

    @staticmethod
    def api_version(lib_path: Optional[str] = None) -> Tuple[int, int, int]:
        lib = _load_library(lib_path)
        v = lib.jxvgpu_sdk_version()
        return (int(v.major), int(v.minor), int(v.patch))

    @staticmethod
    def discover_host(lib_path: Optional[str] = None) -> Dict[str, object]:
        lib = _load_library(lib_path)
        ptr = lib.jxvgpu_discover_host_json()
        if not ptr:
            raise RuntimeError("jxvgpu_discover_host_json returned null")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            assert raw is not None
            return json.loads(raw.decode("utf-8"))
        finally:
            lib.jxvgpu_string_free(ptr)

    def info(self) -> Dict[str, object]:
        out = _DeviceInfoC()
        status = self._lib.jxvgpu_device_get_info(self._handle, ctypes.byref(out))
        _check_status(self._lib, "jxvgpu_device_get_info", status)
        return {
            "is_physical_gpu": bool(out.is_physical_gpu),
            "cuda_compatible": bool(out.cuda_compatible),
            "max_threads": int(out.max_threads),
            "memory_budget_bytes": int(out.memory_budget_bytes),
            "active_memory_bytes": int(out.active_memory_bytes),
        }

    def allocate(self, size_bytes: int) -> Buffer:
        buf = ctypes.c_void_p()
        status = self._lib.jxvgpu_buffer_allocate(self._handle, size_bytes, ctypes.byref(buf))
        _check_status(self._lib, "jxvgpu_buffer_allocate", status)
        return Buffer(self._lib, buf)

    def create_command_queue(self) -> CommandQueue:
        q = ctypes.c_void_p()
        status = self._lib.jxvgpu_queue_create(self._handle, ctypes.byref(q))
        _check_status(self._lib, "jxvgpu_queue_create", status)
        return CommandQueue(self._lib, q)

    def close(self) -> None:
        if self._handle:
            self._lib.jxvgpu_device_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
