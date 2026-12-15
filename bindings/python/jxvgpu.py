"""JX-VGPU Python SDK bindings backed by the native `jxvgpu_api` C ABI shared library."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple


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


class _GenerationConfigC(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("repetition_last_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("eos_token_id", ctypes.c_int32),
        ("stop_on_eos", ctypes.c_uint8),
    ]


_TOKEN_CALLBACK_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_uint32,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    repetition_last_n: int = 64
    seed: int = 42
    eos_token_id: Optional[int] = None
    stop_on_eos: bool = True

    def _to_c(self) -> _GenerationConfigC:
        return _GenerationConfigC(
            max_new_tokens=int(self.max_new_tokens),
            temperature=float(self.temperature),
            top_k=int(self.top_k),
            top_p=float(self.top_p),
            repetition_penalty=float(self.repetition_penalty),
            repetition_last_n=int(self.repetition_last_n),
            seed=int(self.seed),
            eos_token_id=-1 if self.eos_token_id is None else int(self.eos_token_id),
            stop_on_eos=1 if self.stop_on_eos else 0,
        )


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

    lib.jxvgpu_queue_synchronize.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_queue_synchronize.restype = ctypes.c_int32

    lib.jxvgpu_generation_config_default.argtypes = []
    lib.jxvgpu_generation_config_default.restype = _GenerationConfigC

    lib.jxvgpu_model_load_gguf.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_model_load_gguf.restype = ctypes.c_int32

    lib.jxvgpu_model_destroy.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_model_destroy.restype = None

    lib.jxvgpu_model_info_json.argtypes = [ctypes.c_void_p]
    lib.jxvgpu_model_info_json.restype = ctypes.c_void_p

    lib.jxvgpu_model_generate_text_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_GenerationConfigC),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_model_generate_text_json.restype = ctypes.c_int32

    lib.jxvgpu_model_generate_stream_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_GenerationConfigC),
        _TOKEN_CALLBACK_T,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_model_generate_stream_json.restype = ctypes.c_int32

    lib.jxvgpu_model_generate_batch_json.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(_GenerationConfigC),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jxvgpu_model_generate_batch_json.restype = ctypes.c_int32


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
        arr = (ctypes.c_float * len(values))(*values)
        status = self._lib.jxvgpu_buffer_write_f32(self._handle, arr, len(values))
        _check_status(self._lib, "jxvgpu_buffer_write_f32", status)

    def read_f32(self, count: int) -> List[float]:
        arr = (ctypes.c_float * count)()
        status = self._lib.jxvgpu_buffer_read_f32(self._handle, arr, count)
        _check_status(self._lib, "jxvgpu_buffer_read_f32", status)
        return [arr[i] for i in range(count)]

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

    def relu_f32(self, inp: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_relu_f32(
            self._handle, inp._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_relu_f32", status)

    def dot_f32(self, a: Buffer, b: Buffer, out: Buffer, elements: int) -> None:
        status = self._lib.jxvgpu_queue_dot_f32(
            self._handle, a._handle, b._handle, out._handle, elements
        )
        _check_status(self._lib, "jxvgpu_queue_dot_f32", status)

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


class Model:
    """Loaded pretrained GGUF model bound to a JX-VGPU virtual CPU device (SDK ABI 0.2.0)."""

    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p) -> None:
        self._lib = lib
        self._handle = handle

    def info(self) -> Dict[str, object]:
        ptr = self._lib.jxvgpu_model_info_json(self._handle)
        if not ptr:
            raw = self._lib.jxvgpu_last_error()
            detail = f": {raw.decode('utf-8', errors='replace')}" if raw else ""
            raise RuntimeError(f"jxvgpu_model_info_json failed{detail}")
        try:
            data = ctypes.cast(ptr, ctypes.c_char_p).value
            assert data is not None
            return json.loads(data.decode("utf-8"))
        finally:
            self._lib.jxvgpu_string_free(ptr)

    def generate(
        self, prompt: str, config: Optional[GenerationConfig] = None
    ) -> Dict[str, object]:
        c_cfg = config._to_c() if config is not None else None
        cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
        out_ptr = ctypes.c_void_p()
        status = self._lib.jxvgpu_model_generate_text_json(
            self._handle, prompt.encode("utf-8"), cfg_ptr, ctypes.byref(out_ptr)
        )
        _check_status(self._lib, "jxvgpu_model_generate_text_json", status)
        try:
            data = ctypes.cast(out_ptr.value, ctypes.c_char_p).value
            assert data is not None
            return json.loads(data.decode("utf-8"))
        finally:
            self._lib.jxvgpu_string_free(out_ptr)

    def stream(
        self,
        prompt: str,
        on_token: Callable[[int, str, int], bool],
        config: Optional[GenerationConfig] = None,
    ) -> Dict[str, object]:
        c_cfg = config._to_c() if config is not None else None
        cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
        cb_error: List[BaseException] = []

        def _trampoline(token_id: int, delta: bytes, step_index: int, _: object) -> int:
            try:
                keep_going = on_token(
                    int(token_id),
                    delta.decode("utf-8", errors="replace") if delta else "",
                    int(step_index),
                )
                return 0 if keep_going else 1
            except BaseException as exc:  # pragma: no cover
                cb_error.append(exc)
                return 1

        c_cb = _TOKEN_CALLBACK_T(_trampoline)
        out_ptr = ctypes.c_void_p()
        status = self._lib.jxvgpu_model_generate_stream_json(
            self._handle, prompt.encode("utf-8"), cfg_ptr, c_cb, None, ctypes.byref(out_ptr)
        )
        try:
            if cb_error:
                raise cb_error[0]
            _check_status(self._lib, "jxvgpu_model_generate_stream_json", status)
            data = ctypes.cast(out_ptr.value, ctypes.c_char_p).value
            assert data is not None
            return json.loads(data.decode("utf-8"))
        finally:
            if out_ptr.value:
                self._lib.jxvgpu_string_free(out_ptr)

    def iter_stream(
        self, prompt: str, config: Optional[GenerationConfig] = None
    ) -> Iterator[Dict[str, object]]:
        """Yields incremental token dicts `{token_id, text_delta, step_index}` and cancels cleanly on early break."""
        q: "queue.Queue[Optional[Tuple[str, object]]]" = queue.Queue()
        stop = threading.Event()

        def _worker() -> None:
            try:
                def _on_tok(tok_id: int, delta: str, step: int) -> bool:
                    if stop.is_set():
                        return False
                    q.put(("tok", {"token_id": tok_id, "text_delta": delta, "step_index": step}))
                    return not stop.is_set()

                self.stream(prompt, _on_tok, config=config)
            except BaseException as exc:
                q.put(("err", exc))
            finally:
                q.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "err":
                    raise payload  # type: ignore[misc]
                yield payload  # type: ignore[misc]
        finally:
            stop.set()
            thread.join(timeout=5.0)

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_batch_size: int = 0,
        config: Optional[GenerationConfig] = None,
    ) -> Dict[str, object]:
        encoded = [p.encode("utf-8") for p in prompts]
        arr = (ctypes.c_char_p * len(encoded))(*encoded)
        c_cfg = config._to_c() if config is not None else None
        cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
        out_ptr = ctypes.c_void_p()
        status = self._lib.jxvgpu_model_generate_batch_json(
            self._handle,
            arr,
            len(encoded),
            int(max_batch_size),
            cfg_ptr,
            ctypes.byref(out_ptr),
        )
        _check_status(self._lib, "jxvgpu_model_generate_batch_json", status)
        try:
            data = ctypes.cast(out_ptr.value, ctypes.c_char_p).value
            assert data is not None
            return json.loads(data.decode("utf-8"))
        finally:
            self._lib.jxvgpu_string_free(out_ptr)

    def close(self) -> None:
        if self._handle:
            self._lib.jxvgpu_model_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Model":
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

    def load_gguf_model(self, path: str | Path, max_context_len: int = 0) -> Model:
        m = ctypes.c_void_p()
        status = self._lib.jxvgpu_model_load_gguf(
            self._handle, str(path).encode("utf-8"), int(max_context_len), ctypes.byref(m)
        )
        _check_status(self._lib, "jxvgpu_model_load_gguf", status)
        return Model(self._lib, m)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.jxvgpu_device_destroy(handle)
            self._handle = None

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
