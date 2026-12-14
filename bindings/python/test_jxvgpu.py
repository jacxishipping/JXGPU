"""End-to-end verification tests for JX-VGPU Python bindings."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jxvgpu  # noqa: E402


def main() -> None:
    ver = jxvgpu.Device.api_version()
    assert ver == (0, 1, 0), f"unexpected version: {ver}"

    host = jxvgpu.Device.discover_host()
    assert host["physical_cores"] >= 1
    assert host["memory"]["memory_kind"] == "System RAM (Host)"

    with jxvgpu.Device(max_threads=4, memory_budget_bytes=64 * 1024 * 1024) as dev:
        info = dev.info()
        assert info["is_physical_gpu"] is False
        assert info["cuda_compatible"] is False
        assert info["max_threads"] == 4

        n = 256
        a = dev.allocate(n * 4)
        b = dev.allocate(n * 4)
        out = dev.allocate(n * 4)

        a.write_f32([float(i) for i in range(n)])
        b.write_f32([float(i * 3) for i in range(n)])

        q = dev.create_command_queue()
        q.vec_add_f32(a, b, out, n)
        q.synchronize()

        res = out.read_f32(n)
        for i in range(n):
            assert math.isclose(res[i], float(i * 4), rel_tol=1e-5)

        # 4x4 MatMul verification
        ma = dev.allocate(16 * 4)
        mb = dev.allocate(16 * 4)
        mc = dev.allocate(16 * 4)
        ma.write_f32([2.0] * 16)
        mb.write_f32([3.0] * 16)
        q.matmul_f32(ma, mb, mc, 4, 4, 4)
        q.synchronize()
        mat = mc.read_f32(16)
        assert all(math.isclose(v, 24.0, rel_tol=1e-5) for v in mat)

        q.close()
        a.close()
        b.close()
        out.close()
        ma.close()
        mb.close()
        mc.close()

    print("PASS: python_sdk_tests (C ABI v0.1.0, vec_add + matmul verified)")


if __name__ == "__main__":
    main()
