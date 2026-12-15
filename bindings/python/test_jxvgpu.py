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

    with jxvgpu.Device(max_threads=2, memory_budget_bytes=64 * 1024 * 1024) as dev:
        info = dev.info()
        assert info["is_physical_gpu"] is False
        assert info["cuda_compatible"] is False
        assert info["max_threads"] == 2

        n = 256
        with (
            dev.allocate(n * 4) as a,
            dev.allocate(n * 4) as b,
            dev.allocate(n * 4) as out,
            dev.allocate(4) as dot_out,
            dev.create_command_queue() as q,
        ):
            va = [float(i) - 10.0 for i in range(n)]
            vb = [2.0] * n
            a.write_f32(va)
            b.write_f32(vb)

            q.vec_add_f32(a, b, out, n)
            q.synchronize()
            res = out.read_f32(n)
            for i in range(n):
                assert math.isclose(res[i], va[i] + vb[i], rel_tol=1e-5)

            q.vec_mul_f32(a, b, out, n)
            q.synchronize()
            res = out.read_f32(n)
            for i in range(n):
                assert math.isclose(res[i], va[i] * vb[i], rel_tol=1e-5)

            q.relu_f32(a, out, n)
            q.synchronize()
            res = out.read_f32(n)
            for i in range(n):
                assert math.isclose(res[i], max(0.0, va[i]), rel_tol=1e-5)

            q.dot_f32(a, b, dot_out, 4)
            q.synchronize()
            expected_dot = (-10.0 - 9.0 - 8.0 - 7.0) * 2.0
            assert math.isclose(dot_out.read_f32(1)[0], expected_dot, rel_tol=1e-5)

            # 4x4 MatMul verification
            with (
                dev.allocate(16 * 4) as ma,
                dev.allocate(16 * 4) as mb,
                dev.allocate(16 * 4) as mc,
            ):
                ma.write_f32([2.0] * 16)
                mb.write_f32([3.0] * 16)
                q.matmul_f32(ma, mb, mc, 4, 4, 4)
                q.synchronize()
                mat = mc.read_f32(16)
                assert all(math.isclose(v, 24.0, rel_tol=1e-5) for v in mat)

    print("PASS: python_sdk_tests (C ABI v0.1.0, vec_add + vec_mul + relu + dot + matmul verified)")


if __name__ == "__main__":
    main()
