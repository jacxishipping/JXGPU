#include "jxvgpu.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    const auto ver = jxvgpu_sdk_version();
    if (ver.major != 0 || ver.minor != 1) {
        std::fprintf(stderr, "FAIL: unexpected SDK version %u.%u.%u\n", ver.major, ver.minor, ver.patch);
        return 1;
    }

    const std::string host_json = jxvgpu::Device::discover_host_json();
    if (host_json.find("System RAM (Host)") == std::string::npos) {
        std::fprintf(stderr, "FAIL: host JSON missing honest System RAM backing\n");
        return 1;
    }

    auto device = jxvgpu::Device::create_cpu(4, 64ULL * 1024ULL * 1024ULL);
    const auto info = device.info();
    if (info.is_physical_gpu != 0 || info.cuda_compatible != 0 || info.max_threads != 4) {
        std::fprintf(stderr, "FAIL: unexpected device info\n");
        return 1;
    }

    constexpr size_t N = 128;
    auto a = device.allocate(N * sizeof(float));
    auto b = device.allocate(N * sizeof(float));
    auto out = device.allocate(N * sizeof(float));

    std::vector<float> va(N), vb(N);
    for (size_t i = 0; i < N; ++i) {
        va[i] = static_cast<float>(i);
        vb[i] = static_cast<float>(i * 2);
    }
    a.write_f32(va);
    b.write_f32(vb);

    auto queue = device.create_command_queue();
    queue.vec_add_f32(a, b, out, N);
    queue.synchronize();

    const auto res = out.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(res[i] - static_cast<float>(i * 3)) > 1e-5f) {
            std::fprintf(stderr, "FAIL: vec_add mismatch at %zu\n", i);
            return 1;
        }
    }

    std::printf("PASS: cpp_sdk_tests (C++20 RAII SDK over jxvgpu_api C ABI v%u.%u.%u)\n", ver.major, ver.minor, ver.patch);
    return 0;
}
