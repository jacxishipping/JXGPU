#include "jxvgpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    const auto ver = jxvgpu_sdk_version();
    if (ver.major != 0 || ver.minor != 2) {
        std::fprintf(stderr, "FAIL: unexpected SDK version %u.%u.%u\n", ver.major, ver.minor, ver.patch);
        return 1;
    }

    const std::string host_json = jxvgpu::Device::discover_host_json();
    if (host_json.find("System RAM (Host)") == std::string::npos) {
        std::fprintf(stderr, "FAIL: host JSON missing honest System RAM backing\n");
        return 1;
    }

    auto device = jxvgpu::Device::create_cpu(2, 64ULL * 1024ULL * 1024ULL);
    const auto info = device.info();
    if (info.is_physical_gpu != 0 || info.cuda_compatible != 0 || info.max_threads != 2) {
        std::fprintf(stderr, "FAIL: unexpected device info\n");
        return 1;
    }

    constexpr size_t N = 128;
    auto a = device.allocate(N * sizeof(float));
    auto b = device.allocate(N * sizeof(float));
    auto out = device.allocate(N * sizeof(float));

    std::vector<float> va(N), vb(N);
    for (size_t i = 0; i < N; ++i) {
        va[i] = static_cast<float>(i) - 10.0f;
        vb[i] = 2.0f;
    }
    a.write_f32(va);
    b.write_f32(vb);

    auto queue = device.create_command_queue();
    queue.vec_add_f32(a, b, out, N);
    queue.synchronize();

    auto res = out.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(res[i] - (va[i] + vb[i])) > 1e-5f) {
            std::fprintf(stderr, "FAIL: vec_add mismatch at %zu\n", i);
            return 1;
        }
    }

    queue.vec_mul_f32(a, b, out, N);
    queue.synchronize();
    res = out.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        if (std::fabs(res[i] - (va[i] * vb[i])) > 1e-5f) {
            std::fprintf(stderr, "FAIL: vec_mul mismatch at %zu\n", i);
            return 1;
        }
    }

    queue.relu_f32(a, out, N);
    queue.synchronize();
    res = out.read_f32(N);
    for (size_t i = 0; i < N; ++i) {
        const float expected = va[i] > 0.0f ? va[i] : 0.0f;
        if (std::fabs(res[i] - expected) > 1e-5f) {
            std::fprintf(stderr, "FAIL: relu mismatch at %zu\n", i);
            return 1;
        }
    }

    auto dot_out = device.allocate(sizeof(float));
    queue.dot_f32(a, b, dot_out, 4);
    queue.synchronize();
    const float dot_val = dot_out.read_f32(1)[0];
    const float expected_dot = (-10.0f - 9.0f - 8.0f - 7.0f) * 2.0f;
    if (std::fabs(dot_val - expected_dot) > 1e-4f) {
        std::fprintf(stderr, "FAIL: dot mismatch got=%f expected=%f\n", dot_val, expected_dot);
        return 1;
    }

    // R6.4 negative boundary & exception-detail propagation tests
    bool caught_zero_alloc = false;
    try {
        auto bad = device.allocate(0);
        (void)bad;
    } catch (const std::runtime_error& ex) {
        caught_zero_alloc = std::string(ex.what()).find("size_bytes") != std::string::npos;
    }
    if (!caught_zero_alloc) {
        std::fprintf(stderr, "FAIL: allocate(0) did not throw descriptive runtime_error\n");
        return 1;
    }

    bool caught_overflow = false;
    try {
        queue.matmul_f32(a, b, out, static_cast<size_t>(-1), 2, 2);
    } catch (const std::runtime_error& ex) {
        caught_overflow = std::string(ex.what()).find("overflow") != std::string::npos;
    }
    if (!caught_overflow) {
        std::fprintf(stderr, "FAIL: matmul_f32 overflow did not throw descriptive runtime_error\n");
        return 1;
    }

    // SDK ABI 0.2.0 AI model error handling + optional real GGUF inference/streaming/batch test
    bool caught_missing_model = false;
    try {
        auto bad_model = device.load_gguf_model("nonexistent_jxvgpu_model_path.gguf", 128);
        (void)bad_model;
    } catch (const std::runtime_error&) {
        caught_missing_model = true;
    }
    if (!caught_missing_model) {
        std::fprintf(stderr, "FAIL: missing GGUF model did not throw runtime_error\n");
        return 1;
    }

#if defined(_MSC_VER)
    char* model_env = nullptr;
    size_t model_env_len = 0;
    const bool has_model = (_dupenv_s(&model_env, &model_env_len, "JXVGPU_TEST_GGUF_MODEL") == 0 && model_env != nullptr && model_env[0] != '\0');
    const std::string model_path = has_model ? std::string(model_env) : std::string();
    std::free(model_env);
#else
    const char* model_env = std::getenv("JXVGPU_TEST_GGUF_MODEL");
    const bool has_model = (model_env != nullptr && model_env[0] != '\0');
    const std::string model_path = has_model ? std::string(model_env) : std::string();
#endif
    if (has_model) {
        // Use a dedicated device with default host RAM budget so large 0.5B-3B GGUF models fit cleanly.
        auto ai_device = jxvgpu::Device::create_cpu(2, 0);
        auto model = ai_device.load_gguf_model(model_path, 128);
        const std::string minfo = model.info_json();
        if (minfo.find("\"has_tokenizer\":true") == std::string::npos) {
            std::fprintf(stderr, "FAIL: model info missing tokenizer flag\n");
            return 1;
        }
        auto cfg = jxvgpu::Model::default_generation_config();
        cfg.max_new_tokens = 8;
        cfg.temperature = 0.0f;
        const std::string gen_json = model.generate_text_json("Once upon a time", &cfg);
        if (gen_json.find("\"generated_text\"") == std::string::npos) {
            std::fprintf(stderr, "FAIL: generate_text_json missing generated_text\n");
            return 1;
        }
        size_t streamed = 0;
        const std::string stream_json = model.generate_stream_json(
            "Once upon a time",
            [&](uint32_t, std::string_view, size_t) -> bool {
                ++streamed;
                return streamed < 3; // cooperative early stop after 3 tokens
            },
            &cfg
        );
        if (streamed != 3 || stream_json.find("\"generated_text\"") == std::string::npos) {
            std::fprintf(stderr, "FAIL: streaming early stop produced %zu tokens\n", streamed);
            return 1;
        }
        const std::string batch_json = model.generate_batch_json({"Once upon a time", "A little dog"}, 2, &cfg);
        if (batch_json.find("\"completed_requests\":2") == std::string::npos) {
            std::fprintf(stderr, "FAIL: batch inference did not complete 2 requests\n");
            return 1;
        }
    }

    std::printf("PASS: cpp_sdk_tests (C++20 RAII SDK over jxvgpu_api C ABI v%u.%u.%u)\n", ver.major, ver.minor, ver.patch);
    return 0;
}
