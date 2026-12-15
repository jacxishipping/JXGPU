#pragma once

#include "../c/jxvgpu.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jxvgpu {

inline std::string last_error_detail() {
    const char* msg = jxvgpu_last_error();
    return (msg != nullptr && msg[0] != '\0') ? std::string(": ") + msg : std::string();
}

class Buffer {
public:
    explicit Buffer(JxVgpuBufferHandle* raw) : handle_(raw) {}
    ~Buffer() {
        if (handle_ != nullptr) {
            jxvgpu_buffer_free(handle_);
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                jxvgpu_buffer_free(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void write_f32(const std::vector<float>& src) const {
        if (jxvgpu_buffer_write_f32(handle_, src.data(), src.size()) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Buffer::write_f32 failed" + last_error_detail());
        }
    }

    std::vector<float> read_f32(size_t count) const {
        std::vector<float> out(count, 0.0f);
        if (jxvgpu_buffer_read_f32(handle_, out.data(), count) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Buffer::read_f32 failed" + last_error_detail());
        }
        return out;
    }

    const JxVgpuBufferHandle* raw() const noexcept { return handle_; }

private:
    JxVgpuBufferHandle* handle_ = nullptr;
};

class CommandQueue {
public:
    explicit CommandQueue(JxVgpuQueueHandle* raw) : handle_(raw) {}
    ~CommandQueue() {
        if (handle_ != nullptr) {
            jxvgpu_queue_destroy(handle_);
        }
    }

    CommandQueue(const CommandQueue&) = delete;
    CommandQueue& operator=(const CommandQueue&) = delete;

    CommandQueue(CommandQueue&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    CommandQueue& operator=(CommandQueue&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                jxvgpu_queue_destroy(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void vec_add_f32(const Buffer& a, const Buffer& b, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_vec_add_f32(handle_, a.raw(), b.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::vec_add_f32 failed" + last_error_detail());
        }
    }

    void vec_mul_f32(const Buffer& a, const Buffer& b, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_vec_mul_f32(handle_, a.raw(), b.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::vec_mul_f32 failed" + last_error_detail());
        }
    }

    void relu_f32(const Buffer& input, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_relu_f32(handle_, input.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::relu_f32 failed" + last_error_detail());
        }
    }

    void dot_f32(const Buffer& a, const Buffer& b, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_dot_f32(handle_, a.raw(), b.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::dot_f32 failed" + last_error_detail());
        }
    }

    void matmul_f32(
        const Buffer& a,
        const Buffer& b,
        const Buffer& c,
        size_t m,
        size_t k,
        size_t n
    ) const {
        if (jxvgpu_queue_matmul_f32(handle_, a.raw(), b.raw(), c.raw(), m, k, n) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::matmul_f32 failed" + last_error_detail());
        }
    }

    void synchronize() const {
        if (jxvgpu_queue_synchronize(handle_) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::synchronize failed" + last_error_detail());
        }
    }

private:
    JxVgpuQueueHandle* handle_ = nullptr;
};

class Model {
public:
    explicit Model(JxVgpuModelHandle* raw) : handle_(raw) {}
    ~Model() {
        if (handle_ != nullptr) {
            jxvgpu_model_destroy(handle_);
        }
    }

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    Model(Model&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Model& operator=(Model&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                jxvgpu_model_destroy(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    static JxVgpuGenerationConfigC default_generation_config() noexcept {
        return jxvgpu_generation_config_default();
    }

    std::string info_json() const {
        char* raw = jxvgpu_model_info_json(handle_);
        if (raw == nullptr) {
            throw std::runtime_error("jxvgpu::Model::info_json failed" + last_error_detail());
        }
        std::string result(raw);
        jxvgpu_string_free(raw);
        return result;
    }

    std::string generate_text_json(
        const std::string& prompt,
        const JxVgpuGenerationConfigC* config = nullptr
    ) const {
        char* raw = nullptr;
        if (jxvgpu_model_generate_text_json(handle_, prompt.c_str(), config, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Model::generate_text_json failed" + last_error_detail());
        }
        std::string result(raw != nullptr ? raw : "");
        jxvgpu_string_free(raw);
        return result;
    }

    std::string generate_stream_json(
        const std::string& prompt,
        const std::function<bool(uint32_t, std::string_view, size_t)>& on_token,
        const JxVgpuGenerationConfigC* config = nullptr
    ) const {
        struct StreamCtx {
            const std::function<bool(uint32_t, std::string_view, size_t)>* cb;
            std::exception_ptr error;
        } ctx{&on_token, nullptr};

        auto trampoline = [](uint32_t token_id, const char* delta, size_t step, void* ud) -> int32_t {
            auto* c = static_cast<StreamCtx*>(ud);
            try {
                const bool keep_going = (*c->cb)(token_id, delta != nullptr ? std::string_view(delta) : std::string_view(), step);
                return keep_going ? 0 : 1;
            } catch (...) {
                c->error = std::current_exception();
                return 1;
            }
        };

        char* raw = nullptr;
        const int32_t status = jxvgpu_model_generate_stream_json(
            handle_, prompt.c_str(), config, trampoline, &ctx, &raw);
        std::string result;
        if (raw != nullptr) {
            result.assign(raw);
            jxvgpu_string_free(raw);
        }
        if (ctx.error != nullptr) {
            std::rethrow_exception(ctx.error);
        }
        if (status != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Model::generate_stream_json failed" + last_error_detail());
        }
        return result;
    }

    std::string generate_batch_json(
        const std::vector<std::string>& prompts,
        size_t max_batch_size = 0,
        const JxVgpuGenerationConfigC* config = nullptr
    ) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(prompts.size());
        for (const auto& p : prompts) {
            ptrs.push_back(p.c_str());
        }
        char* raw = nullptr;
        if (jxvgpu_model_generate_batch_json(
                handle_, ptrs.data(), ptrs.size(), max_batch_size, config, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Model::generate_batch_json failed" + last_error_detail());
        }
        std::string result(raw != nullptr ? raw : "");
        jxvgpu_string_free(raw);
        return result;
    }

    const JxVgpuModelHandle* raw() const noexcept { return handle_; }

private:
    JxVgpuModelHandle* handle_ = nullptr;
};

class Device {
public:
    static Device create_cpu(uint32_t max_threads = 0, uint64_t memory_budget_bytes = 0) {
        JxVgpuDeviceHandle* raw = nullptr;
        if (jxvgpu_device_create_cpu(max_threads, memory_budget_bytes, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Device::create_cpu failed" + last_error_detail());
        }
        return Device(raw);
    }

    static std::string discover_host_json() {
        char* raw = jxvgpu_discover_host_json();
        if (raw == nullptr) {
            throw std::runtime_error("jxvgpu::Device::discover_host_json failed" + last_error_detail());
        }
        std::string result(raw);
        jxvgpu_string_free(raw);
        return result;
    }

    ~Device() {
        if (handle_ != nullptr) {
            jxvgpu_device_destroy(handle_);
        }
    }

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    Device(Device&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (handle_ != nullptr) {
                jxvgpu_device_destroy(handle_);
            }
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    JxVgpuDeviceInfoC info() const {
        JxVgpuDeviceInfoC out{};
        if (jxvgpu_device_get_info(handle_, &out) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Device::info failed" + last_error_detail());
        }
        return out;
    }

    Buffer allocate(size_t size_bytes) const {
        JxVgpuBufferHandle* raw = nullptr;
        if (jxvgpu_buffer_allocate(handle_, size_bytes, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Device::allocate failed" + last_error_detail());
        }
        return Buffer(raw);
    }

    CommandQueue create_command_queue() const {
        JxVgpuQueueHandle* raw = nullptr;
        if (jxvgpu_queue_create(handle_, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Device::create_command_queue failed" + last_error_detail());
        }
        return CommandQueue(raw);
    }

    Model load_gguf_model(const std::string& path_utf8, size_t max_context_len = 0) const {
        JxVgpuModelHandle* raw = nullptr;
        if (jxvgpu_model_load_gguf(handle_, path_utf8.c_str(), max_context_len, &raw) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::Device::load_gguf_model failed" + last_error_detail());
        }
        return Model(raw);
    }

private:
    explicit Device(JxVgpuDeviceHandle* raw) : handle_(raw) {}
    JxVgpuDeviceHandle* handle_ = nullptr;
};

} // namespace jxvgpu
