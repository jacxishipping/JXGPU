#pragma once

#include "../c/jxvgpu.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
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

    /// Writes the dot product of `a` and `b` into `out[0]`; `out` must hold at least one float.
    void dot_f32(const Buffer& a, const Buffer& b, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_dot_f32(handle_, a.raw(), b.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::dot_f32 failed" + last_error_detail());
        }
    }

    void softmax_f32(const Buffer& input, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_softmax_f32(handle_, input.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::softmax_f32 failed" + last_error_detail());
        }
    }

    void gelu_f32(const Buffer& input, const Buffer& out, size_t elements) const {
        if (jxvgpu_queue_gelu_f32(handle_, input.raw(), out.raw(), elements) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::gelu_f32 failed" + last_error_detail());
        }
    }

    void layer_norm_f32(
        const Buffer& input,
        const Buffer& weight,
        const Buffer& out,
        size_t elements,
        float eps = 1e-5f
    ) const {
        layer_norm_f32(input, weight, nullptr, out, elements, eps);
    }

    void layer_norm_f32(
        const Buffer& input,
        const Buffer& weight,
        const Buffer& bias,
        const Buffer& out,
        size_t elements,
        float eps = 1e-5f
    ) const {
        layer_norm_f32(input, weight, &bias, out, elements, eps);
    }

    void rms_norm_f32(
        const Buffer& input,
        const Buffer& weight,
        const Buffer& out,
        size_t elements,
        float eps = 1e-5f
    ) const {
        if (jxvgpu_queue_rms_norm_f32(handle_, input.raw(), weight.raw(), out.raw(), elements, eps) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::rms_norm_f32 failed" + last_error_detail());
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
    void layer_norm_f32(
        const Buffer& input,
        const Buffer& weight,
        const Buffer* bias,
        const Buffer& out,
        size_t elements,
        float eps
    ) const {
        const JxVgpuBufferHandle* raw_bias = bias != nullptr ? bias->raw() : nullptr;
        if (jxvgpu_queue_layer_norm_f32(handle_, input.raw(), weight.raw(), raw_bias, out.raw(), elements, eps) != JXVGPU_OK) {
            throw std::runtime_error("jxvgpu::CommandQueue::layer_norm_f32 failed" + last_error_detail());
        }
    }

    JxVgpuQueueHandle* handle_ = nullptr;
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

private:
    explicit Device(JxVgpuDeviceHandle* raw) : handle_(raw) {}
    JxVgpuDeviceHandle* handle_ = nullptr;
};

} // namespace jxvgpu
