#ifndef JXVGPU_SDK_C_H
#define JXVGPU_SDK_C_H

/*
 * JX-VGPU Stable C11 ABI — Ownership & Memory Rules (R6.4):
 * - All Rust panics are caught across the FFI boundary (JXVGPU_ERR_PANIC).
 * - Strings returned by `jxvgpu_discover_host_json()` MUST be freed exclusively with
 *   `jxvgpu_string_free()` (never C `free()`).
 * - The pointer returned by `jxvgpu_last_error()` is thread-local borrowed memory valid until
 *   the next JX-VGPU C ABI call on the same thread; callers MUST NOT free it.
 * - Opaque handles created by `jxvgpu_device_create_cpu`, `jxvgpu_buffer_allocate`,
 *   `jxvgpu_queue_create`, and `jxvgpu_model_load_gguf` MUST be released via
 *   `jxvgpu_device_destroy`, `jxvgpu_buffer_free`, `jxvgpu_queue_destroy`, and
 *   `jxvgpu_model_destroy` respectively. Passing NULL to any destroy/free helper is a safe no-op.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JXVGPU_OK 0
#define JXVGPU_ERR_INVALID_ARG 1
#define JXVGPU_ERR_RUNTIME 2
#define JXVGPU_ERR_PANIC 3

typedef struct JxVgpuDeviceHandle JxVgpuDeviceHandle;
typedef struct JxVgpuBufferHandle JxVgpuBufferHandle;
typedef struct JxVgpuQueueHandle JxVgpuQueueHandle;
typedef struct JxVgpuModelHandle JxVgpuModelHandle;

typedef struct JxVgpuGenerationConfigC {
    uint32_t max_new_tokens;
    float temperature;
    uint32_t top_k;
    float top_p;
    float repetition_penalty;
    uint32_t repetition_last_n;
    uint64_t seed;
    int32_t eos_token_id; /* < 0 uses model tokenizer default */
    uint8_t stop_on_eos;  /* 0 = false, non-zero = true */
} JxVgpuGenerationConfigC;

/* Return 0 to continue generating, non-zero to stop early (cooperative cancellation). */
typedef int32_t (*JxVgpuTokenCallback)(
    uint32_t token_id,
    const char* text_delta_utf8,
    size_t step_index,
    void* user_data
);

typedef struct JxVgpuVersionC {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} JxVgpuVersionC;

typedef struct JxVgpuDeviceInfoC {
    uint8_t is_physical_gpu;
    uint8_t cuda_compatible;
    uint32_t max_threads;
    uint64_t memory_budget_bytes;
    uint64_t active_memory_bytes;
} JxVgpuDeviceInfoC;

JxVgpuVersionC jxvgpu_sdk_version(void);
const char* jxvgpu_last_error(void);
char* jxvgpu_discover_host_json(void);
void jxvgpu_string_free(char* ptr);

int32_t jxvgpu_device_create_cpu(
    uint32_t max_threads,
    uint64_t memory_budget_bytes,
    JxVgpuDeviceHandle** out_device
);
void jxvgpu_device_destroy(JxVgpuDeviceHandle* device);
int32_t jxvgpu_device_get_info(
    const JxVgpuDeviceHandle* device,
    JxVgpuDeviceInfoC* out_info
);

int32_t jxvgpu_buffer_allocate(
    const JxVgpuDeviceHandle* device,
    size_t size_bytes,
    JxVgpuBufferHandle** out_buffer
);
void jxvgpu_buffer_free(JxVgpuBufferHandle* buffer);
int32_t jxvgpu_buffer_write_f32(
    const JxVgpuBufferHandle* buffer,
    const float* src,
    size_t count
);
int32_t jxvgpu_buffer_read_f32(
    const JxVgpuBufferHandle* buffer,
    float* dst,
    size_t count
);

int32_t jxvgpu_queue_create(
    const JxVgpuDeviceHandle* device,
    JxVgpuQueueHandle** out_queue
);
void jxvgpu_queue_destroy(JxVgpuQueueHandle* queue);
int32_t jxvgpu_queue_vec_add_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_vec_mul_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_relu_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* input,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_dot_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* out,
    size_t elements
);
int32_t jxvgpu_queue_matmul_f32(
    const JxVgpuQueueHandle* queue,
    const JxVgpuBufferHandle* a,
    const JxVgpuBufferHandle* b,
    const JxVgpuBufferHandle* c,
    size_t m,
    size_t k,
    size_t n
);
int32_t jxvgpu_queue_synchronize(const JxVgpuQueueHandle* queue);

/* --- AI Inference, Streaming & Continuous Batching C ABI (v0.2.0) --- */
JxVgpuGenerationConfigC jxvgpu_generation_config_default(void);
int32_t jxvgpu_model_load_gguf(
    const JxVgpuDeviceHandle* device,
    const char* path_utf8,
    size_t max_context_len,
    JxVgpuModelHandle** out_model
);
void jxvgpu_model_destroy(JxVgpuModelHandle* model);
char* jxvgpu_model_info_json(const JxVgpuModelHandle* model);
int32_t jxvgpu_model_generate_text_json(
    const JxVgpuModelHandle* model,
    const char* prompt_utf8,
    const JxVgpuGenerationConfigC* config,
    char** out_json
);
int32_t jxvgpu_model_generate_stream_json(
    const JxVgpuModelHandle* model,
    const char* prompt_utf8,
    const JxVgpuGenerationConfigC* config,
    JxVgpuTokenCallback callback,
    void* user_data,
    char** out_json
);
int32_t jxvgpu_model_generate_batch_json(
    const JxVgpuModelHandle* model,
    const char* const* prompts_utf8,
    size_t num_prompts,
    size_t max_batch_size,
    const JxVgpuGenerationConfigC* config,
    char** out_json
);

#ifdef __cplusplus
}
#endif

#endif /* JXVGPU_SDK_C_H */
