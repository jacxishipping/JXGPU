pub mod attention;
pub mod gguf;
pub mod inference;
pub mod model_memory;
mod packed_cache;
pub mod quantized_matmul;
pub mod silu;
pub mod speculative;
pub mod tokenizer;
pub mod transformer;

pub use attention::{
    apply_rope_inplace_f32, grouped_query_attention_f32, KvCache, KvCacheEvictionPolicy,
    KvCacheFormat, KvCachePool, RopeTable,
};
pub use gguf::{
    build_synthetic_gguf_v3, GgmlType, GgufBacking, GgufFile, GgufMetadataValue, GgufTensorInfo,
    MmapFile, SharedByteRegion, ValidatedModelSpec,
};
pub use inference::{
    validate_logits, BatchExecutionMetrics, BatchSequenceOutput, ContinuousBatchScheduler,
    GenerationConfig, GenerationResult, InferenceEngine, InferenceRequest, JxAiBackendAdapter,
    Sampler, StreamToken, TextGenerationResult,
};
pub use model_memory::{
    ModelMemoryBreakdown, ModelMemoryManager, TrackedActivationBuffer, TrackedKvBuffer,
    WeightMemoryGuard,
};
pub use quantized_matmul::{
    BlockQ4_0, BlockQ8_0, QuantizedWeightMatrix, WeightFormat, QK4_0, QK8_0, QK_K,
};
pub use silu::silu_mul_inplace;
pub use tokenizer::{ChatMessage, ChatTemplateFormat, GgufTokenizer, TokenizerKind};
pub use transformer::{
    InferenceScratch, TransformerConfig, TransformerLayerWeights, TransformerModel,
};
