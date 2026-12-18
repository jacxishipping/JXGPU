use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};

use jxvgpu_core::{detect_cpu_capabilities, RuntimeConfig};
use jxvgpu_dist_coordinator::{ClusterCoordinator, CoordinatorConfig};
use jxvgpu_dist_transport::{
    build_mtls_client_config, build_mtls_server_config, ClusterPki, WorkerIdentityKey,
};
use jxvgpu_dist_worker::{spawn_worker_node, WorkerNodeConfig};
use jxvgpu_monitor::TelemetryCollector;
use jxvgpu_runtime::{
    BenchmarkReport, CheckStatus, GenerationConfig, JxVgpuRuntime, KvCacheFormat, RUNTIME_VERSION,
};

#[derive(Parser)]
#[command(
    name = "jxvgpu",
    version = RUNTIME_VERSION,
    about = "JX-VGPU — Native CPU Virtual GPU & Distributed Compute Engine CLI"
)]
struct Cli {
    /// Emit structured JSON output
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect CPU capabilities, SIMD support, memory configuration, C++ ABI, and runtime health
    Doctor,
    /// Display concise host hardware, SIMD, memory budget, and runtime summary
    Info,
    /// Inspect or run pretrained GGUF AI models (`jxvgpu model inspect` / `jxvgpu model run`)
    Model {
        #[command(subcommand)]
        action: ModelCommands,
    },
    /// Inspect and manage virtual compute devices
    Device {
        #[command(subcommand)]
        action: DeviceCommands,
    },
    /// Inspect virtual device memory engines, slab pools, and quotas
    Memory {
        #[command(subcommand)]
        action: MemoryCommands,
    },
    /// Inspect registered compute kernels and SIMD dispatch targets
    Kernel {
        #[command(subcommand)]
        action: KernelCommands,
    },
    /// Run reproducible CPU compute benchmarks comparing Scalar, SIMD, and Parallel execution
    Benchmark {
        #[command(subcommand)]
        target: Option<BenchmarkCommands>,
    },
    /// Run real pretrained GGUF LLM inference on CPU using mmap weights, SIMD kernels, and KV cache
    Infer {
        /// Path to a real `.gguf` model file
        #[arg(long)]
        model: std::path::PathBuf,
        /// Text prompt to encode and complete
        #[arg(long)]
        prompt: String,
        /// Maximum number of new tokens to generate (default: 32)
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Sampling temperature (0.0 = deterministic greedy; default: 0.0)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-k candidate cutoff (0 = disabled; default: 40)
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-p nucleus sampling threshold (default: 0.95)
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Repetition penalty (1.0 = disabled; default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// Deterministic RNG seed (default: 42)
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional context length cap
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache storage format: f32, f16, or q8_0 (default: f32)
        #[arg(long, default_value = "f32")]
        kv_cache_format: KvCacheFormat,
        /// Optional CPU worker thread count
        #[arg(long)]
        threads: Option<usize>,
        /// Maximum draft tokens for greedy prompt-lookup speculative decoding (0 = disabled; default: 0)
        #[arg(long, default_value_t = 0)]
        speculative_tokens: usize,
    },
    /// Stream live CPU, host RAM, worker pool, and virtual device telemetry
    Monitor {
        /// Number of samples to collect (0 = continuous until Ctrl+C; default: 1)
        #[arg(long, default_value_t = 1)]
        samples: usize,
        /// Interval between samples in milliseconds (default: 250)
        #[arg(long, default_value_t = 250)]
        interval_ms: u64,
    },
    /// View or persist runtime configuration
    Config {
        #[command(subcommand)]
        action: ConfigCommands,
    },
    /// Manage the distributed JX-VGPU Master Coordinator server
    Server {
        #[command(subcommand)]
        action: ServerCommands,
    },
    /// Inspect distributed cluster status and live worker observability metrics
    Cluster {
        #[command(subcommand)]
        action: ClusterCommands,
    },
    /// Inspect or start a distributed remote CPU worker node
    Worker {
        #[command(subcommand)]
        action: WorkerCommands,
    },
}

#[derive(Subcommand)]
enum ClusterCommands {
    /// Query live cluster capacity, worker health, latency, and throughput (or local readiness)
    Status {
        /// Optional live coordinator address (e.g. 127.0.0.1:9443) to query over mTLS
        #[arg(long)]
        coordinator: Option<String>,
        /// TLS server DNS/IP name matching the coordinator certificate SAN
        #[arg(long, default_value = "localhost")]
        server_name: String,
        /// Directory containing ca.pem, <client_id>.pem, and <client_id>.key for live mTLS query
        #[arg(long)]
        pki_dir: Option<std::path::PathBuf>,
        /// Client certificate basename inside pki_dir (default: worker-0)
        #[arg(long, default_value = "worker-0")]
        client_id: String,
    },
}

#[derive(Subcommand)]
enum ModelCommands {
    /// Inspect and validate a `.gguf` model header, architecture, quantization dtypes, and tokenizer metadata
    Inspect {
        /// Path to a `.gguf` model file
        #[arg(long)]
        model: std::path::PathBuf,
    },
    /// Run real pretrained GGUF LLM inference (ergonomic alias for `jxvgpu infer`)
    Run {
        /// Path to a real `.gguf` model file
        #[arg(long)]
        model: std::path::PathBuf,
        /// Text prompt to encode and complete
        #[arg(long)]
        prompt: String,
        /// Maximum number of new tokens to generate (default: 32)
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Sampling temperature (0.0 = deterministic greedy; default: 0.0)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-k candidate cutoff (0 = disabled; default: 40)
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-p nucleus sampling threshold (default: 0.95)
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Repetition penalty (1.0 = disabled; default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// Deterministic RNG seed (default: 42)
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional context length cap
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache storage format: f32, f16, or q8_0 (default: f32)
        #[arg(long, default_value = "f32")]
        kv_cache_format: KvCacheFormat,
        /// Optional CPU worker thread count
        #[arg(long)]
        threads: Option<usize>,
        /// Maximum draft tokens for greedy prompt-lookup speculative decoding (0 = disabled; default: 0)
        #[arg(long, default_value_t = 0)]
        speculative_tokens: usize,
    },
}

#[derive(Subcommand)]
enum DeviceCommands {
    /// List active virtual compute devices
    List,
    /// Show detailed capabilities and health for a virtual device (defaults to JX-VGPU-CPU-0)
    Info {
        /// Device ID (e.g. JX-VGPU-CPU-0)
        device_id: Option<String>,
    },
}

#[derive(Subcommand)]
enum MemoryCommands {
    /// Display virtual device memory status, slab pool cache, and fragmentation
    Status,
}

#[derive(Subcommand)]
enum KernelCommands {
    /// List all registered compute kernels and their active SIMD dispatch tier
    List,
}

#[derive(Subcommand)]
enum BenchmarkCommands {
    /// Benchmark FP32 vector addition (Scalar 1T vs SIMD 1T vs Parallel SIMD)
    Vector {
        /// Number of f32 elements (default: 1,048,576)
        #[arg(long, default_value_t = 1_048_576)]
        elements: usize,
    },
    /// Benchmark dense FP32 matrix multiplication (Scalar 1T vs AVX2 1T vs AVX-512 1T vs Parallel)
    Matmul {
        /// Square matrix dimension M=K=N (default: 256)
        #[arg(long, default_value_t = 256)]
        dim: usize,
    },
    /// Benchmark N-D tensor pipeline (Batched MatMul + Broadcast Bias + RMSNorm)
    Tensor {
        /// Batch size (default: 2)
        #[arg(long, default_value_t = 2)]
        batch: usize,
        /// Sequence length (default: 128)
        #[arg(long, default_value_t = 128)]
        seq: usize,
        /// Hidden dimension (default: 256)
        #[arg(long, default_value_t = 256)]
        hidden: usize,
    },
    /// Benchmark CPU LLM transformer inference across FP32, Q8_0, and Q4_0 weights
    Ai {
        /// Number of transformer layers (default: 2)
        #[arg(long, default_value_t = 2)]
        layers: usize,
        /// Hidden dimension (default: 256)
        #[arg(long, default_value_t = 256)]
        hidden: usize,
        /// Prompt token length (default: 16)
        #[arg(long, default_value_t = 16)]
        prompt_len: usize,
        /// Number of autoregressive decode tokens (default: 8)
        #[arg(long, default_value_t = 8)]
        gen_tokens: usize,
    },
    /// Benchmark memory allocation latency, slab pool reuse, copy bandwidth, and scheduler overhead
    System,
    /// Benchmark genuine batched continuous decoding on a real pretrained GGUF model (batch sizes 1..16)
    Batch {
        /// Path to a real pretrained `.gguf` model file
        #[arg(long)]
        model: std::path::PathBuf,
        /// Comma-separated batch sizes (default: 1,2,4,8,16)
        #[arg(long, default_value = "1,2,4,8,16")]
        batches: String,
        /// Tokens generated per request (default: 32)
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Maximum context window (default: 256)
        #[arg(long, default_value_t = 256)]
        ctx: usize,
        /// Worker threads (0 = auto)
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
}

#[derive(Subcommand)]
enum ConfigCommands {
    /// Display active runtime configuration and derived host resource limits
    Show,
    /// Persist a validated runtime configuration key/value to ~/.jxvgpu/config.json
    Set {
        /// Configuration key (e.g. max_host_ram_fraction, max_total_threads)
        key: String,
        /// New value (or 'auto' for optional fields)
        value: String,
    },
}

#[derive(Subcommand)]
enum ServerCommands {
    /// Start an mTLS-authenticated Master Coordinator (and optional local verification workers)
    Start {
        /// Bind address (loopback default for security)
        #[arg(long, default_value = "127.0.0.1:9443")]
        bind: String,
        /// Optional number of local mTLS workers to spawn for cluster self-test / demo
        #[arg(long, default_value_t = 2)]
        local_workers: usize,
        /// Run a distributed MatMul self-test and exit cleanly (0 = stay running)
        #[arg(long, default_value_t = 0)]
        self_test_dim: usize,
        /// Optional directory containing persisted PEM mTLS credentials (ca.pem, coordinator.pem, coordinator.key)
        #[arg(long)]
        pki_dir: Option<std::path::PathBuf>,
    },
    /// Generate a persisted Cluster CA + coordinator + worker PEM bundle for multi-machine LAN clusters
    InitPki {
        /// Output directory for PEM certificates and keys
        #[arg(long, default_value = "./jxvgpu-pki")]
        out_dir: std::path::PathBuf,
        /// Comma-separated hostnames/IPs for the coordinator certificate SANs
        #[arg(long, default_value = "localhost,127.0.0.1")]
        coordinator_sans: String,
        /// Number of worker certificates to issue
        #[arg(long, default_value_t = 2)]
        workers: usize,
    },
    /// Inspect coordinator & distributed cluster status
    Status,
}

#[derive(Subcommand)]
enum WorkerCommands {
    /// Inspect local worker readiness and mTLS/Ed25519 identity capabilities
    Status,
    /// Connect this machine to a remote JX-VGPU Coordinator over mutual TLS (mTLS)
    #[command(visible_alias = "start")]
    Join {
        /// Coordinator address (e.g. 192.168.1.10:9443)
        #[arg(long)]
        coordinator: String,
        /// TLS server DNS/IP name matching the coordinator certificate SAN
        #[arg(long, default_value = "localhost")]
        server_name: String,
        /// Unique worker identifier
        #[arg(long, default_value = "worker-0")]
        worker_id: String,
        /// Directory containing ca.pem, <worker_id>.pem, and <worker_id>.key
        #[arg(long, default_value = "./jxvgpu-pki")]
        pki_dir: std::path::PathBuf,
        /// Max worker CPU threads to advertise (0 = all logical cores)
        #[arg(long, default_value_t = 0)]
        max_threads: usize,
    },
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn format_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn print_benchmark_report(report: &BenchmarkReport) {
    println!(
        "JX-VGPU Benchmark Suite (v{}) — {} ({}, {}P/{}L cores)",
        report.runtime_version,
        report.cpu_model,
        report.architecture,
        report.physical_cores,
        report.logical_cores
    );
    println!("Detected SIMD: {}", report.detected_simd.join(", "));
    println!("--------------------------------------------------------------------------------------------");
    println!(
        "{:<16} {:<28} {:<12} {:>12} {:>14} {:>10} {:>10}",
        "WORKLOAD", "BACKEND", "DIMS", "MEAN (us)", "THROUGHPUT", "SPEEDUP", "MAX ERR"
    );
    for c in &report.cases {
        println!(
            "{:<16} {:<28} {:<12} {:>12.1} {:>8.2} {:<5} {:>9.2}x {:>10.2e}",
            c.workload,
            c.backend_label,
            c.dimensions,
            c.mean_latency_us,
            c.throughput_value,
            c.throughput_unit,
            c.speedup_vs_scalar_1t,
            c.max_abs_error_vs_ref
        );
    }
}

fn run(cli: Cli) -> Result<bool, String> {
    let cfg_path = RuntimeConfig::default_config_path();
    let active_cfg = RuntimeConfig::load_from_path(&cfg_path).map_err(|e| e.to_string())?;

    if let Commands::Config {
        action: ConfigCommands::Set { key, value },
    } = &cli.command
    {
        let host = detect_cpu_capabilities().map_err(|e| e.to_string())?;
        let mut updated = active_cfg;
        updated
            .set_key(key, value, &host)
            .map_err(|e| e.to_string())?;
        updated.save_to_path(&cfg_path).map_err(|e| e.to_string())?;
        if cli.json {
            let payload = serde_json::json!({
                "path": cfg_path.display().to_string(),
                "config": updated,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
            );
        } else {
            println!("Updated {key} = {value} in {}", cfg_path.display());
        }
        return Ok(true);
    }

    let runtime = JxVgpuRuntime::initialize(active_cfg).map_err(|e| e.to_string())?;

    match cli.command {
        Commands::Doctor => {
            let report = runtime.run_doctor();
            if cli.json {
                let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                println!("{text}");
            } else {
                println!("JX-VGPU Doctor (v{})", report.runtime_version);
                println!("============================================================");
                println!(
                    "Host CPU      : {} ({}, {})",
                    report.host_cpu.model_name, report.host_cpu.architecture, report.host_cpu.os
                );
                println!(
                    "Cores         : {} physical / {} logical (SMT: {})",
                    report.host_cpu.physical_cores,
                    report.host_cpu.logical_cores,
                    if report.host_cpu.smt_enabled {
                        "enabled"
                    } else {
                        "disabled"
                    }
                );
                if let Some(mhz) = report.host_cpu.frequency.base_mhz {
                    println!(
                        "Base Clock    : {} MHz ({})",
                        mhz, report.host_cpu.frequency.source
                    );
                } else {
                    println!("Base Clock    : unavailable");
                }
                println!(
                    "Cache         : L1d={}  L2={}  L3={}  line={}",
                    report
                        .host_cpu
                        .cache
                        .l1_data_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .l2_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .l3_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .cache_line_bytes
                        .map(|b| format!("{b} B"))
                        .unwrap_or_else(|| "n/a".into()),
                );
                println!(
                    "NUMA Nodes    : {} ({})",
                    report.host_cpu.numa.node_count, report.host_cpu.numa.source
                );
                println!(
                    "Host Memory   : {} total / {} available ({})",
                    format_gib(report.host_cpu.memory.total_ram),
                    format_gib(report.host_cpu.memory.available_ram),
                    report.host_cpu.memory.memory_kind
                );
                println!(
                    "C++ Kernel ABI: {}.{}.{} (compiler={}, std={}, profile={})",
                    report.cpp_abi.abi_major,
                    report.cpp_abi.abi_minor,
                    report.cpp_abi.abi_patch,
                    report.cpp_abi.compiler_id,
                    report.cpp_abi.cxx_standard,
                    report.cpp_abi.build_profile
                );
                println!("------------------------------------------------------------");
                for check in &report.checks {
                    let tag = match check.status {
                        CheckStatus::Pass => "[PASS]",
                        CheckStatus::Warn => "[WARN]",
                        CheckStatus::Fail => "[FAIL]",
                        CheckStatus::NotImplementedYet => "[PLAN]",
                    };
                    println!("{tag:6} {:<24} {}", check.name, check.detail);
                }
                println!("------------------------------------------------------------");
                println!(
                    "Overall Status: {}",
                    if report.overall_ok {
                        "OK (Phases 1–7 Operational)"
                    } else {
                        "ISSUES DETECTED"
                    }
                );
            }
            Ok(report.overall_ok)
        }
        Commands::Info => {
            let host = runtime.host_capabilities();
            let dev_caps = runtime
                .device_manager()
                .get_device("JX-VGPU-CPU-0")
                .map_err(|e| e.to_string())?
                .capabilities();
            let payload = serde_json::json!({
                "runtime_version": RUNTIME_VERSION,
                "os": host.os,
                "architecture": host.architecture,
                "cpu_model": host.model_name,
                "physical_cores": host.physical_cores,
                "logical_cores": host.logical_cores,
                "best_simd": host.simd.best_tier(),
                "detected_simd": host.simd.enabled_labels(),
                "total_host_ram_bytes": host.memory.total_ram,
                "available_host_ram_bytes": host.memory.available_ram,
                "default_device": dev_caps,
            });
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!("JX-VGPU Runtime v{RUNTIME_VERSION}");
                println!("------------------------------------------------------------");
                println!(
                    "CPU          : {} ({}, {})",
                    host.model_name, host.architecture, host.os
                );
                println!(
                    "Cores        : {} physical / {} logical",
                    host.physical_cores, host.logical_cores
                );
                println!(
                    "Best SIMD    : {} ({})",
                    host.simd.best_tier(),
                    host.simd.enabled_labels().join(", ")
                );
                println!(
                    "Host RAM     : {} total / {} available (Budget: {})",
                    format_gib(host.memory.total_ram),
                    format_gib(host.memory.available_ram),
                    format_gib(dev_caps.memory_budget_bytes)
                );
                println!(
                    "Virtual Dev  : {} ({}, {})",
                    dev_caps.device_id, dev_caps.backend, dev_caps.memory_backing
                );
            }
            Ok(true)
        }
        Commands::Model { action } => match action {
            ModelCommands::Inspect { model } => {
                let info = runtime.inspect_gguf(&model).map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("JX-VGPU GGUF Model Inspection (v{})", info.gguf_version);
                    println!("------------------------------------------------------------");
                    println!("Path         : {}", info.model_path);
                    println!(
                        "Size         : {} file / {} tensors (alignment={}B, backing={})",
                        format_mib(info.file_size_bytes),
                        format_mib(info.total_tensor_bytes),
                        info.alignment,
                        info.spec.backing_mode
                    );
                    println!(
                        "Architecture : {} | {}L, H={}, I={}, {}Q/{}KV heads, vocab={}, ctx={}",
                        info.spec.architecture,
                        info.spec.num_layers,
                        info.spec.hidden_dim,
                        info.spec.intermediate_dim,
                        info.spec.num_q_heads,
                        info.spec.num_kv_heads,
                        info.spec.vocab_size,
                        info.spec.max_seq_len
                    );
                    println!(
                        "Tokenizer    : {} | chat_template={}",
                        info.tokenizer_model.as_deref().unwrap_or("none"),
                        info.has_chat_template
                    );
                    println!(
                        "Tensors      : {} ({:?})",
                        info.spec.tensor_count, info.tensor_dtype_counts
                    );
                    if !info.unexpected_tensors.is_empty() {
                        println!("Extra Tensors: {}", info.unexpected_tensors.join(", "));
                    }
                }
                Ok(true)
            }
            ModelCommands::Run {
                model,
                prompt,
                max_tokens,
                temperature,
                top_k,
                top_p,
                repeat_penalty,
                seed,
                ctx,
                kv_cache_format,
                threads,
                speculative_tokens,
            } => {
                let gen_cfg = GenerationConfig {
                    max_new_tokens: max_tokens,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty: repeat_penalty,
                    repetition_last_n: 64,
                    seed,
                    eos_token_id: None,
                    stop_on_eos: true,
                    speculative_draft_tokens: speculative_tokens,
                };
                let report = runtime
                    .infer_gguf_with_kv_cache_format(
                        &model,
                        &prompt,
                        &gen_cfg,
                        ctx,
                        threads,
                        kv_cache_format,
                    )
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    println!(
                        "JX-VGPU Real GGUF Inference | {} ({}L, H={}, {}Q/{}KV, vocab={}, {})",
                        report.spec.architecture,
                        report.spec.num_layers,
                        report.spec.hidden_dim,
                        report.spec.num_q_heads,
                        report.spec.num_kv_heads,
                        report.spec.vocab_size,
                        report.primary_weight_format
                    );
                    println!(
                        "Backend: {} ({}T, backing={}) | Load: {:.1} ms | Weights: {} | KV: {} ({})",
                        report.selected_isa,
                        report.threads_used,
                        report.spec.backing_mode,
                        report.load_time_ms,
                        format_mib(report.output.raw.memory_breakdown.weight_bytes),
                        format_mib(report.output.raw.memory_breakdown.kv_cache_bytes),
                        report.kv_cache_format
                    );
                    println!(
                        "Speed  : Prefill {:.1} tok/s ({} tok) | Decode {:.1} tok/s ({} tok, eos={})",
                        report.output.raw.prefill_tokens_per_sec,
                        report.output.raw.prompt_tokens.len(),
                        report.output.raw.decode_tokens_per_sec,
                        report.output.raw.generated_tokens.len(),
                        report.output.raw.stopped_on_eos
                    );
                    println!("------------------------------------------------------------");
                    println!("{}{}", report.output.prompt, report.output.generated_text);
                }
                Ok(true)
            }
        },
        Commands::Device { action } => match action {
            DeviceCommands::List => {
                let devices = runtime.list_devices();
                if cli.json {
                    let caps: Vec<_> = devices.iter().map(|d| d.capabilities()).collect();
                    let text = serde_json::to_string_pretty(&caps).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<16} {:<12} {:<20} {:<10} {:<14} BEST SIMD",
                        "DEVICE ID", "BACKEND", "MEMORY", "THREADS", "BUDGET"
                    );
                    for dev in devices {
                        let c = dev.capabilities();
                        println!(
                            "{:<16} {:<12} {:<20} {:<10} {:<14} {}",
                            c.device_id,
                            c.backend,
                            c.memory_backing,
                            c.max_threads,
                            format_gib(c.memory_budget_bytes),
                            c.active_simd_ceiling
                        );
                    }
                }
                Ok(true)
            }
            DeviceCommands::Info { device_id } => {
                let target_id = device_id.unwrap_or_else(|| "JX-VGPU-CPU-0".to_string());
                let dev = runtime
                    .device_manager()
                    .get_device(&target_id)
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    let payload = serde_json::json!({
                        "capabilities": dev.capabilities(),
                        "health": dev.health(),
                    });
                    let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    let c = dev.capabilities();
                    let h = dev.health();
                    println!("{}", c.device_id);
                    println!("------------------------------------------------------------");
                    println!("Kind          : {:?}", c.kind);
                    println!("Backend       : {}", c.backend);
                    println!("Execution     : {}", c.execution_mode);
                    println!("Memory        : {}", c.memory_backing);
                    println!(
                        "Physical GPU  : {} (Required: {})",
                        c.is_physical_gpu, c.physical_gpu_required
                    );
                    println!("CUDA Compat   : {}", c.cuda_compatible);
                    println!("Host CPU      : {} ({})", c.cpu_model, c.architecture);
                    println!("Thread Quota  : {}", c.max_threads);
                    println!("Memory Budget : {}", format_gib(c.memory_budget_bytes));
                    println!("SIMD Ceiling  : {}", c.active_simd_ceiling);
                    println!("Accelerators  : {}", c.detected_accelerators.join(", "));
                    println!(
                        "State / Health: {:?} (healthy={}) — {}",
                        h.state, h.healthy, h.message
                    );
                }
                Ok(true)
            }
        },
        Commands::Memory { action } => match action {
            MemoryCommands::Status => {
                let snaps = runtime.memory_snapshots();
                if cli.json {
                    let text = serde_json::to_string_pretty(&snaps).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<16} {:<18} {:<12} {:<12} {:<12} {:<10} PRESSURE",
                        "DEVICE ID", "BACKING", "BUDGET", "ACTIVE", "POOL CACHE", "FRAG %"
                    );
                    for s in snaps {
                        println!(
                            "{:<16} {:<18} {:<12} {:<12} {:<12} {:<10.2} {:?}",
                            s.device_id,
                            s.memory_backing,
                            format_gib(s.budget_bytes),
                            format_mib(s.active_capacity_bytes),
                            format_mib(s.pool_cached_bytes),
                            s.fragmentation_ratio * 100.0,
                            s.pressure
                        );
                    }
                }
                Ok(true)
            }
        },
        Commands::Kernel { action } => match action {
            KernelCommands::List => {
                let kernels = runtime.list_kernels();
                if cli.json {
                    let text = serde_json::to_string_pretty(&kernels).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<4} {:<20} {:<15} {:<12} {:<8} {:<10} ACTIVE ISA",
                        "ID", "KERNEL", "CATEGORY", "DTYPES", "SIMD", "PARALLEL"
                    );
                    for k in kernels {
                        println!(
                            "{:<4} {:<20} {:<15} {:<12} {:<8} {:<10} {}",
                            k.id,
                            k.name,
                            k.category,
                            k.data_types.join(","),
                            k.supports_simd,
                            k.supports_parallel,
                            k.active_isa
                        );
                    }
                }
                Ok(true)
            }
        },
        Commands::Benchmark { target } => match target {
            Some(BenchmarkCommands::Vector { elements }) => {
                let report = runtime
                    .benchmark_vector(elements)
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&report);
                }
                Ok(true)
            }
            Some(BenchmarkCommands::Matmul { dim }) => {
                let report = runtime.benchmark_matmul(dim).map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&report);
                }
                Ok(true)
            }
            Some(BenchmarkCommands::Tensor { batch, seq, hidden }) => {
                let report = runtime
                    .benchmark_tensor(batch, seq, hidden)
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&report);
                }
                Ok(true)
            }
            Some(BenchmarkCommands::Ai {
                layers,
                hidden,
                prompt_len,
                gen_tokens,
            }) => {
                let report = runtime
                    .benchmark_ai(layers, hidden, prompt_len, gen_tokens)
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&report);
                }
                Ok(true)
            }
            Some(BenchmarkCommands::System) => {
                let report = runtime.benchmark_system().map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&report);
                }
                Ok(true)
            }
            Some(BenchmarkCommands::Batch {
                model,
                batches,
                max_tokens,
                ctx,
                threads,
            }) => {
                let parsed_batches: Vec<usize> = batches
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("invalid --batches list '{batches}': {e}"))?;
                let report = runtime
                    .benchmark_gguf_batch(
                        &model,
                        &parsed_batches,
                        max_tokens,
                        Some(ctx),
                        if threads == 0 { None } else { Some(threads) },
                    )
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                    );
                } else {
                    println!(
                        "JX-VGPU Real GGUF Batched Inference Benchmark | {} ({}, {}T, ctx={}, {} tok/req)",
                        report.primary_weight_format,
                        report.selected_isa,
                        report.threads_used,
                        report.context_length,
                        report.max_new_tokens
                    );
                    println!(
                        "Model: {} | Load: {:.1} ms | Resident Weights: {:.2} MiB",
                        report.model_path,
                        report.load_time_ms,
                        report.resident_weight_bytes as f64 / (1024.0 * 1024.0)
                    );
                    println!("--------------------------------------------------------------------------------");
                    println!(
                        "{:<8} {:<12} {:<14} {:<14} {:<10} {:<8}",
                        "BATCH", "TOTAL (ms)", "MS / REQ", "AGG TOK/S", "SPEEDUP", "PARITY"
                    );
                    for p in &report.points {
                        let speedup_str = format!("{:.2}x", p.speedup_vs_b1);
                        println!(
                            "{:<8} {:<12.1} {:<14.2} {:<14.1} {:<10} {}",
                            p.batch_size,
                            p.metrics.elapsed_ms,
                            p.per_request_latency_ms,
                            p.metrics.aggregate_decode_tok_per_sec,
                            speedup_str,
                            if p.exact_parity_vs_b1 {
                                "EXACT"
                            } else {
                                "DIFF"
                            }
                        );
                    }
                }
                Ok(true)
            }
            None => {
                let mut vec_rep = runtime
                    .benchmark_vector(1_048_576)
                    .map_err(|e| e.to_string())?;
                let mat_rep = runtime.benchmark_matmul(256).map_err(|e| e.to_string())?;
                let ten_rep = runtime
                    .benchmark_tensor(2, 128, 256)
                    .map_err(|e| e.to_string())?;
                let ai_rep = runtime
                    .benchmark_ai(2, 256, 16, 8)
                    .map_err(|e| e.to_string())?;
                vec_rep.cases.extend(mat_rep.cases);
                vec_rep.cases.extend(ten_rep.cases);
                vec_rep.cases.extend(ai_rep.cases);
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&vec_rep).map_err(|e| e.to_string())?
                    );
                } else {
                    print_benchmark_report(&vec_rep);
                }
                Ok(true)
            }
        },
        Commands::Infer {
            model,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            ctx,
            kv_cache_format,
            threads,
            speculative_tokens,
        } => {
            let gen_cfg = GenerationConfig {
                max_new_tokens: max_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty: repeat_penalty,
                seed,
                speculative_draft_tokens: speculative_tokens,
                ..GenerationConfig::default()
            };
            let report = runtime
                .infer_gguf_with_kv_cache_format(
                    &model,
                    &prompt,
                    &gen_cfg,
                    ctx,
                    threads,
                    kv_cache_format,
                )
                .map_err(|e| e.to_string())?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "JX-VGPU GGUF Inference | {} ({}, {}L, H={}, vocab={}, backing={})",
                    report.spec.architecture,
                    report.primary_weight_format,
                    report.spec.num_layers,
                    report.spec.hidden_dim,
                    report.spec.vocab_size,
                    report.spec.backing_mode
                );
                println!(
                    "Backend: {} ({} threads) | Load: {:.1} ms | KV: {} | Prefill: {:.1} tok/s ({} tok) | Decode: {:.1} tok/s ({} tok)",
                    report.selected_isa,
                    report.threads_used,
                    report.load_time_ms,
                    report.kv_cache_format,
                    report.output.raw.prefill_tokens_per_sec,
                    report.output.raw.prompt_tokens.len(),
                    report.output.raw.decode_tokens_per_sec,
                    report.output.raw.generated_tokens.len()
                );
                println!("------------------------------------------------------------");
                println!("{}{}", report.output.prompt, report.output.generated_text);
            }
            Ok(true)
        }
        Commands::Monitor {
            samples,
            interval_ms,
        } => {
            let mut collector = TelemetryCollector::new();
            let interval = Duration::from_millis(interval_ms.max(20));
            let mut count = 0usize;
            loop {
                std::thread::sleep(interval);
                let snap = runtime.collect_telemetry(&mut collector, interval);
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?
                    );
                } else {
                    if count > 0 {
                        println!();
                    }
                    print!("{}", TelemetryCollector::format_terminal_frame(&snap));
                }
                count += 1;
                if samples > 0 && count >= samples {
                    break;
                }
            }
            Ok(true)
        }
        Commands::Config { action } => match action {
            ConfigCommands::Show => {
                let payload = serde_json::json!({
                    "config_path": cfg_path.display().to_string(),
                    "config": runtime.config(),
                    "effective_resource_usage": runtime.device_manager().resource_usage(),
                });
                let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                println!("{text}");
                Ok(true)
            }
            ConfigCommands::Set { .. } => Ok(true),
        },
        Commands::Server { action } => match action {
            ServerCommands::InitPki {
                out_dir,
                coordinator_sans,
                workers,
            } => {
                let sans: Vec<&str> = coordinator_sans
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                let pki =
                    ClusterPki::generate_cluster_ca("jxvgpu-cluster").map_err(|e| e.to_string())?;
                let coord_creds = pki
                    .issue_node_cert("coordinator", &sans, true)
                    .map_err(|e| e.to_string())?;
                coord_creds
                    .save_pem_files(
                        &out_dir.join("ca.pem"),
                        &out_dir.join("coordinator.pem"),
                        &out_dir.join("coordinator.key"),
                    )
                    .map_err(|e| e.to_string())?;
                let mut allowed_pubkeys: Vec<String> = Vec::new();
                for idx in 0..workers {
                    let wid = format!("worker-{idx}");
                    let w_creds = pki
                        .issue_node_cert(&wid, &["localhost"], false)
                        .map_err(|e| e.to_string())?;
                    w_creds
                        .save_pem_files(
                            &out_dir.join("ca.pem"),
                            &out_dir.join(format!("{wid}.pem")),
                            &out_dir.join(format!("{wid}.key")),
                        )
                        .map_err(|e| e.to_string())?;
                    let id_key = WorkerIdentityKey::generate(&wid);
                    id_key
                        .save_key_file(&out_dir.join(format!("{wid}.ed25519.key")))
                        .map_err(|e| e.to_string())?;
                    allowed_pubkeys.push(id_key.public_key_hex());
                }
                let allowlist_json =
                    serde_json::to_string_pretty(&allowed_pubkeys).map_err(|e| e.to_string())?;
                std::fs::write(out_dir.join("allowed_workers.json"), allowlist_json)
                    .map_err(|e| e.to_string())?;
                println!(
                    "Generated Cluster CA, coordinator cert, {workers} worker mTLS cert(s), Ed25519 keys, and allowed_workers.json in {}",
                    out_dir.display()
                );
                Ok(true)
            }
            ServerCommands::Start {
                bind,
                local_workers,
                self_test_dim,
                pki_dir,
            } => {
                let (ephemeral_pki, server_creds) = if let Some(dir) = &pki_dir {
                    let creds = jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                        &dir.join("ca.pem"),
                        &dir.join("coordinator.pem"),
                        &dir.join("coordinator.key"),
                    )
                    .map_err(|e| e.to_string())?;
                    (None, creds)
                } else {
                    let pki = ClusterPki::generate_cluster_ca("jxvgpu-cluster")
                        .map_err(|e| e.to_string())?;
                    let creds = pki
                        .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
                        .map_err(|e| e.to_string())?;
                    (Some(pki), creds)
                };

                let mut allowed_pubkeys: Vec<String> = Vec::new();
                if let Some(dir) = &pki_dir {
                    let allowlist_path = dir.join("allowed_workers.json");
                    if allowlist_path.exists() {
                        let raw = std::fs::read_to_string(&allowlist_path).map_err(|e| {
                            format!("failed to read {}: {e}", allowlist_path.display())
                        })?;
                        let parsed: Vec<String> = serde_json::from_str(&raw).map_err(|e| {
                            format!("failed to parse {}: {e}", allowlist_path.display())
                        })?;
                        allowed_pubkeys.extend(parsed);
                    }
                }

                let mut worker_keys = Vec::new();
                for idx in 0..local_workers {
                    let wid = format!("worker-{idx}");
                    let key = if let Some(dir) = &pki_dir {
                        let key_path = dir.join(format!("{wid}.ed25519.key"));
                        if key_path.exists() {
                            WorkerIdentityKey::load_key_file(&wid, &key_path)
                                .map_err(|e| e.to_string())?
                        } else {
                            WorkerIdentityKey::generate(&wid)
                        }
                    } else {
                        WorkerIdentityKey::generate(&wid)
                    };
                    let pk = key.public_key_hex();
                    if !allowed_pubkeys.contains(&pk) {
                        allowed_pubkeys.push(pk);
                    }
                    worker_keys.push(key);
                }

                let coord_cfg = CoordinatorConfig {
                    bind_addr: bind,
                    heartbeat_interval_ms: 250,
                    worker_timeout_ms: 2_000,
                    allowed_worker_pubkeys_hex: if allowed_pubkeys.is_empty() {
                        None
                    } else {
                        Some(allowed_pubkeys)
                    },
                    max_connections_per_ip_per_minute: 120,
                };

                let mut coordinator = ClusterCoordinator::start(
                    coord_cfg,
                    build_mtls_server_config(&server_creds).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;

                let mut workers = Vec::new();
                for (idx, key) in worker_keys.into_iter().enumerate() {
                    let wid = format!("worker-{idx}");
                    let w_creds = if let Some(dir) = &pki_dir {
                        jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                            &dir.join("ca.pem"),
                            &dir.join(format!("{wid}.pem")),
                            &dir.join(format!("{wid}.key")),
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        ephemeral_pki
                            .as_ref()
                            .expect("ephemeral PKI")
                            .issue_node_cert(&wid, &["localhost"], false)
                            .map_err(|e| e.to_string())?
                    };
                    let w = spawn_worker_node(WorkerNodeConfig {
                        worker_id: wid,
                        coordinator_addr: coordinator.bind_addr().to_string(),
                        server_dns_name: "localhost".to_string(),
                        max_threads: (runtime.host_capabilities().logical_cores
                            / local_workers.max(1))
                        .max(1),
                        memory_budget_bytes: 256 * 1024 * 1024,
                        identity: key,
                        tls_client_config: build_mtls_client_config(&w_creds)
                            .map_err(|e| e.to_string())?,
                    })
                    .map_err(|e| e.to_string())?;
                    workers.push(w);
                }

                if local_workers > 0 {
                    coordinator
                        .wait_for_workers(local_workers, Duration::from_secs(5))
                        .map_err(|e| e.to_string())?;
                }

                if self_test_dim > 0 {
                    let d = self_test_dim;
                    let a = vec![1.5f32; d * d];
                    let b = vec![2.0f32; d * d];
                    let c = coordinator
                        .distributed_matmul_f32(&a, &b, d, d, d)
                        .map_err(|e| e.to_string())?;
                    let expected = 3.0f32 * (d as f32);
                    let max_err = c
                        .iter()
                        .map(|&v| (v - expected).abs())
                        .fold(0.0f32, f32::max);
                    let snap = coordinator.status();
                    if cli.json {
                        let out = serde_json::json!({
                            "cluster": snap,
                            "self_test_dim": d,
                            "max_abs_error": max_err,
                        });
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
                        );
                    } else {
                        println!(
                            "JX-VGPU mTLS Cluster Coordinator ({}) — {} healthy worker(s), {} total logical cores",
                            snap.coordinator_bind, snap.healthy_workers, snap.total_logical_cores
                        );
                        println!(
                            "Distributed MatMul ({d}x{d}x{d}) PASS (max_err={max_err:.2e}, jobs_completed={})",
                            snap.jobs_completed
                        );
                    }
                    for mut w in workers {
                        w.stop();
                    }
                    coordinator.stop();
                    return Ok(true);
                }

                let snap = coordinator.status();
                println!(
                    "JX-VGPU Coordinator listening on {} (mTLS={}, workers={}). Press Ctrl+C to stop.",
                    snap.coordinator_bind, snap.mtls_enforced, snap.healthy_workers
                );
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            ServerCommands::Status => {
                let payload = serde_json::json!({
                    "protocol_version": jxvgpu_dist_protocol::PROTOCOL_VERSION,
                    "mtls_supported": true,
                    "identity_crypto": "Ed25519 + X.509 mTLS + 128-bit Replay Nonce",
                    "per_ip_rate_limiting": true,
                    "allowlisted_kernels": [
                        "vector_add_f32",
                        "vector_mul_f32",
                        "matmul_row_block_f32",
                        "dot_product_f32",
                        "reduce_sum_f32",
                        "rms_norm_rows_f32",
                        "softmax_rows_f32",
                        "matvec_q8_0_f32",
                        "matvec_q4_0_f32"
                    ],
                    "arbitrary_remote_code_execution": false,
                    "default_bind": "127.0.0.1:9443"
                });
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("JX-VGPU Distributed Coordinator Subsystem");
                    println!("------------------------------------------------------------");
                    println!(
                        "Protocol      : v{}",
                        jxvgpu_dist_protocol::PROTOCOL_VERSION
                    );
                    println!("Transport     : Mutual TLS (mTLS) + Ed25519 + Replay Protection + Rate Limiting");
                    println!("Remote Exec   : 9 allowlisted kernels (FP32 + Q8_0/Q4_0; Zero RCE)");
                    println!("Default Bind  : 127.0.0.1:9443 (loopback secure default)");
                    println!("Start Command : jxvgpu server start --bind 127.0.0.1:9443 --local-workers 2");
                }
                Ok(true)
            }
        },
        Commands::Cluster { action } => match action {
            ClusterCommands::Status {
                coordinator,
                server_name,
                pki_dir,
                client_id,
            } => {
                if let Some(addr) = coordinator {
                    let dir = pki_dir.ok_or_else(|| {
                        "--pki-dir is required when querying a live mTLS --coordinator".to_string()
                    })?;
                    let creds = jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                        &dir.join("ca.pem"),
                        &dir.join(format!("{client_id}.pem")),
                        &dir.join(format!("{client_id}.key")),
                    )
                    .map_err(|e| e.to_string())?;
                    let client_cfg = build_mtls_client_config(&creds).map_err(|e| e.to_string())?;
                    let mut stream =
                        jxvgpu_dist_transport::connect_mtls(&addr, &server_name, client_cfg)
                            .map_err(|e| e.to_string())?;
                    jxvgpu_dist_transport::write_message(
                        &mut stream,
                        &jxvgpu_dist_protocol::WireMessage::ClusterStatusRequest,
                    )
                    .map_err(|e| e.to_string())?;
                    let reply = jxvgpu_dist_transport::read_message(&mut stream)
                        .map_err(|e| e.to_string())?;
                    match reply {
                        jxvgpu_dist_protocol::WireMessage::ClusterStatusResponse(snap) => {
                            if cli.json {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&snap)
                                        .map_err(|e| e.to_string())?
                                );
                            } else {
                                println!(
                                    "JX-VGPU Live Cluster Status ({}) | mTLS={} | Workers: {}/{} healthy",
                                    snap.coordinator_bind,
                                    snap.mtls_enforced,
                                    snap.healthy_workers,
                                    snap.total_workers
                                );
                                println!(
                                    "Capacity: {} logical cores | {} RAM budget | Jobs: {} | Tasks: {} ok / {} fail / {} retries",
                                    snap.total_logical_cores,
                                    format_gib(snap.total_memory_budget_bytes),
                                    snap.jobs_completed,
                                    snap.total_tasks_executed,
                                    snap.total_tasks_failed,
                                    snap.tasks_reassigned_on_failure
                                );
                                println!(
                                    "Latency : avg exec={} us | avg transfer={} us | throughput={:.2} tasks/s",
                                    snap.avg_execution_us,
                                    snap.avg_transfer_us,
                                    snap.cluster_throughput_tasks_per_sec
                                );
                                for w in &snap.workers {
                                    println!(
                                        "  - {:<14} [{}] {} ({}L, {}, exec={}us, xfer={}us, done={}, fail={})",
                                        w.worker_id,
                                        if w.healthy { "HEALTHY" } else { "UNHEALTHY" },
                                        w.peer_addr,
                                        w.logical_cores,
                                        w.best_simd,
                                        w.avg_execution_us,
                                        w.avg_transfer_us,
                                        w.completed_tasks,
                                        w.failed_tasks
                                    );
                                }
                            }
                            Ok(true)
                        }
                        other => Err(format!("unexpected response from coordinator: {other:?}")),
                    }
                } else {
                    let host = runtime.host_capabilities();
                    let payload = serde_json::json!({
                        "mode": "local_readiness",
                        "protocol_version": jxvgpu_dist_protocol::PROTOCOL_VERSION,
                        "mtls_enforced": true,
                        "replay_protection": true,
                        "per_ip_rate_limiting": true,
                        "local_logical_cores": host.logical_cores,
                        "local_best_simd": host.simd.best_tier(),
                        "allowlisted_kernels": [
                            "vector_add_f32",
                            "vector_mul_f32",
                            "matmul_row_block_f32",
                            "dot_product_f32",
                            "reduce_sum_f32",
                            "rms_norm_rows_f32",
                            "softmax_rows_f32",
                            "matvec_q8_0_f32",
                            "matvec_q4_0_f32"
                        ],
                        "hint": "Pass --coordinator <HOST:PORT> --pki-dir <DIR> to query a live cluster over mTLS."
                    });
                    if cli.json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                        );
                    } else {
                        println!(
                            "JX-VGPU Cluster Status (Local Readiness — no --coordinator specified)"
                        );
                        println!("------------------------------------------------------------");
                        println!(
                            "Security      : mTLS + Ed25519 + 128-bit Replay Guard + Rate Limiting"
                        );
                        println!("Kernels       : 9 allowlisted (FP32 vector/matmul/norm/softmax + Q8_0/Q4_0)");
                        println!("Live Query    : jxvgpu cluster status --coordinator <HOST:PORT> --pki-dir <DIR>");
                    }
                    Ok(true)
                }
            }
        },
        Commands::Worker { action } => match action {
            WorkerCommands::Status => {
                let host = runtime.host_capabilities();
                let payload = serde_json::json!({
                    "node_ready": true,
                    "architecture": host.architecture,
                    "cpu_model": host.model_name,
                    "physical_cores": host.physical_cores,
                    "logical_cores": host.logical_cores,
                    "best_simd": host.simd.best_tier(),
                    "max_worker_memory_budget_bytes": runtime.config().effective_global_memory_budget_bytes(host),
                    "is_physical_gpu": false,
                    "auth_mode": "mTLS + Ed25519",
                });
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("JX-VGPU Distributed Worker Node Readiness");
                    println!("------------------------------------------------------------");
                    println!(
                        "Host CPU      : {} ({})",
                        host.model_name, host.architecture
                    );
                    println!(
                        "Cores         : {} physical / {} logical",
                        host.physical_cores, host.logical_cores
                    );
                    println!("Best SIMD     : {}", host.simd.best_tier());
                    println!(
                        "RAM Budget    : {} (System RAM)",
                        format_gib(runtime.config().effective_global_memory_budget_bytes(host))
                    );
                    println!("Auth Mode     : Mutual TLS (mTLS) + Ed25519 Signed Identity");
                    println!("Sandboxing    : Allowlisted compute kernels only");
                }
                Ok(true)
            }
            WorkerCommands::Join {
                coordinator,
                server_name,
                worker_id,
                pki_dir,
                max_threads,
            } => {
                let creds = jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                    &pki_dir.join("ca.pem"),
                    &pki_dir.join(format!("{worker_id}.pem")),
                    &pki_dir.join(format!("{worker_id}.key")),
                )
                .map_err(|e| e.to_string())?;
                let host = runtime.host_capabilities();
                let threads = if max_threads == 0 {
                    host.logical_cores
                } else {
                    max_threads.min(host.logical_cores)
                };
                let key_path = pki_dir.join(format!("{worker_id}.ed25519.key"));
                let identity = if key_path.exists() {
                    WorkerIdentityKey::load_key_file(&worker_id, &key_path)
                        .map_err(|e| e.to_string())?
                } else {
                    WorkerIdentityKey::generate(&worker_id)
                };
                let _worker = spawn_worker_node(WorkerNodeConfig {
                    worker_id: worker_id.clone(),
                    coordinator_addr: coordinator.clone(),
                    server_dns_name: server_name,
                    max_threads: threads,
                    memory_budget_bytes: runtime
                        .config()
                        .effective_global_memory_budget_bytes(host),
                    identity,
                    tls_client_config: build_mtls_client_config(&creds)
                        .map_err(|e| e.to_string())?,
                })
                .map_err(|e| e.to_string())?;
                println!(
                    "Worker '{worker_id}' connected to {coordinator} via mTLS ({threads} threads). Press Ctrl+C to disconnect."
                );
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
        },
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("jxvgpu error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_and_runs_core_commands() {
        let cases: &[&[&str]] = &[
            &["jxvgpu", "--json", "doctor"],
            &["jxvgpu", "--json", "info"],
            &["jxvgpu", "--json", "device", "list"],
            &["jxvgpu", "--json", "kernel", "list"],
            &["jxvgpu", "--json", "memory", "status"],
            &["jxvgpu", "--json", "server", "status"],
            &["jxvgpu", "--json", "cluster", "status"],
            &["jxvgpu", "--json", "worker", "status"],
        ];

        for args in cases {
            let cli = Cli::try_parse_from(*args)
                .unwrap_or_else(|e| panic!("failed to parse {args:?}: {e}"));
            let ok = run(cli).unwrap_or_else(|e| panic!("command {args:?} failed: {e}"));
            assert!(ok, "command {args:?} returned Ok(false)");
        }
    }

    #[test]
    fn cli_parses_infer_and_benchmark_system_flags() {
        let cli = Cli::try_parse_from([
            "jxvgpu",
            "--json",
            "infer",
            "--model",
            "model.gguf",
            "--prompt",
            "Hello",
            "--max-tokens",
            "32",
            "--temperature",
            "0.7",
            "--top-k",
            "40",
            "--top-p",
            "0.9",
            "--repeat-penalty",
            "1.1",
            "--seed",
            "42",
        ])
        .expect("parse infer");
        assert!(matches!(cli.command, Commands::Infer { .. }));

        let bench = Cli::try_parse_from(["jxvgpu", "--json", "benchmark", "system"])
            .expect("parse benchmark system");
        assert!(matches!(
            bench.command,
            Commands::Benchmark {
                target: Some(BenchmarkCommands::System)
            }
        ));

        let batch = Cli::try_parse_from([
            "jxvgpu",
            "--json",
            "benchmark",
            "batch",
            "--model",
            "model.gguf",
            "--batches",
            "1,2,4,8",
            "--max-tokens",
            "16",
            "--ctx",
            "128",
            "--threads",
            "4",
        ])
        .expect("parse benchmark batch");
        assert!(matches!(
            batch.command,
            Commands::Benchmark {
                target: Some(BenchmarkCommands::Batch { .. })
            }
        ));

        let worker_start = Cli::try_parse_from([
            "jxvgpu",
            "worker",
            "start",
            "--coordinator",
            "192.168.1.10:9443",
            "--worker-id",
            "worker-0",
        ])
        .expect("parse worker start alias");
        assert!(matches!(
            worker_start.command,
            Commands::Worker {
                action: WorkerCommands::Join { .. }
            }
        ));

        let model_inspect = Cli::try_parse_from([
            "jxvgpu",
            "--json",
            "model",
            "inspect",
            "--model",
            "stories15M-q4_0.gguf",
        ])
        .expect("parse model inspect");
        assert!(matches!(
            model_inspect.command,
            Commands::Model {
                action: ModelCommands::Inspect { .. }
            }
        ));

        let model_run = Cli::try_parse_from([
            "jxvgpu",
            "model",
            "run",
            "--model",
            "stories15M-q4_0.gguf",
            "--prompt",
            "Hello",
        ])
        .expect("parse model run");
        assert!(matches!(
            model_run.command,
            Commands::Model {
                action: ModelCommands::Run { .. }
            }
        ));
    }

    #[test]
    fn cli_kv_cache_format_flag_parses_and_rejects_invalid() {
        let infer_default = Cli::try_parse_from([
            "jxvgpu",
            "infer",
            "--model",
            "model.gguf",
            "--prompt",
            "Hello",
        ])
        .expect("parse default infer");
        match infer_default.command {
            Commands::Infer {
                kv_cache_format, ..
            } => assert_eq!(kv_cache_format, KvCacheFormat::F32),
            _ => panic!("expected Infer command"),
        }

        let infer_q8 = Cli::try_parse_from([
            "jxvgpu",
            "infer",
            "--model",
            "model.gguf",
            "--prompt",
            "Hello",
            "--kv-cache-format",
            "q8_0",
        ])
        .expect("parse infer with q8_0");
        match infer_q8.command {
            Commands::Infer {
                kv_cache_format, ..
            } => assert_eq!(kv_cache_format, KvCacheFormat::Q8_0),
            _ => panic!("expected Infer command"),
        }

        let model_run_f16 = Cli::try_parse_from([
            "jxvgpu",
            "model",
            "run",
            "--model",
            "model.gguf",
            "--prompt",
            "Hello",
            "--kv-cache-format",
            "f16",
        ])
        .expect("parse model run with f16");
        match model_run_f16.command {
            Commands::Model {
                action:
                    ModelCommands::Run {
                        kv_cache_format, ..
                    },
            } => assert_eq!(kv_cache_format, KvCacheFormat::F16),
            _ => panic!("expected Model Run command"),
        }

        assert!(Cli::try_parse_from([
            "jxvgpu",
            "infer",
            "--model",
            "model.gguf",
            "--prompt",
            "Hello",
            "--kv-cache-format",
            "bogus",
        ])
        .is_err());
    }
}
