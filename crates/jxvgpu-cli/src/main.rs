use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};

use jxvgpu_core::{detect_cpu_capabilities, RuntimeConfig};
use jxvgpu_monitor::TelemetryCollector;
use jxvgpu_runtime::{BenchmarkReport, CheckStatus, JxVgpuRuntime, RUNTIME_VERSION};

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
                    report.host_cpu.model_name,
                    report.host_cpu.architecture,
                    report.host_cpu.os
                );
                println!(
                    "Cores         : {} physical / {} logical (SMT: {})",
                    report.host_cpu.physical_cores,
                    report.host_cpu.logical_cores,
                    if report.host_cpu.smt_enabled { "enabled" } else { "disabled" }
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
                        "OK (Phases 1–6 Operational)"
                    } else {
                        "ISSUES DETECTED"
                    }
                );
            }
            Ok(report.overall_ok)
        }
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
