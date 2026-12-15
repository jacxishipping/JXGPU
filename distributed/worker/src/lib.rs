use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::ClientConfig;

use jxvgpu_core::{detect_cpu_capabilities, JxError, JxResult, RuntimeConfig};
use jxvgpu_dist_protocol::{
    AllowlistedTask, TaskOutput, WireMessage, WorkerCapabilities, WorkerTelemetryPing,
    PROTOCOL_VERSION,
};
use jxvgpu_dist_transport::{connect_mtls, read_message, write_message, WorkerIdentityKey};
use jxvgpu_kernels::{softmax_f32, KernelEngine};
use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

#[derive(Clone)]
pub struct WorkerNodeConfig {
    pub worker_id: String,
    pub coordinator_addr: String,
    pub server_dns_name: String,
    pub max_threads: usize,
    pub memory_budget_bytes: u64,
    pub identity: WorkerIdentityKey,
    pub tls_client_config: Arc<ClientConfig>,
}

/// Running handle to a remote CPU worker connected to a JX-VGPU Coordinator over mTLS.
pub struct RunningWorker {
    pub worker_id: String,
    stop_flag: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl RunningWorker {
    /// Cleanly disconnects the worker (also usable to simulate abrupt node disconnection in failover tests).
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Starts a sandboxed remote worker daemon that authenticates via mTLS + Ed25519 identity,
/// advertises hardware capabilities, sends periodic heartbeats, supports cooperative job
/// cancellation, and executes ONLY allowlisted kernels.
pub fn spawn_worker_node(cfg: WorkerNodeConfig) -> JxResult<RunningWorker> {
    let host = detect_cpu_capabilities()?;
    let rt_cfg = RuntimeConfig::default();
    let effective_threads = cfg.max_threads.min(host.logical_cores).max(1);
    let safe_budget = cfg
        .memory_budget_bytes
        .min(rt_cfg.effective_global_memory_budget_bytes(&host));

    let hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "jxvgpu-node".to_string());

    let capabilities = WorkerCapabilities {
        worker_id: cfg.worker_id.clone(),
        hostname,
        architecture: host.architecture.clone(),
        os: host.os.clone(),
        cpu_model: host.model_name.clone(),
        physical_cores: host.physical_cores,
        logical_cores: host.logical_cores,
        best_simd: host.simd.best_tier(),
        advertised_memory_budget_bytes: safe_budget,
        max_worker_threads: effective_threads,
        is_physical_gpu: false,
    };

    let executor = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
        effective_threads,
        SchedulingPolicy::Throughput,
    )));
    let kernels = KernelEngine::new(&host, None, Arc::clone(&executor));

    let mut tls = connect_mtls(
        &cfg.coordinator_addr,
        &cfg.server_dns_name,
        cfg.tls_client_config,
    )?;
    let reg_msg = WireMessage::RegisterWorker {
        protocol_version: PROTOCOL_VERSION,
        identity: cfg.identity.sign_registration(),
        capabilities,
    };
    write_message(&mut tls, &reg_msg)?;

    let ack = read_message(&mut tls)?;
    let heartbeat_interval_ms = match ack {
        WireMessage::RegisterAck {
            accepted: true,
            heartbeat_interval_ms,
            ..
        } => heartbeat_interval_ms.max(50),
        WireMessage::RegisterAck {
            accepted: false,
            reason,
            ..
        } => {
            return Err(JxError::Device(format!(
                "coordinator rejected worker '{}': {reason}",
                cfg.worker_id
            )));
        }
        other => {
            return Err(JxError::Device(format!(
                "unexpected handshake response from coordinator: {other:?}"
            )));
        }
    };

    let _ = tls
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(50)));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let worker_id = cfg.worker_id.clone();
    let wid_return = worker_id.clone();

    let handle = thread::Builder::new()
        .name(format!("jxvgpu-dist-worker-{worker_id}"))
        .spawn(move || {
            let active_tasks = AtomicUsize::new(0);
            let completed_tasks = AtomicU64::new(0);
            let failed_tasks = AtomicU64::new(0);
            let mut cancelled_jobs: HashSet<u64> = HashSet::new();
            let mut last_hb = Instant::now();
            let hb_interval = Duration::from_millis(heartbeat_interval_ms);

            while !stop_clone.load(Ordering::Acquire) {
                match read_message(&mut tls) {
                    Ok(WireMessage::ExecuteTask {
                        job_id,
                        task_id,
                        task,
                    }) => {
                        if cancelled_jobs.contains(&job_id) {
                            let cancel_reply = WireMessage::TaskCancelled {
                                job_id,
                                task_id,
                                worker_id: worker_id.clone(),
                            };
                            if write_message(&mut tls, &cancel_reply).is_err() {
                                break;
                            }
                            continue;
                        }

                        active_tasks.fetch_add(1, Ordering::Relaxed);
                        let t0 = Instant::now();
                        let result = execute_allowlisted_task(&kernels, task);
                        let exec_us = t0.elapsed().as_micros() as u64;
                        active_tasks.fetch_sub(1, Ordering::Relaxed);

                        let reply = match result {
                            Ok(output) => {
                                completed_tasks.fetch_add(1, Ordering::Relaxed);
                                WireMessage::TaskResult {
                                    job_id,
                                    task_id,
                                    worker_id: worker_id.clone(),
                                    selected_isa: kernels.dispatcher().selected_isa(),
                                    execution_us: exec_us,
                                    output,
                                }
                            }
                            Err(e) => {
                                failed_tasks.fetch_add(1, Ordering::Relaxed);
                                WireMessage::TaskError {
                                    job_id,
                                    task_id,
                                    worker_id: worker_id.clone(),
                                    error: e.to_string(),
                                }
                            }
                        };

                        if write_message(&mut tls, &reply).is_err() {
                            break;
                        }
                        last_hb = Instant::now();
                    }
                    Ok(WireMessage::CancelTask { job_id, .. }) => {
                        if cancelled_jobs.len() > 1024 {
                            cancelled_jobs.clear();
                        }
                        cancelled_jobs.insert(job_id);
                    }
                    Ok(_) => {}
                    Err(JxError::Io(ref io_err))
                        if io_err.kind() == std::io::ErrorKind::WouldBlock
                            || io_err.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        if last_hb.elapsed() >= hb_interval {
                            let ping = WireMessage::Heartbeat(WorkerTelemetryPing {
                                worker_id: worker_id.clone(),
                                active_tasks: active_tasks.load(Ordering::Relaxed),
                                completed_tasks: completed_tasks.load(Ordering::Relaxed),
                                failed_tasks: failed_tasks.load(Ordering::Relaxed),
                                active_memory_bytes: 0,
                            });
                            if write_message(&mut tls, &ping).is_err() {
                                break;
                            }
                            last_hb = Instant::now();
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(|e| JxError::Device(format!("failed to spawn worker thread: {e}")))?;

    Ok(RunningWorker {
        worker_id: wid_return,
        stop_flag,
        thread: Some(handle),
    })
}

/// Strictly executes ONLY allowlisted built-in compute kernels — zero arbitrary code execution.
pub fn execute_allowlisted_task(
    kernels: &KernelEngine,
    task: AllowlistedTask,
) -> JxResult<TaskOutput> {
    task.validate()?;
    match task {
        AllowlistedTask::VectorAddF32 { a, b } => {
            let mut out = vec![0.0f32; a.len()];
            kernels.vec_add_f32(&a, &b, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::VectorMulF32 { a, b } => {
            let mut out = vec![0.0f32; a.len()];
            kernels.vec_mul_f32(&a, &b, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::DotProductF32 { a, b } => {
            let (sum, _) = kernels.dot_f32(&a, &b)?;
            Ok(TaskOutput::ScalarF32(sum))
        }
        AllowlistedTask::ReduceSumF32 { data } => {
            let sum = kernels.dispatcher().dispatch_reduce_sum(&data)?;
            Ok(TaskOutput::ScalarF32(sum))
        }
        AllowlistedTask::RmsNormRowsF32 {
            rows,
            cols,
            input,
            weight,
            eps,
        } => {
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                kernels.dispatcher().dispatch_rms_norm(
                    &input[r * cols..(r + 1) * cols],
                    &weight,
                    &mut out[r * cols..(r + 1) * cols],
                    eps,
                )?;
            }
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::SoftmaxRowsF32 { rows, cols, input } => {
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                softmax_f32(
                    &input[r * cols..(r + 1) * cols],
                    &mut out[r * cols..(r + 1) * cols],
                )?;
            }
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::MatMulRowBlockF32 {
            m_slice,
            k,
            n,
            a_rows,
            b,
        } => {
            let mut c_rows = vec![0.0f32; m_slice * n];
            kernels.matmul_f32(&a_rows, &b, &mut c_rows, m_slice, k, n)?;
            Ok(TaskOutput::VectorF32(c_rows))
        }
        AllowlistedTask::MatVecQ8_0F32 {
            out_rows,
            in_cols: _,
            weights_q8_0,
            input,
        } => {
            let mut out = vec![0.0f32; out_rows];
            kernels
                .dispatcher()
                .dispatch_matvec_q8_0_f32(&weights_q8_0, &input, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::MatVecQ4_0F32 {
            out_rows,
            in_cols: _,
            weights_q4_0,
            input,
        } => {
            let mut out = vec![0.0f32; out_rows];
            kernels
                .dispatcher()
                .dispatch_matvec_q4_0_f32(&weights_q4_0, &input, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executes_all_allowlisted_kernels_accurately() {
        let host = detect_cpu_capabilities().expect("host");
        let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            2,
            SchedulingPolicy::Balanced,
        )));
        let kernels = KernelEngine::new(&host, None, exec);

        // VectorAdd
        let add = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::VectorAddF32 {
                a: vec![1.0, 2.0, 3.0],
                b: vec![4.0, 5.0, 6.0],
            },
        )
        .expect("add");
        assert_eq!(add, TaskOutput::VectorF32(vec![5.0, 7.0, 9.0]));

        // VectorMul
        let mul = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::VectorMulF32 {
                a: vec![2.0, 3.0],
                b: vec![4.0, 5.0],
            },
        )
        .expect("mul");
        assert_eq!(mul, TaskOutput::VectorF32(vec![8.0, 15.0]));

        // Dot & ReduceSum
        let dot = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::DotProductF32 {
                a: vec![1.0, 2.0, 3.0],
                b: vec![2.0, 3.0, 4.0],
            },
        )
        .expect("dot");
        assert_eq!(dot, TaskOutput::ScalarF32(20.0));

        let sum = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::ReduceSumF32 {
                data: vec![1.5, 2.5, 6.0],
            },
        )
        .expect("sum");
        assert_eq!(sum, TaskOutput::ScalarF32(10.0));

        // RmsNormRows & SoftmaxRows
        let norm = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::RmsNormRowsF32 {
                rows: 2,
                cols: 2,
                input: vec![3.0, 4.0, 0.0, 2.0],
                weight: vec![1.0, 1.0],
                eps: 1e-6,
            },
        )
        .expect("rms_norm");
        match norm {
            TaskOutput::VectorF32(v) => {
                assert_eq!(v.len(), 4);
                assert!((v[3] - 2.0f32.sqrt()).abs() < 1e-4);
            }
            _ => panic!("expected vector"),
        }

        let sm = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::SoftmaxRowsF32 {
                rows: 1,
                cols: 3,
                input: vec![1.0, 1.0, 1.0],
            },
        )
        .expect("softmax");
        match sm {
            TaskOutput::VectorF32(v) => {
                for x in v {
                    assert!((x - (1.0 / 3.0)).abs() < 1e-5);
                }
            }
            _ => panic!("expected vector"),
        }

        // Quantized MatVecQ8_0F32 & MatVecQ4_0F32 vs direct SIMD dispatcher
        // Build 2 rows of 32 elements (1 block/row) with scale = 1.0 (0x3C00 in f16)
        let mut q8_weights = vec![0u8; 2 * 34];
        for r in 0..2 {
            q8_weights[r * 34] = 0x00;
            q8_weights[r * 34 + 1] = 0x3C; // f16 1.0
            for i in 0..32 {
                q8_weights[r * 34 + 2 + i] = ((r as i8 + 1) * 2) as u8;
            }
        }
        let x = vec![1.0f32; 32];
        let q8_res = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::MatVecQ8_0F32 {
                out_rows: 2,
                in_cols: 32,
                weights_q8_0: q8_weights.clone(),
                input: x.clone(),
            },
        )
        .expect("q8 matvec");
        let mut q8_ref = vec![0.0f32; 2];
        kernels
            .dispatcher()
            .dispatch_matvec_q8_0_f32(&q8_weights, &x, &mut q8_ref)
            .expect("q8 ref");
        assert_eq!(q8_res, TaskOutput::VectorF32(q8_ref));

        let mut q4_weights = vec![0u8; 2 * 18];
        for r in 0..2 {
            q4_weights[r * 18] = 0x00;
            q4_weights[r * 18 + 1] = 0x3C; // f16 1.0
            let nib = (9 + r) as u8; // +1 or +2 after -8 offset
            let byte = nib | (nib << 4);
            for i in 0..16 {
                q4_weights[r * 18 + 2 + i] = byte;
            }
        }
        let q4_res = execute_allowlisted_task(
            &kernels,
            AllowlistedTask::MatVecQ4_0F32 {
                out_rows: 2,
                in_cols: 32,
                weights_q4_0: q4_weights.clone(),
                input: x.clone(),
            },
        )
        .expect("q4 matvec");
        let mut q4_ref = vec![0.0f32; 2];
        kernels
            .dispatcher()
            .dispatch_matvec_q4_0_f32(&q4_weights, &x, &mut q4_ref)
            .expect("q4 ref");
        assert_eq!(q4_res, TaskOutput::VectorF32(q4_ref));
    }
}
