use std::collections::{BTreeMap, HashSet};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::{ServerConfig, ServerConnection, StreamOwned};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_dist_protocol::{
    AllowlistedTask, ClusterStatusSnapshot, TaskOutput, WireMessage, WorkerCapabilities,
    WorkerNodeStatus, PROTOCOL_VERSION,
};
use jxvgpu_dist_transport::{accept_mtls, read_message, verify_worker_identity, write_message};

const MAX_CONCURRENT_HANDSHAKES: usize = 32;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);
const TASK_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Tuple describing a single independent dense FP32 matrix multiplication in a distributed batch:
/// `(a, b, m, k, n)`.
pub type MatMulBatchItem = (Vec<f32>, Vec<f32>, usize, usize, usize);

#[derive(Debug, Clone)]
pub struct CoordinatorConfig {
    /// Loopback (`127.0.0.1:0` or `127.0.0.1:9443`) by default for secure defaults.
    pub bind_addr: String,
    pub heartbeat_interval_ms: u64,
    pub worker_timeout_ms: u64,
    /// Optional explicit allowlist of authorized worker Ed25519 public keys (hex).
    pub allowed_worker_pubkeys_hex: Option<Vec<String>>,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:9443".to_string(),
            heartbeat_interval_ms: 250,
            worker_timeout_ms: 2_000,
            allowed_worker_pubkeys_hex: None,
        }
    }
}

struct RegisteredWorker {
    capabilities: WorkerCapabilities,
    peer_addr: String,
    stream: StreamOwned<ServerConnection, TcpStream>,
    last_heartbeat: Instant,
    healthy: bool,
    active_tasks: usize,
    completed_tasks: u64,
    failed_tasks: u64,
}

#[derive(Default)]
struct ClusterState {
    workers: BTreeMap<String, Arc<Mutex<RegisteredWorker>>>,
    audit_log: Vec<String>,
}

struct HandshakeSlotGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for HandshakeSlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Master Cluster Coordinator managing mTLS-authenticated CPU workers, coarse-grained partitioning,
/// background heartbeat liveness reaping, cooperative cancellation, and automatic task reassignment
/// on worker failure or disconnection.
pub struct ClusterCoordinator {
    bind_addr: String,
    state: Arc<Mutex<ClusterState>>,
    cancelled_jobs: Arc<Mutex<HashSet<u64>>>,
    stop_flag: Arc<AtomicBool>,
    next_job_id: AtomicU64,
    jobs_completed: Arc<AtomicU64>,
    tasks_reassigned: Arc<AtomicU64>,
    accept_thread: Option<JoinHandle<()>>,
    reaper_thread: Option<JoinHandle<()>>,
}

impl ClusterCoordinator {
    pub fn start(cfg: CoordinatorConfig, server_tls: Arc<ServerConfig>) -> JxResult<Self> {
        let listener = TcpListener::bind(&cfg.bind_addr)?;
        let bound_addr = listener.local_addr()?.to_string();
        listener.set_nonblocking(true)?;

        let state = Arc::new(Mutex::new(ClusterState::default()));
        let cancelled_jobs = Arc::new(Mutex::new(HashSet::new()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let jobs_completed = Arc::new(AtomicU64::new(0));
        let tasks_reassigned = Arc::new(AtomicU64::new(0));
        let active_handshakes = Arc::new(AtomicUsize::new(0));

        let state_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop_flag);
        let bound_clone = bound_addr.clone();
        let allowed_keys = cfg.allowed_worker_pubkeys_hex.clone();
        let hb_ms = cfg.heartbeat_interval_ms;
        let jobs_bg = Arc::clone(&jobs_completed);
        let reassigned_bg = Arc::clone(&tasks_reassigned);

        let accept_thread = thread::Builder::new()
            .name("jxvgpu-coordinator-accept".to_string())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((tcp, peer)) => {
                            let in_flight = active_handshakes.fetch_add(1, Ordering::AcqRel);
                            if in_flight >= MAX_CONCURRENT_HANDSHAKES {
                                active_handshakes.fetch_sub(1, Ordering::AcqRel);
                                if let Ok(mut st) = state_bg.lock() {
                                    st.audit_log.push(format!(
                                        "REJECT_OVERLOAD peer={peer} max_handshakes={MAX_CONCURRENT_HANDSHAKES}"
                                    ));
                                }
                                drop(tcp);
                                continue;
                            }

                            let guard = HandshakeSlotGuard {
                                counter: Arc::clone(&active_handshakes),
                            };
                            let tls_cfg = Arc::clone(&server_tls);
                            let st_clone = Arc::clone(&state_bg);
                            let allowed_clone = allowed_keys.clone();
                            let bound_for_conn = bound_clone.clone();
                            let jobs_for_conn = Arc::clone(&jobs_bg);
                            let reassigned_for_conn = Arc::clone(&reassigned_bg);

                            let spawn_res = thread::Builder::new()
                                .name("jxvgpu-coordinator-handshake".to_string())
                                .spawn(move || {
                                    let _guard = guard;
                                    handle_incoming_connection(
                                        tcp,
                                        peer,
                                        tls_cfg,
                                        st_clone,
                                        allowed_clone,
                                        hb_ms,
                                        bound_for_conn,
                                        jobs_for_conn,
                                        reassigned_for_conn,
                                    );
                                });
                            if spawn_res.is_err() {
                                // `guard` was moved into closure only on spawn; drop already decremented on error.
                            }
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| JxError::Device(format!("failed to start coordinator accept thread: {e}")))?;

        let reaper_state = Arc::clone(&state);
        let reaper_stop = Arc::clone(&stop_flag);
        let worker_timeout = Duration::from_millis(cfg.worker_timeout_ms.max(100));
        let reap_interval = Duration::from_millis((cfg.worker_timeout_ms / 4).clamp(50, 250));

        let reaper_thread = thread::Builder::new()
            .name("jxvgpu-coordinator-reaper".to_string())
            .spawn(move || {
                while !reaper_stop.load(Ordering::Acquire) {
                    thread::sleep(reap_interval);
                    if reaper_stop.load(Ordering::Acquire) {
                        break;
                    }
                    reap_worker_heartbeats(&reaper_state, worker_timeout);
                }
            })
            .map_err(|e| {
                JxError::Device(format!("failed to start coordinator reaper thread: {e}"))
            })?;

        Ok(Self {
            bind_addr: bound_addr,
            state,
            cancelled_jobs,
            stop_flag,
            next_job_id: AtomicU64::new(1),
            jobs_completed,
            tasks_reassigned,
            accept_thread: Some(accept_thread),
            reaper_thread: Some(reaper_thread),
        })
    }

    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    pub fn status(&self) -> ClusterStatusSnapshot {
        build_status_snapshot(
            &self.bind_addr,
            &self.state,
            self.jobs_completed.load(Ordering::Relaxed),
            self.tasks_reassigned.load(Ordering::Relaxed),
        )
    }

    pub fn audit_log(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|s| s.audit_log.clone())
            .unwrap_or_default()
    }

    /// Allocates a job ID for callers that want to cancel an active/queued job cooperatively.
    pub fn next_job_id(&self) -> u64 {
        self.next_job_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Cooperatively cancels a job by ID: stops pending retries on the coordinator and notifies
    /// all currently idle healthy workers so queued partitions are aborted cleanly.
    pub fn cancel_job(&self, job_id: u64) {
        if let Ok(mut cancelled) = self.cancelled_jobs.lock() {
            if cancelled.len() > 1024 {
                cancelled.clear();
            }
            cancelled.insert(job_id);
        }
        let workers: Vec<Arc<Mutex<RegisteredWorker>>> = self
            .state
            .lock()
            .map(|mut st| {
                st.audit_log.push(format!("CANCEL job={job_id}"));
                st.workers.values().cloned().collect()
            })
            .unwrap_or_default();

        for w_arc in workers {
            if let Ok(mut w) = w_arc.try_lock() {
                if w.healthy {
                    let _ = write_message(
                        &mut w.stream,
                        &WireMessage::CancelTask { job_id, task_id: 0 },
                    );
                }
            }
        }
    }

    /// Waits until at least `min_workers` healthy authenticated workers are registered, or times out.
    pub fn wait_for_workers(&self, min_workers: usize, timeout: Duration) -> JxResult<()> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.status().healthy_workers >= min_workers {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(20));
        }
        Err(JxError::Device(format!(
            "timed out waiting for {min_workers} workers (currently {})",
            self.status().healthy_workers
        )))
    }

    /// Partitions a dense FP32 matrix multiplication `C[m, n] = A[m, k] * B[k, n]` across all
    /// healthy remote workers by row blocks, collecting results and **automatically retrying**
    /// any failed or disconnected worker's slice on surviving healthy workers.
    pub fn distributed_matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> JxResult<Vec<f32>> {
        if a.len() != m * k || b.len() != k * n {
            return Err(JxError::InvalidArgument(
                "distributed_matmul_f32 dimension mismatch".into(),
            ));
        }

        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(m).max(1);
        let rows_per_part = m.div_ceil(num_partitions);

        let mut partitions: Vec<(usize, usize, AllowlistedTask)> = Vec::new();
        for p in 0..num_partitions {
            let row_start = p * rows_per_part;
            if row_start >= m {
                break;
            }
            let row_end = (row_start + rows_per_part).min(m);
            let m_slice = row_end - row_start;
            let a_rows = a[row_start * k..row_end * k].to_vec();
            partitions.push((
                row_start,
                row_end,
                AllowlistedTask::MatMulRowBlockF32 {
                    m_slice,
                    k,
                    n,
                    a_rows,
                    b: b.to_vec(),
                },
            ));
        }

        let outputs = self.dispatch_partitions(
            job_id,
            partitions.iter().map(|(_, _, t)| t.clone()).collect(),
        )?;

        let mut c_out = vec![0.0f32; m * n];
        for ((row_start, row_end, _), output) in partitions.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(rows) => {
                    let expected = (row_end - row_start) * n;
                    if rows.len() != expected {
                        return Err(JxError::Device(
                            "worker returned malformed matmul row block length".into(),
                        ));
                    }
                    c_out[row_start * n..row_end * n].copy_from_slice(&rows);
                }
                _ => {
                    return Err(JxError::Device(
                        "unexpected output variant from worker".into(),
                    ));
                }
            }
        }

        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(c_out)
    }

    /// Distributes elementwise FP32 vector addition `out = a + b` across healthy workers.
    pub fn distributed_vec_add_f32(&self, a: &[f32], b: &[f32]) -> JxResult<Vec<f32>> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "distributed_vec_add_f32 length mismatch".into(),
            ));
        }
        if a.is_empty() {
            return Ok(Vec::new());
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(a.len()).max(1);
        let chunk = a.len().div_ceil(num_partitions);

        let mut ranges = Vec::new();
        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let start = p * chunk;
            if start >= a.len() {
                break;
            }
            let end = (start + chunk).min(a.len());
            ranges.push((start, end));
            tasks.push(AllowlistedTask::VectorAddF32 {
                a: a[start..end].to_vec(),
                b: b[start..end].to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut out = vec![0.0f32; a.len()];
        for ((start, end), output) in ranges.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(vals) if vals.len() == end - start => {
                    out[start..end].copy_from_slice(&vals);
                }
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_vec_add_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Distributes elementwise FP32 vector multiplication `out = a * b` across healthy workers.
    pub fn distributed_vec_mul_f32(&self, a: &[f32], b: &[f32]) -> JxResult<Vec<f32>> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "distributed_vec_mul_f32 length mismatch".into(),
            ));
        }
        if a.is_empty() {
            return Ok(Vec::new());
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(a.len()).max(1);
        let chunk = a.len().div_ceil(num_partitions);

        let mut ranges = Vec::new();
        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let start = p * chunk;
            if start >= a.len() {
                break;
            }
            let end = (start + chunk).min(a.len());
            ranges.push((start, end));
            tasks.push(AllowlistedTask::VectorMulF32 {
                a: a[start..end].to_vec(),
                b: b[start..end].to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut out = vec![0.0f32; a.len()];
        for ((start, end), output) in ranges.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(vals) if vals.len() == end - start => {
                    out[start..end].copy_from_slice(&vals);
                }
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_vec_mul_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Distributes an FP32 dot product across healthy workers and accumulates partial sums in FP64.
    pub fn distributed_dot_f32(&self, a: &[f32], b: &[f32]) -> JxResult<f32> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "distributed_dot_f32 length mismatch".into(),
            ));
        }
        if a.is_empty() {
            return Ok(0.0);
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(a.len()).max(1);
        let chunk = a.len().div_ceil(num_partitions);

        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let start = p * chunk;
            if start >= a.len() {
                break;
            }
            let end = (start + chunk).min(a.len());
            tasks.push(AllowlistedTask::DotProductF32 {
                a: a[start..end].to_vec(),
                b: b[start..end].to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut total = 0.0f64;
        for output in outputs {
            match output {
                TaskOutput::ScalarF32(v) => total += v as f64,
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_dot_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(total as f32)
    }

    /// Distributes a sum reduction across healthy workers and combines partial sums in FP64.
    pub fn distributed_reduce_sum_f32(&self, data: &[f32]) -> JxResult<f32> {
        if data.is_empty() {
            return Ok(0.0);
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(data.len()).max(1);
        let chunk = data.len().div_ceil(num_partitions);

        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let start = p * chunk;
            if start >= data.len() {
                break;
            }
            let end = (start + chunk).min(data.len());
            tasks.push(AllowlistedTask::ReduceSumF32 {
                data: data[start..end].to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut total = 0.0f64;
        for output in outputs {
            match output {
                TaskOutput::ScalarF32(v) => total += v as f64,
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_reduce_sum_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(total as f32)
    }

    /// Distributes row-wise RMS normalization across healthy workers.
    pub fn distributed_rms_norm_rows_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> JxResult<Vec<f32>> {
        if rows == 0
            || cols == 0
            || input.len() != rows * cols
            || weight.len() != cols
            || eps <= 0.0
        {
            return Err(JxError::InvalidArgument(
                "distributed_rms_norm_rows_f32 invalid dimensions or eps".into(),
            ));
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(rows).max(1);
        let rows_per_part = rows.div_ceil(num_partitions);

        let mut ranges = Vec::new();
        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let row_start = p * rows_per_part;
            if row_start >= rows {
                break;
            }
            let row_end = (row_start + rows_per_part).min(rows);
            ranges.push((row_start, row_end));
            tasks.push(AllowlistedTask::RmsNormRowsF32 {
                rows: row_end - row_start,
                cols,
                eps,
                input: input[row_start * cols..row_end * cols].to_vec(),
                weight: weight.to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut out = vec![0.0f32; rows * cols];
        for ((row_start, row_end), output) in ranges.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(vals) if vals.len() == (row_end - row_start) * cols => {
                    out[row_start * cols..row_end * cols].copy_from_slice(&vals);
                }
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_rms_norm_rows_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Distributes row-wise softmax across healthy workers.
    pub fn distributed_softmax_rows_f32(
        &self,
        input: &[f32],
        rows: usize,
        cols: usize,
    ) -> JxResult<Vec<f32>> {
        if rows == 0 || cols == 0 || input.len() != rows * cols {
            return Err(JxError::InvalidArgument(
                "distributed_softmax_rows_f32 invalid dimensions".into(),
            ));
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(rows).max(1);
        let rows_per_part = rows.div_ceil(num_partitions);

        let mut ranges = Vec::new();
        let mut tasks = Vec::new();
        for p in 0..num_partitions {
            let row_start = p * rows_per_part;
            if row_start >= rows {
                break;
            }
            let row_end = (row_start + rows_per_part).min(rows);
            ranges.push((row_start, row_end));
            tasks.push(AllowlistedTask::SoftmaxRowsF32 {
                rows: row_end - row_start,
                cols,
                input: input[row_start * cols..row_end * cols].to_vec(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut out = vec![0.0f32; rows * cols];
        for ((row_start, row_end), output) in ranges.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(vals) if vals.len() == (row_end - row_start) * cols => {
                    out[row_start * cols..row_end * cols].copy_from_slice(&vals);
                }
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_softmax_rows_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Executes a coarse-grained batch of independent dense FP32 matrix multiplications across
    /// healthy remote workers concurrently with per-item automatic failover.
    pub fn distributed_matmul_batch_f32(
        &self,
        jobs: &[MatMulBatchItem],
    ) -> JxResult<Vec<Vec<f32>>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let _ = self.healthy_workers()?;
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);

        let mut expected_lens = Vec::with_capacity(jobs.len());
        let mut tasks = Vec::with_capacity(jobs.len());
        for (a, b, m, k, n) in jobs {
            if a.len() != m * k || b.len() != k * n {
                return Err(JxError::InvalidArgument(
                    "distributed_matmul_batch_f32 dimension mismatch".into(),
                ));
            }
            expected_lens.push(m * n);
            tasks.push(AllowlistedTask::MatMulRowBlockF32 {
                m_slice: *m,
                k: *k,
                n: *n,
                a_rows: a.clone(),
                b: b.clone(),
            });
        }

        let outputs = self.dispatch_partitions(job_id, tasks)?;
        let mut results = Vec::with_capacity(jobs.len());
        for (expected, output) in expected_lens.into_iter().zip(outputs) {
            match output {
                TaskOutput::VectorF32(vals) if vals.len() == expected => results.push(vals),
                _ => {
                    return Err(JxError::Device(
                        "malformed worker output for distributed_matmul_batch_f32".into(),
                    ));
                }
            }
        }
        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(results)
    }

    fn dispatch_partitions(
        &self,
        job_id: u64,
        tasks: Vec<AllowlistedTask>,
    ) -> JxResult<Vec<TaskOutput>> {
        let mut handles = Vec::with_capacity(tasks.len());
        for (task_idx, task) in tasks.into_iter().enumerate() {
            let task_id = (task_idx + 1) as u64;
            let state_for_thread = Arc::clone(&self.state);
            let cancelled_for_thread = Arc::clone(&self.cancelled_jobs);
            let preferred_idx = task_idx;

            handles.push(thread::spawn(move || {
                execute_with_failover(
                    &state_for_thread,
                    &cancelled_for_thread,
                    job_id,
                    task_id,
                    preferred_idx,
                    task,
                )
            }));
        }

        let mut outputs = Vec::with_capacity(handles.len());
        for h in handles {
            let (output, retries) = h
                .join()
                .map_err(|_| JxError::Device("distributed dispatch thread panicked".into()))??;
            if retries > 0 {
                self.tasks_reassigned.fetch_add(retries, Ordering::Relaxed);
            }
            outputs.push(output);
        }
        Ok(outputs)
    }

    fn healthy_workers(&self) -> JxResult<Vec<Arc<Mutex<RegisteredWorker>>>> {
        let st = self
            .state
            .lock()
            .map_err(|_| JxError::Device("cluster state lock poisoned".into()))?;
        let active: Vec<_> = st
            .workers
            .values()
            .filter(|w| w.lock().map(|g| g.healthy).unwrap_or(false))
            .cloned()
            .collect();
        if active.is_empty() {
            return Err(JxError::Device(
                "no healthy authenticated workers connected to coordinator".into(),
            ));
        }
        Ok(active)
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.reaper_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ClusterCoordinator {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_incoming_connection(
    tcp: TcpStream,
    peer: SocketAddr,
    server_tls: Arc<ServerConfig>,
    state_bg: Arc<Mutex<ClusterState>>,
    allowed_keys: Option<Vec<String>>,
    hb_ms: u64,
    bound_clone: String,
    jobs_completed: Arc<AtomicU64>,
    tasks_reassigned: Arc<AtomicU64>,
) {
    let _ = tcp.set_nonblocking(false);
    let _ = tcp.set_read_timeout(Some(HANDSHAKE_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(HANDSHAKE_TIMEOUT));

    let mut tls = match accept_mtls(tcp, server_tls) {
        Ok(t) => t,
        Err(_) => return,
    };

    let first_msg = match read_message(&mut tls) {
        Ok(m) => m,
        Err(_) => return,
    };

    match first_msg {
        WireMessage::RegisterWorker {
            protocol_version,
            identity,
            capabilities,
        } => {
            let auth_res = if protocol_version != PROTOCOL_VERSION {
                Err(JxError::InvalidArgument(format!(
                    "protocol version mismatch: got {protocol_version}, expected {PROTOCOL_VERSION}"
                )))
            } else if identity.worker_id != capabilities.worker_id {
                Err(JxError::InvalidArgument(
                    "signed identity worker_id does not match capabilities.worker_id".into(),
                ))
            } else {
                verify_worker_identity(&identity, allowed_keys.as_deref())
            };

            match auth_res {
                Ok(()) => {
                    let ack = WireMessage::RegisterAck {
                        accepted: true,
                        reason: "authenticated via mTLS + Ed25519".into(),
                        heartbeat_interval_ms: hb_ms,
                    };
                    if write_message(&mut tls, &ack).is_ok() {
                        let _ = tls.get_ref().set_read_timeout(Some(TASK_IO_TIMEOUT));
                        let _ = tls.get_ref().set_write_timeout(Some(TASK_IO_TIMEOUT));
                        let wid = capabilities.worker_id.clone();
                        let reg = RegisteredWorker {
                            capabilities,
                            peer_addr: peer.to_string(),
                            stream: tls,
                            last_heartbeat: Instant::now(),
                            healthy: true,
                            active_tasks: 0,
                            completed_tasks: 0,
                            failed_tasks: 0,
                        };
                        if let Ok(mut st) = state_bg.lock() {
                            st.audit_log
                                .push(format!("ADMIT worker={wid} peer={peer} auth=mTLS+Ed25519"));
                            st.workers.insert(wid, Arc::new(Mutex::new(reg)));
                        }
                    }
                }
                Err(err) => {
                    let _ = write_message(
                        &mut tls,
                        &WireMessage::RegisterAck {
                            accepted: false,
                            reason: err.to_string(),
                            heartbeat_interval_ms: 0,
                        },
                    );
                    if let Ok(mut st) = state_bg.lock() {
                        st.audit_log.push(format!(
                            "REJECT worker={} peer={peer} reason={err}",
                            identity.worker_id
                        ));
                    }
                }
            }
        }
        WireMessage::ClusterStatusRequest => {
            let snap = build_status_snapshot(
                &bound_clone,
                &state_bg,
                jobs_completed.load(Ordering::Relaxed),
                tasks_reassigned.load(Ordering::Relaxed),
            );
            let _ = write_message(&mut tls, &WireMessage::ClusterStatusResponse(snap));
        }
        _ => {}
    }
}

fn reap_worker_heartbeats(state: &Arc<Mutex<ClusterState>>, worker_timeout: Duration) {
    let workers: Vec<(String, Arc<Mutex<RegisteredWorker>>)> = match state.lock() {
        Ok(st) => st
            .workers
            .iter()
            .map(|(id, w)| (id.clone(), Arc::clone(w)))
            .collect(),
        Err(_) => return,
    };

    for (wid, w_arc) in workers {
        // Never block an active task dispatch; only inspect idle workers.
        let expire_reason: Option<String> = {
            let Ok(mut w) = w_arc.try_lock() else {
                continue;
            };
            if !w.healthy {
                continue;
            }

            // Non-destructively poll the underlying TCP stream for queued heartbeats or EOF.
            let mut disconnected_reason: Option<&'static str> = None;
            for _ in 0..8 {
                let _ = w
                    .stream
                    .get_ref()
                    .set_read_timeout(Some(Duration::from_millis(10)));
                let mut probe = [0u8; 1];
                match w.stream.get_ref().peek(&mut probe) {
                    Ok(0) => {
                        disconnected_reason = Some("connection closed");
                        break;
                    }
                    Ok(_) => {
                        let _ = w
                            .stream
                            .get_ref()
                            .set_read_timeout(Some(Duration::from_secs(2)));
                        match read_message(&mut w.stream) {
                            Ok(WireMessage::Heartbeat(ping)) => {
                                w.last_heartbeat = Instant::now();
                                w.completed_tasks = w.completed_tasks.max(ping.completed_tasks);
                                w.failed_tasks = w.failed_tasks.max(ping.failed_tasks);
                            }
                            Ok(_) => {
                                w.last_heartbeat = Instant::now();
                            }
                            Err(_) => {
                                disconnected_reason = Some("stream error during heartbeat drain");
                                break;
                            }
                        }
                    }
                    Err(ref e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        break;
                    }
                    Err(_) => {
                        disconnected_reason = Some("socket reset");
                        break;
                    }
                }
            }
            let _ = w.stream.get_ref().set_read_timeout(Some(TASK_IO_TIMEOUT));

            if let Some(reason) = disconnected_reason {
                Some(reason.to_string())
            } else if w.last_heartbeat.elapsed() > worker_timeout {
                Some(format!(
                    "heartbeat timeout ({}ms)",
                    w.last_heartbeat.elapsed().as_millis()
                ))
            } else {
                None
            }
        };

        if let Some(reason) = expire_reason {
            // Preserve strict `state -> worker` lock order so audit_log and healthy=false
            // become visible atomically to status() / audit_log() observers.
            if let Ok(mut st) = state.lock() {
                if let Ok(mut w) = w_arc.lock() {
                    if w.healthy {
                        w.healthy = false;
                        st.audit_log
                            .push(format!("EXPIRE worker={wid} reason={reason}"));
                    }
                }
            }
        }
    }
}

fn is_job_cancelled(cancelled_jobs: &Arc<Mutex<HashSet<u64>>>, job_id: u64) -> bool {
    cancelled_jobs
        .lock()
        .map(|s| s.contains(&job_id))
        .unwrap_or(false)
}

fn execute_with_failover(
    state: &Arc<Mutex<ClusterState>>,
    cancelled_jobs: &Arc<Mutex<HashSet<u64>>>,
    job_id: u64,
    task_id: u64,
    preferred_idx: usize,
    task: AllowlistedTask,
) -> JxResult<(TaskOutput, u64)> {
    let mut attempts = 0u64;
    let max_attempts = 4u64;

    while attempts < max_attempts {
        if is_job_cancelled(cancelled_jobs, job_id) {
            return Err(JxError::Cancelled);
        }

        let candidates: Vec<(String, Arc<Mutex<RegisteredWorker>>)> = {
            let st = state
                .lock()
                .map_err(|_| JxError::Device("cluster state lock poisoned".into()))?;
            st.workers
                .iter()
                .filter(|(_, w)| w.lock().map(|g| g.healthy).unwrap_or(false))
                .map(|(id, w)| (id.clone(), Arc::clone(w)))
                .collect()
        };

        if candidates.is_empty() {
            return Err(JxError::Device(format!(
                "job {job_id} task {task_id} failed: zero healthy workers remaining for failover"
            )));
        }

        let pick = (preferred_idx + attempts as usize) % candidates.len();
        let (worker_id, worker_arc) = &candidates[pick];

        let exec_outcome = {
            let mut w = worker_arc
                .lock()
                .map_err(|_| JxError::Device("worker lock poisoned".into()))?;
            if !w.healthy {
                Err(JxError::Device("worker marked unhealthy".into()))
            } else {
                let _ = w.stream.get_ref().set_read_timeout(Some(TASK_IO_TIMEOUT));
                let _ = w.stream.get_ref().set_write_timeout(Some(TASK_IO_TIMEOUT));
                w.active_tasks += 1;
                let send_res = write_message(
                    &mut w.stream,
                    &WireMessage::ExecuteTask {
                        job_id,
                        task_id,
                        task: task.clone(),
                    },
                );
                let result = match send_res {
                    Ok(()) => read_until_task_reply(&mut w, job_id, task_id),
                    Err(e) => Err(e),
                };
                w.active_tasks = w.active_tasks.saturating_sub(1);

                match result {
                    Ok(out) => {
                        w.completed_tasks += 1;
                        w.last_heartbeat = Instant::now();
                        Ok(out)
                    }
                    Err(JxError::Cancelled) => {
                        w.last_heartbeat = Instant::now();
                        Err(JxError::Cancelled)
                    }
                    Err(e) => {
                        w.failed_tasks += 1;
                        w.healthy = false;
                        Err(e)
                    }
                }
            }
        };

        match exec_outcome {
            Ok(out) => return Ok((out, attempts)),
            Err(JxError::Cancelled) => return Err(JxError::Cancelled),
            Err(err) => {
                if let Ok(mut st) = state.lock() {
                    st.audit_log.push(format!(
                        "FAILOVER job={job_id} task={task_id} dropped_worker={worker_id} reason={err}"
                    ));
                }
                attempts += 1;
            }
        }
    }

    Err(JxError::Device(format!(
        "job {job_id} task {task_id} exhausted retry budget ({max_attempts} attempts)"
    )))
}

fn read_until_task_reply(
    worker: &mut RegisteredWorker,
    job_id: u64,
    task_id: u64,
) -> JxResult<TaskOutput> {
    loop {
        match read_message(&mut worker.stream)? {
            WireMessage::Heartbeat(ping) => {
                worker.last_heartbeat = Instant::now();
                worker.completed_tasks = worker.completed_tasks.max(ping.completed_tasks);
                worker.failed_tasks = worker.failed_tasks.max(ping.failed_tasks);
            }
            WireMessage::TaskResult {
                job_id: rj,
                task_id: rt,
                output,
                ..
            } if rj == job_id && rt == task_id => {
                return Ok(output);
            }
            WireMessage::TaskCancelled {
                job_id: rj,
                task_id: rt,
                ..
            } if rj == job_id && rt == task_id => {
                return Err(JxError::Cancelled);
            }
            WireMessage::TaskError {
                job_id: rj,
                task_id: rt,
                error,
                ..
            } if rj == job_id && rt == task_id => {
                return Err(JxError::Device(format!("remote worker error: {error}")));
            }
            other => {
                return Err(JxError::Device(format!(
                    "unexpected wire message while awaiting task result: {other:?}"
                )));
            }
        }
    }
}

fn build_status_snapshot(
    bind_addr: &str,
    state: &Arc<Mutex<ClusterState>>,
    jobs_completed: u64,
    tasks_reassigned: u64,
) -> ClusterStatusSnapshot {
    let mut workers = Vec::new();
    let mut healthy_workers = 0usize;
    let mut total_logical_cores = 0usize;
    let mut total_memory_budget_bytes = 0u64;

    if let Ok(st) = state.lock() {
        for w_arc in st.workers.values() {
            if let Ok(w) = w_arc.lock() {
                if w.healthy {
                    healthy_workers += 1;
                    total_logical_cores += w.capabilities.logical_cores;
                    total_memory_budget_bytes = total_memory_budget_bytes
                        .saturating_add(w.capabilities.advertised_memory_budget_bytes);
                }
                workers.push(WorkerNodeStatus {
                    worker_id: w.capabilities.worker_id.clone(),
                    peer_addr: w.peer_addr.clone(),
                    architecture: w.capabilities.architecture.clone(),
                    cpu_model: w.capabilities.cpu_model.clone(),
                    logical_cores: w.capabilities.logical_cores,
                    best_simd: w.capabilities.best_simd,
                    memory_budget_bytes: w.capabilities.advertised_memory_budget_bytes,
                    healthy: w.healthy,
                    active_tasks: w.active_tasks,
                    completed_tasks: w.completed_tasks,
                    failed_tasks: w.failed_tasks,
                    last_heartbeat_age_ms: w.last_heartbeat.elapsed().as_millis() as u64,
                });
            }
        }
    }

    ClusterStatusSnapshot {
        coordinator_bind: bind_addr.to_string(),
        mtls_enforced: true,
        total_workers: workers.len(),
        healthy_workers,
        total_logical_cores,
        total_memory_budget_bytes,
        jobs_completed,
        tasks_reassigned_on_failure: tasks_reassigned,
        workers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_dist_transport::{
        build_mtls_client_config, build_mtls_server_config, connect_mtls, ClusterPki,
        WorkerIdentityKey,
    };
    use jxvgpu_dist_worker::{spawn_worker_node, WorkerNodeConfig};

    fn start_two_worker_cluster(
        worker_timeout_ms: u64,
    ) -> (
        ClusterPki,
        ClusterCoordinator,
        jxvgpu_dist_worker::RunningWorker,
        jxvgpu_dist_worker::RunningWorker,
    ) {
        let pki = ClusterPki::generate_cluster_ca("jxvgpu-test").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let worker_a_creds = pki
            .issue_node_cert("worker-a", &["localhost"], false)
            .expect("worker a cert");
        let worker_b_creds = pki
            .issue_node_cert("worker-b", &["localhost"], false)
            .expect("worker b cert");

        let key_a = WorkerIdentityKey::generate("worker-a");
        let key_b = WorkerIdentityKey::generate("worker-b");

        let coord_cfg = CoordinatorConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            heartbeat_interval_ms: 100,
            worker_timeout_ms,
            allowed_worker_pubkeys_hex: Some(vec![key_a.public_key_hex(), key_b.public_key_hex()]),
        };

        let coordinator = ClusterCoordinator::start(
            coord_cfg,
            build_mtls_server_config(&server_creds).expect("server tls"),
        )
        .expect("start coordinator");

        let worker_a = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-a".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 2,
            memory_budget_bytes: 128 * 1024 * 1024,
            identity: key_a,
            tls_client_config: build_mtls_client_config(&worker_a_creds).expect("client a tls"),
        })
        .expect("spawn worker a");

        let worker_b = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-b".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 2,
            memory_budget_bytes: 128 * 1024 * 1024,
            identity: key_b,
            tls_client_config: build_mtls_client_config(&worker_b_creds).expect("client b tls"),
        })
        .expect("spawn worker b");

        coordinator
            .wait_for_workers(2, Duration::from_secs(5))
            .expect("2 workers registered");

        (pki, coordinator, worker_a, worker_b)
    }

    #[test]
    fn multi_worker_distributed_matmul_and_disconnect_failover_recovery() {
        let (_pki, mut coordinator, mut worker_a, mut worker_b) = start_two_worker_cluster(2_000);

        let status = coordinator.status();
        assert!(status.mtls_enforced);
        assert_eq!(status.healthy_workers, 2);

        // 1. Distributed MatMul across both independent mTLS worker nodes
        let (m, k, n) = (32, 24, 16);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();

        let mut ref_c = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    ref_c[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }

        let dist_c = coordinator
            .distributed_matmul_f32(&a, &b, m, k, n)
            .expect("distributed matmul across 2 workers");
        for i in 0..(m * n) {
            assert!((dist_c[i] - ref_c[i]).abs() < 1e-3);
        }

        // 2. Kill worker-a abruptly and verify the coordinator safely detects the disconnect
        // (either via mid-flight failover reassignment or background reaper) and produces exact results.
        worker_a.stop();

        let failover_c = coordinator
            .distributed_matmul_f32(&a, &b, m, k, n)
            .expect("distributed matmul must succeed after worker-a disconnect");
        for i in 0..(m * n) {
            assert!((failover_c[i] - ref_c[i]).abs() < 1e-3);
        }

        let post = coordinator.status();
        assert_eq!(post.healthy_workers, 1);
        assert!(
            post.tasks_reassigned_on_failure >= 1
                || coordinator
                    .audit_log()
                    .iter()
                    .any(|e| e.contains("EXPIRE worker=worker-a")),
            "worker-a disconnect must be handled by failover or proactive reaper"
        );
        assert_eq!(post.jobs_completed, 2);

        worker_b.stop();
        coordinator.stop();
    }

    #[test]
    fn distributed_expanded_kernels_and_live_remote_status() {
        let (pki, mut coordinator, mut worker_a, mut worker_b) = start_two_worker_cluster(2_000);

        let a: Vec<f32> = (0..257).map(|i| (i as f32) * 0.5 - 30.0).collect();
        let b: Vec<f32> = (0..257).map(|i| ((i % 7) as f32) - 3.0).collect();

        let sum = coordinator
            .distributed_vec_add_f32(&a, &b)
            .expect("vec_add");
        let prod = coordinator
            .distributed_vec_mul_f32(&a, &b)
            .expect("vec_mul");
        let dot = coordinator.distributed_dot_f32(&a, &b).expect("dot");
        let red = coordinator.distributed_reduce_sum_f32(&a).expect("reduce");

        let ref_dot: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum();
        let ref_red: f64 = a.iter().map(|&x| x as f64).sum();
        for i in 0..a.len() {
            assert!((sum[i] - (a[i] + b[i])).abs() < 1e-4);
            assert!((prod[i] - (a[i] * b[i])).abs() < 1e-4);
        }
        assert!((dot as f64 - ref_dot).abs() < 1e-1);
        assert!((red as f64 - ref_red).abs() < 1e-1);

        let rows = 6;
        let cols = 16;
        let mat: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.3)
            .collect();
        let w = vec![1.0f32; cols];
        let rms = coordinator
            .distributed_rms_norm_rows_f32(&mat, &w, rows, cols, 1e-5)
            .expect("rms_norm");
        assert_eq!(rms.len(), rows * cols);
        for r in 0..rows {
            let row = &mat[r * cols..(r + 1) * cols];
            let ms = row.iter().map(|&v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ms + 1e-5).sqrt();
            for c in 0..cols {
                assert!((rms[r * cols + c] - row[c] * inv).abs() < 1e-4);
            }
        }

        let sm = coordinator
            .distributed_softmax_rows_f32(&mat, rows, cols)
            .expect("softmax");
        for r in 0..rows {
            let row_sum: f32 = sm[r * cols..(r + 1) * cols].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-4);
        }

        let batch = coordinator
            .distributed_matmul_batch_f32(&[
                (vec![1.0; 16], vec![2.0; 16], 4, 4, 4),
                (vec![3.0; 16], vec![0.5; 16], 4, 4, 4),
            ])
            .expect("matmul batch");
        assert_eq!(batch.len(), 2);
        assert!((batch[0][0] - 8.0).abs() < 1e-4);
        assert!((batch[1][0] - 6.0).abs() < 1e-4);

        // Remote ClusterStatusRequest over mTLS must reflect real live jobs_completed (JXV-H08)
        let observer_creds = pki
            .issue_node_cert("observer", &["localhost"], false)
            .expect("observer cert");
        let mut obs_stream = connect_mtls(
            coordinator.bind_addr(),
            "localhost",
            build_mtls_client_config(&observer_creds).expect("observer tls"),
        )
        .expect("connect observer");
        write_message(&mut obs_stream, &WireMessage::ClusterStatusRequest)
            .expect("send status req");
        match read_message(&mut obs_stream).expect("read status resp") {
            WireMessage::ClusterStatusResponse(snap) => {
                assert_eq!(snap.jobs_completed, 7);
                assert_eq!(snap.healthy_workers, 2);
            }
            other => panic!("unexpected status reply: {other:?}"),
        }

        worker_a.stop();
        worker_b.stop();
        coordinator.stop();
    }

    #[test]
    fn background_reaper_marks_disconnected_idle_worker_unhealthy() {
        let (_pki, mut coordinator, mut worker_a, mut worker_b) = start_two_worker_cluster(400);
        assert_eq!(coordinator.status().healthy_workers, 2);

        worker_a.stop();

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && coordinator.status().healthy_workers > 1 {
            thread::sleep(Duration::from_millis(30));
        }

        assert_eq!(
            coordinator.status().healthy_workers,
            1,
            "background reaper must detect idle worker disconnect without task dispatch"
        );
        assert!(coordinator
            .audit_log()
            .iter()
            .any(|l| l.contains("EXPIRE worker=worker-a")));

        worker_b.stop();
        coordinator.stop();
    }

    #[test]
    fn stalled_raw_tcp_client_cannot_block_legitimate_worker_registration() {
        let pki = ClusterPki::generate_cluster_ca("jxvgpu-dos-test").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let worker_creds = pki
            .issue_node_cert("worker-good", &["localhost"], false)
            .expect("worker cert");
        let key_good = WorkerIdentityKey::generate("worker-good");

        let mut coordinator = ClusterCoordinator::start(
            CoordinatorConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                heartbeat_interval_ms: 150,
                worker_timeout_ms: 2_000,
                allowed_worker_pubkeys_hex: Some(vec![key_good.public_key_hex()]),
            },
            build_mtls_server_config(&server_creds).expect("server tls"),
        )
        .expect("start coordinator");

        // Open 3 stalled raw TCP connections that never send TLS ClientHello (Slowloris probe).
        let _stalled: Vec<TcpStream> = (0..3)
            .map(|_| TcpStream::connect(coordinator.bind_addr()).expect("raw connect"))
            .collect();

        // A legitimate worker must still connect & register immediately (well under HANDSHAKE_TIMEOUT).
        let t0 = Instant::now();
        let mut worker = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-good".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 1,
            memory_budget_bytes: 64 * 1024 * 1024,
            identity: key_good,
            tls_client_config: build_mtls_client_config(&worker_creds).expect("client tls"),
        })
        .expect("legitimate worker must not be blocked by stalled TCP peers");

        coordinator
            .wait_for_workers(1, Duration::from_secs(2))
            .expect("worker registered promptly");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "non-blocking accept took too long: {:?}",
            t0.elapsed()
        );

        worker.stop();
        coordinator.stop();
    }
}
