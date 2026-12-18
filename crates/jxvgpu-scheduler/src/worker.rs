use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_deque::Worker;
use jxvgpu_core::{JxError, JxResult};

use crate::affinity::pin_current_thread_to_core;
use crate::policy::SchedulerConfig;
use crate::task::{QueuedTask, TaskReceipt, TaskStatus};
use crate::work_queue::PriorityWorkQueue;
use crate::work_stealing::WorkStealingRing;

/// Static-partition, zero-allocation fork-join job descriptor.
///
/// SAFETY invariant: `fn_ptr` is only dereferenced by workers after observing a new `generation`
/// (`Acquire`) and before decrementing `remaining` (`AcqRel`). The caller holds `dispatch_lock`
/// and waits inside an RAII `Drop` guard until `remaining == 0` before releasing `fn_ptr`.
#[derive(Clone, Copy)]
pub(crate) struct ForkJoinPayload {
    pub total_items: usize,
    pub step: usize,
    pub worker_chunks: usize,
    pub fn_ptr: *const (),
    pub trampoline: fn(*const (), usize, usize) -> JxResult<()>,
}

impl Default for ForkJoinPayload {
    fn default() -> Self {
        fn noop(_: *const (), _: usize, _: usize) -> JxResult<()> {
            Ok(())
        }
        Self {
            total_items: 0,
            step: 1,
            worker_chunks: 0,
            fn_ptr: std::ptr::null(),
            trampoline: noop,
        }
    }
}

pub(crate) struct ForkJoinSlot {
    pub dispatch_lock: Mutex<()>,
    pub generation: AtomicU64,
    pub remaining: AtomicUsize,
    /// Number of fork-join-participating workers (`0..num_workers-1`) currently parked in wait_for_work_if.
    /// Excluded for worker `num_workers - 1` so it stays parked without triggering `wake_sleepers()` syscalls.
    pub fj_sleepers: AtomicUsize,
    pub payload: UnsafeCell<ForkJoinPayload>,
    pub first_err: Mutex<Option<JxError>>,
    pub done_mu: Mutex<()>,
    pub done_cvar: Condvar,
}

// SAFETY: Synchronized via `dispatch_lock` (single writer) and `generation`/`remaining`
// `SeqCst`/`AcqRel` release-acquire barriers.
unsafe impl Send for ForkJoinSlot {}
unsafe impl Sync for ForkJoinSlot {}

impl ForkJoinSlot {
    pub fn new() -> Self {
        Self {
            dispatch_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            fj_sleepers: AtomicUsize::new(0),
            payload: UnsafeCell::new(ForkJoinPayload::default()),
            first_err: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cvar: Condvar::new(),
        }
    }

    #[inline]
    pub fn try_run_worker(&self, worker_index: usize, local_gen: &mut u64) -> bool {
        let cur_gen = self.generation.load(Ordering::Acquire);
        if cur_gen == *local_gen {
            return false;
        }
        *local_gen = cur_gen;
        // SAFETY: `cur_gen` was published with `SeqCst` after writing `self.payload`, and the
        // caller will not overwrite `self.payload` until `remaining == 0`.
        let p = unsafe { *self.payload.get() };
        if worker_index >= p.worker_chunks {
            // Non-participating worker: do not reset idle_spins so it stays parked instead of
            // competing for physical cores with the calling thread + participating workers.
            return false;
        }
        let chunk_idx = worker_index + 1;
        let start = chunk_idx * p.step;
        let end = (start + p.step).min(p.total_items);
        let outcome = catch_unwind(AssertUnwindSafe(|| (p.trampoline)(p.fn_ptr, start, end)));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if let Ok(mut slot) = self.first_err.lock() {
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                }
            }
            Err(_) => {
                if let Ok(mut slot) = self.first_err.lock() {
                    if slot.is_none() {
                        *slot = Some(JxError::Device(
                            "parallel_for worker panicked during execution".into(),
                        ));
                    }
                }
            }
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Wake caller if it parked on `done_cvar` after spinning.
            let _g = self.done_mu.lock();
            self.done_cvar.notify_one();
        }
        true
    }
}

pub(crate) struct SharedWorkerContext {
    pub config: SchedulerConfig,
    pub priority_queue: Arc<PriorityWorkQueue>,
    pub steal_ring: WorkStealingRing<QueuedTask>,
    pub fork_join: ForkJoinSlot,
    pub queued_tasks: AtomicUsize,
    pub shutdown: AtomicBool,
    pub active_workers: AtomicUsize,
    pub completed_tasks: AtomicU64,
    pub failed_tasks: AtomicU64,
    pub cancelled_tasks: AtomicU64,
}

pub(crate) fn spawn_worker_thread(
    worker_index: usize,
    local_deque: Worker<QueuedTask>,
    ctx: Arc<SharedWorkerContext>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name(format!("jxvgpu-worker-{worker_index}"))
        .spawn(move || {
            if ctx.config.enable_core_affinity {
                let _ = pin_current_thread_to_core(worker_index);
            }

            let participates_in_fj = worker_index + 1 < ctx.config.num_workers;
            let spin_limit = if participates_in_fj {
                ctx.config.spin_iters()
            } else {
                0
            };
            let mut idle_spins = 0u32;
            // Must start at 0 (not load current generation) so a slow-starting OS worker thread
            // never misses a `parallel_for` dispatched immediately after `ParallelExecutor::new()`.
            let mut local_fj_gen = 0u64;

            while !ctx.shutdown.load(Ordering::Acquire) {
                if participates_in_fj
                    && ctx
                        .fork_join
                        .try_run_worker(worker_index, &mut local_fj_gen)
                {
                    idle_spins = 0;
                    continue;
                }

                let next_task = ctx
                    .priority_queue
                    .try_pop()
                    .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index));

                if let Some(task) = next_task {
                    ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                    idle_spins = 0;
                    execute_task(worker_index, task, &ctx);
                } else if idle_spins < spin_limit {
                    idle_spins += 1;
                    std::hint::spin_loop();
                } else {
                    if participates_in_fj {
                        ctx.fork_join.fj_sleepers.fetch_add(1, Ordering::SeqCst);
                    }
                    ctx.priority_queue.wait_for_work_if(
                        || {
                            !ctx.shutdown.load(Ordering::Acquire)
                                && ctx.queued_tasks.load(Ordering::SeqCst) == 0
                                && (!participates_in_fj
                                    || ctx.fork_join.generation.load(Ordering::SeqCst)
                                        == local_fj_gen)
                        },
                        Duration::from_millis(2),
                    );
                    if participates_in_fj {
                        ctx.fork_join.fj_sleepers.fetch_sub(1, Ordering::SeqCst);
                    }
                    idle_spins = 0;
                }
            }

            // Drain any in-flight fork-join generation and queued tasks on shutdown so callers never hang.
            if participates_in_fj {
                ctx.fork_join
                    .try_run_worker(worker_index, &mut local_fj_gen);
            }
            while let Some(task) = ctx
                .priority_queue
                .try_pop()
                .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index))
            {
                ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                execute_task(worker_index, task, &ctx);
            }
        })
        .expect("failed to spawn jxvgpu worker thread")
}

fn execute_task(worker_index: usize, task: QueuedTask, ctx: &SharedWorkerContext) {
    let queue_wait_us = task.enqueued_at.elapsed().as_micros() as u64;

    if task.handle.cancellation_token().is_cancelled() {
        ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
        task.handle.complete(TaskReceipt {
            id: task.id,
            name: task.name,
            priority: task.priority,
            status: TaskStatus::Cancelled,
            queue_wait_us,
            execution_us: 0,
            worker_index,
            error: Some("cancelled before execution".to_string()),
        });
        return;
    }

    if let Some(limit) = task.timeout {
        if task.enqueued_at.elapsed() > limit {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            task.handle.complete(TaskReceipt {
                id: task.id,
                name: task.name,
                priority: task.priority,
                status: TaskStatus::TimedOut,
                queue_wait_us,
                execution_us: 0,
                worker_index,
                error: Some("timed out while waiting in queue".to_string()),
            });
            return;
        }
    }

    ctx.active_workers.fetch_add(1, Ordering::Relaxed);
    task.handle.mark_running();
    let started = Instant::now();
    let token = task.handle.cancellation_token().clone();

    let outcome = catch_unwind(AssertUnwindSafe(|| (task.job)(&token)));
    let execution_us = started.elapsed().as_micros() as u64;
    ctx.active_workers.fetch_sub(1, Ordering::Relaxed);

    let timed_out = task.timeout.is_some_and(|limit| started.elapsed() > limit);

    let (status, error) = match outcome {
        Ok(Ok(())) if token.is_cancelled() => {
            ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Cancelled,
                Some("cancelled during execution".to_string()),
            )
        }
        Ok(Ok(())) if timed_out => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::TimedOut,
                Some("exceeded execution timeout".to_string()),
            )
        }
        Ok(Ok(())) => {
            ctx.completed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Completed, None)
        }
        Ok(Err(e)) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Failed, Some(e.to_string()))
        }
        Err(_) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Failed,
                Some("task panicked during execution".to_string()),
            )
        }
    };

    task.handle.complete(TaskReceipt {
        id: task.id,
        name: task.name,
        priority: task.priority,
        status,
        queue_wait_us,
        execution_us,
        worker_index,
        error,
    });
}
