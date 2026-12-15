use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use jxvgpu_core::{JxError, JxResult};

use crate::task::{QueuedTask, TaskPriority};

/// Bounded 3-tier priority queue (`High` > `Normal` > `Low`) with backpressure enforcement.
pub struct PriorityWorkQueue {
    max_depth: usize,
    current_depth: AtomicUsize,
    sleepers: AtomicUsize,
    queues: Mutex<[VecDeque<QueuedTask>; 3]>,
    not_empty: Condvar,
}

impl PriorityWorkQueue {
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth: max_depth.max(1),
            current_depth: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            queues: Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]),
            not_empty: Condvar::new(),
        }
    }

    pub(crate) fn push(&self, task: QueuedTask) -> JxResult<()> {
        let mut guards = self
            .queues
            .lock()
            .map_err(|_| JxError::Device("priority queue lock poisoned".into()))?;

        let depth = guards[0].len() + guards[1].len() + guards[2].len();
        if depth >= self.max_depth {
            return Err(JxError::ResourceLimitExceeded(format!(
                "scheduler work queue full (depth {depth}/{}) — backpressure active",
                self.max_depth
            )));
        }

        let idx = match task.priority {
            TaskPriority::High => 2,
            TaskPriority::Normal => 1,
            TaskPriority::Low => 0,
        };
        guards[idx].push_back(task);
        self.current_depth.store(depth + 1, Ordering::Release);
        drop(guards);
        self.not_empty.notify_one();
        Ok(())
    }

    pub(crate) fn try_pop(&self) -> Option<QueuedTask> {
        // Lock-free fast path: avoids global Mutex contention while idle workers spin.
        if self.current_depth.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut guards = self.queues.lock().ok()?;
        for idx in [2, 1, 0] {
            if let Some(task) = guards[idx].pop_front() {
                let remaining = guards[0].len() + guards[1].len() + guards[2].len();
                self.current_depth.store(remaining, Ordering::Release);
                return Some(task);
            }
        }
        None
    }

    /// Parks the calling worker only while `should_sleep()` remains true under the queue lock,
    /// eliminating missed-wakeup stalls on lock-free `steal_ring` / `fast_job` submissions.
    pub(crate) fn wait_for_work_if(
        &self,
        should_sleep: impl Fn() -> bool,
        timeout: std::time::Duration,
    ) {
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        if let Ok(guards) = self.queues.lock() {
            if guards[0].is_empty()
                && guards[1].is_empty()
                && guards[2].is_empty()
                && should_sleep()
            {
                let _ = self.not_empty.wait_timeout(guards, timeout);
            }
        }
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
    }

    /// Wakes sleeping workers without acquiring the queue Mutex when all workers are already awake.
    pub fn wake_sleepers(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.queues.lock();
            self.not_empty.notify_all();
        }
    }

    pub fn notify_all(&self) {
        let _guard = self.queues.lock();
        self.not_empty.notify_all();
    }

    pub fn depth(&self) -> usize {
        self.current_depth.load(Ordering::Acquire)
    }

    pub fn max_depth(&self) -> usize {
        self.max_depth
    }
}
