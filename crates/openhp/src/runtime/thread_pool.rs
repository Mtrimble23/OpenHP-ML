//! A pool of worker threads that splits loops into chunks.

use std::any::Any;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::thread::{self, JoinHandle};

const CHUNKS_PER_THREAD: usize = 4;

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    busy: Mutex<()>,
}

struct Shared {
    state: Mutex<State>,
    work_ready: Condvar,
    work_done: Condvar,
    next: AtomicUsize,
}

struct State {
    job: Option<Job>,
    tickets: usize,
    active: usize,
    panic: Option<Box<dyn Any + Send>>,
    stop: bool,
}

#[derive(Clone, Copy)]
struct Job {
    f: *const (dyn Fn(Range<usize>) + Sync + 'static),
    n: usize,
    chunk: usize,
}

unsafe impl Send for Job {}

impl ThreadPool {
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State { job: None, tickets: 0, active: 0, panic: None, stop: false }),
            work_ready: Condvar::new(),
            work_done: Condvar::new(),
            next: AtomicUsize::new(0),
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("openhp-worker-{i}"))
                    .spawn(move || shared.worker_loop())
                    .expect("failed to start a thread-pool worker")
            })
            .collect();
        Self { shared, workers, busy: Mutex::new(()) }
    }

    pub fn global() -> &'static ThreadPool {
        static GLOBAL: OnceLock<ThreadPool> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let threads = std::env::var("OPENHP_NUM_THREADS")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()));
            ThreadPool::new(threads)
        })
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn parallel_for<F>(&self, n: usize, grain: usize, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        self.run(n, grain.max(1), &f);
    }

    pub fn parallel_for_mut<T, F>(&self, data: &mut [T], unit: usize, grain: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        assert!(unit > 0, "parallel_for_mut: unit must be at least 1");
        let len = data.len();
        let base = SendPtr(data.as_mut_ptr());
        self.parallel_for(len.div_ceil(unit), grain, |units| {
            let start = units.start * unit;
            let end = (units.end * unit).min(len);
            let piece = unsafe { std::slice::from_raw_parts_mut(base.get().add(start), end - start) };
            f(start, piece);
        });
    }

    fn run(&self, n: usize, grain: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
        if n == 0 {
            return;
        }
        if self.workers.is_empty() || n <= grain {
            return f(0..n);
        }
        let _busy = match self.busy.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return f(0..n),
        };

        let target_chunks = self.threads() * CHUNKS_PER_THREAD;
        let chunk = grain.max(n.div_ceil(target_chunks));
        let helpers = self.workers.len().min(n.div_ceil(chunk) - 1);

        let f: &(dyn Fn(Range<usize>) + Sync + 'static) = unsafe { std::mem::transmute(f) };
        let job = Job { f, n, chunk };
        {
            let mut state = self.shared.lock();
            state.job = Some(job);
            state.tickets = helpers;
            state.active = helpers;
            self.shared.next.store(0, Ordering::Relaxed);
        }
        for _ in 0..helpers {
            self.shared.work_ready.notify_one();
        }

        let mine = panic::catch_unwind(AssertUnwindSafe(|| self.shared.run_chunks(job)));
        let theirs = self.shared.wait_for_workers();
        if let Err(payload) = mine {
            panic::resume_unwind(payload);
        }
        if let Some(payload) = theirs {
            panic::resume_unwind(payload);
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn worker_loop(&self) {
        loop {
            let job = {
                let mut state = self.lock();
                while !state.stop && state.tickets == 0 {
                    state = self.work_ready.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
                if state.stop {
                    return;
                }
                state.tickets -= 1;
                state.job.expect("a ticket means there is a job")
            };
            let result = panic::catch_unwind(AssertUnwindSafe(|| self.run_chunks(job)));
            let mut state = self.lock();
            if let Err(payload) = result {
                state.panic.get_or_insert(payload);
            }
            state.active -= 1;
            if state.active == 0 {
                self.work_done.notify_one();
            }
        }
    }

    fn run_chunks(&self, job: Job) {
        let f = unsafe { &*job.f };
        loop {
            let start = self.next.fetch_add(job.chunk, Ordering::Relaxed);
            if start >= job.n {
                return;
            }
            f(start..(start + job.chunk).min(job.n));
        }
    }

    fn wait_for_workers(&self) -> Option<Box<dyn Any + Send>> {
        let mut state = self.lock();
        state.active -= state.tickets;
        state.tickets = 0;
        while state.active > 0 {
            state = self.work_done.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.job = None;
        state.panic.take()
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.work_ready.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

struct SendPtr<T>(*mut T);

impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}

impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

// SAFETY: used only to give each thread its own, non-overlapping piece of a
// `&mut [T]` with `T: Send`, as `slice::chunks_mut` would on one thread.
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}