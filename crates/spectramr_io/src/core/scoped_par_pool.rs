//! [`Ordered`]: the worker threads of one loader pass. Jobs `0..jobs` are claimed in index order by
//! `workers` threads and handed back in index order, whichever thread finished first.
//!
//! - Window: job `k` starts only once `k < consumed + window`, so at most `window` results are
//!   held or in flight ahead of the consumer. Peak memory: `window` results plus each worker's
//!   running job.
//! - Errors: a failing job caps the pass at its index; later jobs never start, earlier ones finish,
//!   and the consumer gets every result before it, then the error, then `None`. A panic is its
//!   job's error ([`Panicked`]).
//! - Shutdown: [`Ordered::shutdown`] (and `Drop`) stops new claims, wakes every waiter and joins
//!   the workers; a job already running finishes first. Nothing is global, so a forked child holds
//!   no workers; [`Ordered::pid`] lets the caller refuse a pass resumed in another process.
//! - `workers == 0` runs each job on the consumer's thread, inside `recv`.
//!
//! Workers set the module's inline flag, so the kernels a job calls do not start threads of their own.

use super::IN_POOL;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// A job that panicked, with its message.
#[derive(Debug)]
pub struct Panicked(pub String);

/// No result arrived within the consumer's timeout.
#[derive(Debug, PartialEq, Eq)]
pub struct Stalled;

type Job<O, E> = dyn Fn(usize) -> Result<O, E> + Send + Sync;

struct State<O, E> {
    claimed: usize,
    consumed: usize,
    limit: usize,
    stop: bool,
    /// Slot `i` holds job `consumed + i` once it is done.
    ready: VecDeque<Option<Result<O, E>>>,
}

struct Shared<O, E> {
    state: Mutex<State<O, E>>,
    wake: Condvar,
    window: usize,
}

impl<O, E> Shared<O, E> {
    fn lock(&self) -> MutexGuard<'_, State<O, E>> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn wait<'a>(&self, g: MutexGuard<'a, State<O, E>>) -> MutexGuard<'a, State<O, E>> {
        self.wake.wait(g).unwrap_or_else(|p| p.into_inner())
    }
}

pub struct Ordered<O, E> {
    shared: Arc<Shared<O, E>>,
    job: Arc<Job<O, E>>,
    workers: Vec<JoinHandle<()>>,
    inline: bool,
    pid: u32,
}

fn run<O, E: From<Panicked>>(job: &Job<O, E>, k: usize) -> Result<O, E> {
    catch_unwind(AssertUnwindSafe(|| job(k))).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a loader job panicked".to_owned());
        Err(E::from(Panicked(msg)))
    })
}

fn work<O, E: From<Panicked>>(shared: &Shared<O, E>, job: &Job<O, E>) {
    IN_POOL.with(|f| f.set(true));
    loop {
        let k = {
            let mut s = shared.lock();
            loop {
                if s.stop || s.claimed >= s.limit {
                    return;
                }
                if s.claimed < s.consumed + shared.window {
                    break;
                }
                s = shared.wait(s);
            }
            s.claimed += 1;
            s.claimed - 1
        };
        let r = run(job, k);
        let mut s = shared.lock();
        if r.is_err() {
            s.limit = s.limit.min(k + 1);
        }
        // The consumer never passes an unfinished job, so `k >= consumed`.
        let at = k - s.consumed;
        while s.ready.len() <= at {
            s.ready.push_back(None);
        }
        s.ready[at] = Some(r);
        drop(s);
        shared.wake.notify_all();
    }
}

impl<O: Send + 'static, E: Send + From<Panicked> + 'static> Ordered<O, E> {
    /// Start `workers` threads over jobs `0..jobs`, at most `window` results ahead.
    pub fn new(
        jobs: usize,
        workers: usize,
        window: usize,
        job: impl Fn(usize) -> Result<O, E> + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let state = State {
            claimed: 0,
            consumed: 0,
            limit: jobs,
            stop: false,
            ready: VecDeque::new(),
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            wake: Condvar::new(),
            window: window.max(workers).max(1),
        });
        let mut pool = Self {
            shared,
            job: Arc::new(job),
            workers: Vec::with_capacity(workers),
            inline: workers == 0,
            pid: std::process::id(),
        };
        for w in 0..workers {
            let (s, j) = (Arc::clone(&pool.shared), Arc::clone(&pool.job));
            match thread::Builder::new()
                .name(format!("spectramr-loader-{w}"))
                .spawn(move || work(&s, &*j))
            {
                Ok(h) => pool.workers.push(h),
                Err(e) => {
                    pool.shutdown();
                    return Err(e);
                }
            }
        }
        Ok(pool)
    }
}

impl<O, E: From<Panicked>> Ordered<O, E> {
    /// The process that started the workers.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// The next result in job order; `None` once the pass is done, failed or shut down.
    pub fn recv(&mut self) -> Option<Result<O, E>> {
        self.recv_within(None).unwrap_or(None)
    }

    /// [`Ordered::recv`], waiting at most `timeout` for the next result from the workers
    /// (`Err(Stalled)`, the pass left as it is); an inline job is never timed out.
    pub fn recv_within(
        &mut self,
        timeout: Option<Duration>,
    ) -> std::result::Result<Option<Result<O, E>>, Stalled> {
        if self.inline {
            let k = {
                let s = self.shared.lock();
                if s.stop || s.consumed >= s.limit {
                    return Ok(None);
                }
                s.consumed
            };
            let r = run(&*self.job, k);
            let mut s = self.shared.lock();
            s.consumed += 1;
            if r.is_err() {
                s.limit = s.consumed;
            }
            return Ok(Some(r));
        }
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut s = self.shared.lock();
        loop {
            if s.stop || s.consumed >= s.limit {
                return Ok(None);
            }
            if let Some(r) = s.ready.front_mut().and_then(Option::take) {
                s.ready.pop_front();
                s.consumed += 1;
                drop(s);
                self.shared.wake.notify_all();
                return Ok(Some(r));
            }
            s = match deadline {
                None => self.shared.wait(s),
                Some(at) => {
                    let left = at.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(Stalled);
                    }
                    let (g, _) = self
                        .shared
                        .wake
                        .wait_timeout(s, left)
                        .unwrap_or_else(|p| p.into_inner());
                    g
                }
            };
        }
    }
}

impl<O, E> Ordered<O, E> {
    /// Stop claiming and detach the workers without joining them: a stalled job may never end,
    /// and it holds only its own handle on the shared state.
    pub fn abandon(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_all();
        self.workers.clear();
    }

    /// Stop claiming, wake every waiter and join the workers (running jobs finish first).
    pub fn shutdown(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_all();
        for h in self.workers.drain(..) {
            // Panics are caught per job, so a join error carries none.
            let _ = h.join();
        }
        self.shared.lock().ready.clear();
    }
}

impl<O, E> Drop for Ordered<O, E> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
#[path = "scoped_par_pool_tests.rs"]
mod tests;
