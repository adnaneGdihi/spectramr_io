//! The loader's pass and the item path's batch loop.
//!
//! [`Pass`] runs `job(k)` for `k in 0..jobs` on `workers` threads (0: on the consumer's thread)
//! over `core::scoped_par::Ordered`: jobs are claimed in index order, results come back in index
//! order, at most `window` ahead of the consumer, and a failing job ends the pass after every
//! earlier result. [`batch`] is one job of the item path: every sample of the batch is lifted
//! under one [`ItemPath::enter`] (the binding takes the GIL once per batch there), each sample's
//! chain then runs in batch order, and [`ItemPath::finish`] makes the batch from the hosts.
//! The first error ends the batch; the sample it names is the first that failed in that order.

use super::super::core::scoped_par::{Ordered, Panicked, Stalled};
use std::time::Duration;

/// One loader pass (see the module doc). Peak memory: `window` results plus each worker's job.
pub struct Pass<O, E> {
    pool: Ordered<O, E>,
}

impl<O: Send + 'static, E: Send + From<Panicked> + 'static> Pass<O, E> {
    /// Start the pass's threads.
    pub fn start(
        jobs: usize,
        workers: usize,
        window: usize,
        job: impl Fn(usize) -> Result<O, E> + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        Ordered::new(jobs, workers, window, job).map(|pool| Pass { pool })
    }
}

impl<O, E: From<Panicked>> Pass<O, E> {
    /// The process that started the threads; a forked child has none of them.
    pub fn pid(&self) -> u32 {
        self.pool.pid()
    }

    /// The next result in job order; `None` once the pass is done, failed or shut down.
    pub fn recv(&mut self) -> Option<Result<O, E>> {
        self.pool.recv()
    }

    /// [`Pass::recv`], waiting at most `timeout` for a worker's result.
    pub fn recv_within(
        &mut self,
        timeout: Option<Duration>,
    ) -> std::result::Result<Option<Result<O, E>>, Stalled> {
        self.pool.recv_within(timeout)
    }
}

impl<O, E> Pass<O, E> {
    /// Stop claiming jobs and join the threads (a running job finishes first).
    pub fn shutdown(&mut self) {
        self.pool.shutdown();
    }

    /// Stop claiming jobs and detach the threads unjoined (after a stall).
    pub fn abandon(&mut self) {
        self.pool.abandon();
    }
}

/// What one sample of the item path is: the binding implements it, [`batch`] drives it.
pub trait ItemPath: Send + Sync {
    /// One sample on its way through the batch (its subject and draw context).
    type Host<'a>
    where
        Self: 'a;
    type Out;
    type Err;

    /// Run `f` with the binding's lock held once for all of it (the GIL); `lift` takes it again
    /// cheaply inside.
    fn enter<R>(&self, f: impl FnOnce() -> R) -> R;

    /// Sample `i`'s host, ready for its chain.
    fn lift(&self, i: usize) -> Result<Self::Host<'_>, Self::Err>;

    /// Sample `i`'s chain on its host.
    fn run(&self, i: usize, host: &mut Self::Host<'_>) -> Result<(), Self::Err>;

    /// The batch of samples `idx` from their hosts, in the same order.
    fn finish(&self, idx: &[usize], hosts: Vec<Self::Host<'_>>) -> Result<Self::Out, Self::Err>;
}

/// The batch of samples `idx`: lift each, run each chain, finish (see the module doc). The error
/// is the first failing sample's in index order, whichever step failed: lifts stop at the first
/// failing one, and the chains of the samples before it still run.
pub fn batch<P: ItemPath>(path: &P, idx: &[usize]) -> Result<P::Out, P::Err> {
    let mut hosts = Vec::with_capacity(idx.len());
    let lift_error = path.enter(|| {
        for &i in idx {
            match path.lift(i) {
                Ok(host) => hosts.push(host),
                Err(e) => return Some(e),
            }
        }
        None
    });
    for (&i, host) in idx.iter().zip(hosts.iter_mut()) {
        path.run(i, host)?;
    }
    match lift_error {
        Some(e) => Err(e),
        None => path.finish(idx, hosts),
    }
}
