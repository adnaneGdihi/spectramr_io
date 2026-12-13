//! The parked worker threads behind every parallel call of [`super`]: one call hands its indices
//! `1..n` to the team and runs index 0 itself, then waits until every index has run.
//!
//! Starting and joining OS threads cost about 20 us each, per parallel region; an op with tens of
//! regions at eight threads spent milliseconds there. The team's threads live for the process and
//! wait on a condition variable between calls, so an idle team costs no CPU.
//!
//! - Scoping: a call borrows its closure from the caller's stack and returns only after the last
//!   index has finished with it, as `thread::scope` did.
//! - Fork: the team is keyed by process id. A forked child, whose copy of the team has no threads,
//!   builds a new one and never touches the old one's locks.
//! - Nesting: an index running on a team thread runs its own parallel calls inline, so a team
//!   thread never waits on the team. Results do not depend on this: every caller's pieces are
//!   independent of how many threads run them.
//! - Panics: the first payload of a call is re-raised on the caller after every index has run.
//! - Floating-point mode: a worker outlives the call that spawned it, so it does not inherit its
//!   caller's MXCSR as a per-call thread does. Each task runs under its caller's control bits
//!   (flush-to-zero, denormals-are-zero, rounding) and puts the thread's back afterwards; otherwise
//!   subnormal results would depend on the process's history, in value and in speed.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread;

thread_local! {
    static ON_TEAM: Cell<bool> = const { Cell::new(false) };
}

type Body = dyn Fn(usize) + Sync;

/// One parallel call, alive on its caller's stack until `done`.
struct Call {
    body: *const Body,
    csr: u32,
    left: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    done: Mutex<bool>,
    finished: Condvar,
}

/// Index `.1` of the call at `.0`.
struct Task(*const Call, usize);

// SAFETY: the call (and the closure it points at) outlives every task naming it, since its caller
// waits for `left == 0` before returning, and the closure is `Sync`.
unsafe impl Send for Task {}

struct Team {
    pid: u32,
    queue: Mutex<Queue>,
    wake: Condvar,
}

#[derive(Default)]
struct Queue {
    tasks: VecDeque<Task>,
    workers: usize,
}

static TEAM: AtomicPtr<Team> = AtomicPtr::new(std::ptr::null_mut());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// This process's team; a team built before a fork is left to leak in the child.
fn team() -> &'static Team {
    let pid = std::process::id();
    loop {
        let cur = TEAM.load(Ordering::Acquire);
        // SAFETY: a published team is never freed.
        if let Some(t) = unsafe { cur.as_ref() }
            && t.pid == pid
        {
            return t;
        }
        let fresh = Box::into_raw(Box::new(Team {
            pid,
            queue: Mutex::default(),
            wake: Condvar::new(),
        }));
        match TEAM.compare_exchange(cur, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: just published, never freed.
            Ok(_) => return unsafe { &*fresh },
            // SAFETY: `fresh` was never published.
            Err(_) => drop(unsafe { Box::from_raw(fresh) }),
        }
    }
}

/// Runs one task and signals its call when it was the last.
fn execute(task: Task) {
    // SAFETY: see `Task`.
    let call = unsafe { &*task.0 };
    let body = unsafe { &*call.body };
    let own = fp_env::get() & fp_env::CONTROL;
    if own != call.csr {
        fp_env::set(call.csr);
    }
    if let Err(p) = catch_unwind(AssertUnwindSafe(|| body(task.1))) {
        lock(&call.panic).get_or_insert(p);
    }
    if own != call.csr {
        fp_env::set(own);
    }
    if call.left.fetch_sub(1, Ordering::AcqRel) == 1 {
        let mut done = lock(&call.done);
        *done = true;
        // Notified under the lock: once it is released this task never touches `call` again.
        call.finished.notify_all();
    }
}

fn worker(team: &'static Team) {
    ON_TEAM.with(|f| f.set(true));
    loop {
        let task = {
            let mut q = lock(&team.queue);
            loop {
                if let Some(t) = q.tasks.pop_front() {
                    break t;
                }
                q = team.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        execute(task);
    }
}

/// `body(i)` for every `i` in `0..n`, index 0 on the calling thread, the rest on the team; inline
/// in order when `n <= 1` or when called from a team thread.
pub(super) fn run<'a>(n: usize, body: &'a (dyn Fn(usize) + Sync + 'a)) {
    if n <= 1 || ON_TEAM.with(Cell::get) {
        (0..n).for_each(body);
        return;
    }
    let team = team();
    // SAFETY: only the lifetime is erased; `run` returns after the last task has used it.
    let erased: *const Body =
        unsafe { std::mem::transmute::<&'a (dyn Fn(usize) + Sync + 'a), &'static Body>(body) };
    let call = Call {
        body: erased,
        csr: fp_env::get() & fp_env::CONTROL,
        left: AtomicUsize::new(n),
        panic: Mutex::new(None),
        done: Mutex::new(false),
        finished: Condvar::new(),
    };
    {
        let mut q = lock(&team.queue);
        while q.workers < n - 1 {
            let spawned = thread::Builder::new()
                .name("spectramr-team".into())
                .spawn(move || worker(team));
            if spawned.is_err() {
                break; // the caller then runs what no thread takes
            }
            q.workers += 1;
        }
        q.tasks.extend((1..n).map(|i| Task(&call, i)));
    }
    for _ in 1..n {
        team.wake.notify_one();
    }
    execute(Task(&call, 0));
    // Help with queued tasks (this call's or another's) instead of sleeping beside them.
    while call.left.load(Ordering::Acquire) > 0 {
        let Some(task) = lock(&team.queue).tasks.pop_front() else {
            break;
        };
        execute(task);
    }
    let mut done = lock(&call.done);
    while !*done {
        done = call
            .finished
            .wait(done)
            .unwrap_or_else(PoisonError::into_inner);
    }
    drop(done);
    if let Some(p) = lock(&call.panic).take() {
        resume_unwind(p);
    }
}

/// The thread's SSE floating-point control and status register (0 off x86_64).
mod fp_env {
    /// MXCSR without its sticky exception flags (bits 0..6).
    pub(super) const CONTROL: u32 = !0x3f;

    #[cfg(target_arch = "x86_64")]
    pub(super) fn get() -> u32 {
        let mut v = 0u32;
        // SAFETY: stmxcsr stores the 32-bit MXCSR to the given stack slot; SSE is baseline x86_64.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags))
        };
        v
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn set(v: u32) {
        // SAFETY: ldmxcsr loads a value that `get` read from a live MXCSR, so no reserved bit is set.
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags)) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(super) fn get() -> u32 {
        0
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(super) fn set(_: u32) {}
}
