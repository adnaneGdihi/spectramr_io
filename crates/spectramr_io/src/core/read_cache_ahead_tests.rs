//! The hint thread: a submitted job runs off the caller's thread, on the one named thread, which
//! survives a panicking job and is rebuilt in a forked child.

use super::read_cache_ahead::{flush, hold_lock_for_test, stats, submit};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn run_on_hint_thread() -> (Option<String>, std::thread::ThreadId) {
    let (tx, rx) = mpsc::channel();
    submit(Box::new(move || {
        let t = std::thread::current();
        let _ = tx.send((t.name().map(str::to_owned), t.id()));
    }));
    rx.recv_timeout(Duration::from_secs(10))
        .expect("the hint job never ran")
}

#[test]
fn a_hint_runs_on_the_dedicated_thread_not_the_caller() {
    let (name, id) = run_on_hint_thread();
    assert_eq!(name.as_deref(), Some("spectramr-readahead"));
    assert_ne!(id, std::thread::current().id());
}

#[test]
fn every_hint_of_a_process_shares_one_thread() {
    let (_, first) = run_on_hint_thread();
    let (_, second) = run_on_hint_thread();
    assert_eq!(first, second);
}

#[test]
fn a_panicking_hint_is_counted_and_later_hints_still_run() {
    let before = stats().2;
    submit(Box::new(|| panic!("planted hint panic")));
    let (tx, rx) = mpsc::channel();
    submit(Box::new(move || {
        let _ = tx.send(());
    }));
    rx.recv_timeout(Duration::from_secs(10))
        .expect("a hint after a panicking one never ran");
    assert!(stats().2 > before, "the panicking hint was not counted");
}

#[test]
fn flush_waits_for_every_earlier_hint() {
    let (tx, rx) = mpsc::channel();
    submit(Box::new(move || {
        std::thread::sleep(Duration::from_millis(50));
        let _ = tx.send(());
    }));
    flush();
    assert!(
        rx.try_recv().is_ok(),
        "flush returned before an earlier hint ran"
    );
}

/// A fork while another thread holds the hint lock: the child must not inherit it held.
#[test]
fn a_child_forked_while_the_hint_lock_is_held_can_submit() {
    submit(Box::new(|| {})); // the hint thread exists and the fork handlers are registered
    let (held_tx, held_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let g = hold_lock_for_test();
        held_tx.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        drop(g);
    });
    held_rx.recv().unwrap();
    // SAFETY: the child submits one job, waits for it with a timeout and leaves through `_exit`,
    // running no destructor or test-harness code.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        let (tx, rx) = mpsc::channel();
        submit(Box::new(move || {
            let _ = tx.send(());
        }));
        let ran = rx.recv_timeout(Duration::from_secs(10)).is_ok();
        // SAFETY: `_exit` has no precondition.
        unsafe { libc::_exit(i32::from(!ran)) };
    }
    holder.join().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut status = 0;
    loop {
        // SAFETY: `pid` is this process's child and `status` is a valid out pointer.
        let r = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if r == pid {
            break;
        }
        if Instant::now() > deadline {
            // SAFETY: `pid` is this test's own child.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, &mut status, 0);
            }
            panic!("the forked child deadlocked on the inherited hint lock");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(libc::WIFEXITED(status), "the child did not exit");
    assert_eq!(libc::WEXITSTATUS(status), 0, "the child's hint never ran");
}

/// Submit cost and drain throughput of no-op jobs (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn bench_submit() {
    const N: usize = 200_000;
    let mut med = Vec::new();
    let mut rate = Vec::new();
    for _ in 0..7 {
        let t0 = std::time::Instant::now();
        let mut per = Vec::with_capacity(N);
        for _ in 0..N {
            let t = std::time::Instant::now();
            submit(Box::new(|| super::read_cache_ahead::hint(|| Ok(0))));
            per.push(t.elapsed().as_nanos() as u64);
        }
        let (tx, rx) = mpsc::channel();
        submit(Box::new(move || {
            let _ = tx.send(());
        }));
        rx.recv().unwrap();
        rate.push(N as f64 / t0.elapsed().as_secs_f64());
        per.sort_unstable();
        med.push(per[N / 2]);
    }
    med.sort_unstable();
    rate.sort_by(f64::total_cmp);
    println!("BENCH submit median ns {:?} | jobs/s {:?}", med, rate);
}
