//! The hint thread: a submitted job runs off the caller's thread, on the one named thread.

use super::read_cache_ahead::submit;
use std::sync::mpsc;
use std::time::Duration;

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
