use super::super::threads;
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum E {
    Bad(usize),
    Panic(String),
}

impl From<Panicked> for E {
    fn from(p: Panicked) -> Self {
        E::Panic(p.0)
    }
}

fn drain(mut p: Ordered<usize, E>) -> Vec<Result<usize, E>> {
    std::iter::from_fn(|| p.recv()).collect()
}

#[test]
fn results_come_back_in_job_order_whoever_finishes_first() {
    for workers in [0, 1, 3, 8] {
        let p = Ordered::new(20, workers, 4, |k| {
            thread::sleep(Duration::from_micros(((20 - k) * 50) as u64));
            Ok::<_, E>(k * k)
        })
        .unwrap();
        let got: Vec<usize> = drain(p).into_iter().map(Result::unwrap).collect();
        assert_eq!(got, (0..20).map(|k| k * k).collect::<Vec<_>>(), "{workers}");
    }
}

#[test]
fn no_job_starts_more_than_window_ahead_of_the_consumer() {
    let started = Arc::new(AtomicUsize::new(0));
    let s = Arc::clone(&started);
    let mut p = Ordered::new(50, 4, 6, move |k| {
        s.fetch_max(k + 1, Ordering::SeqCst);
        Ok::<_, E>(k)
    })
    .unwrap();
    for consumed in 0..50 {
        thread::sleep(Duration::from_micros(200));
        assert!(started.load(Ordering::SeqCst) <= consumed + 6);
        assert_eq!(p.recv().unwrap().unwrap(), consumed);
    }
    assert!(p.recv().is_none());
}

#[test]
fn a_failure_ends_the_pass_after_every_earlier_result() {
    for workers in [0, 2, 5] {
        let p = Ordered::new(30, workers, 8, |k| {
            if k == 11 || k == 17 {
                Err(E::Bad(k))
            } else {
                Ok(k)
            }
        })
        .unwrap();
        let got = drain(p);
        assert_eq!(got.len(), 12, "{workers}");
        assert!(got[..11].iter().enumerate().all(|(k, r)| r == &Ok(k)));
        assert_eq!(got[11], Err(E::Bad(11)));
    }
}

#[test]
fn a_panicking_job_is_that_jobs_error() {
    let p = Ordered::new(4, 2, 2, |k| {
        assert!(k != 2, "job two broke");
        Ok::<_, E>(k)
    })
    .unwrap();
    let got = drain(p);
    assert_eq!(got[2], Err(E::Panic("job two broke".into())));
    assert_eq!(got.len(), 3);
}

#[test]
fn an_abandoned_pass_shuts_down_without_running_every_job() {
    let ran = Arc::new(AtomicUsize::new(0));
    let r = Arc::clone(&ran);
    let mut p = Ordered::new(10_000, 4, 8, move |k| {
        r.fetch_add(1, Ordering::SeqCst);
        thread::sleep(Duration::from_micros(100));
        Ok::<_, E>(k)
    })
    .unwrap();
    assert_eq!(p.recv().unwrap().unwrap(), 0);
    p.shutdown();
    assert!(p.recv().is_none());
    assert!(ran.load(Ordering::SeqCst) <= 1 + 8);
    drop(p);
}

#[test]
fn pool_workers_run_kernels_inline() {
    let p = Ordered::new(3, 2, 2, |_| Ok::<_, E>(threads().unwrap())).unwrap();
    assert!(drain(p).into_iter().all(|r| r == Ok(1)));
}

#[test]
fn a_bounded_receive_reports_a_stall_and_abandon_does_not_wait_for_the_stalled_job() {
    let release = Arc::new(AtomicUsize::new(0));
    let r = Arc::clone(&release);
    let mut p = Ordered::new(3, 2, 2, move |k| {
        if k == 1 {
            while r.load(Ordering::SeqCst) == 0 {
                thread::sleep(Duration::from_millis(5));
            }
        }
        Ok::<_, E>(k)
    })
    .unwrap();
    let wait = Some(Duration::from_millis(50));
    assert_eq!(p.recv_within(wait).unwrap(), Some(Ok(0)));
    assert!(p.recv_within(wait).is_err());
    let started = std::time::Instant::now();
    p.abandon();
    drop(p);
    assert!(started.elapsed() < Duration::from_secs(1));
    release.store(1, Ordering::SeqCst);
}

#[test]
fn a_bounded_receive_returns_every_result_in_time_and_inline_jobs_are_not_timed_out() {
    for workers in [0, 2] {
        let mut p = Ordered::new(4, workers, 2, move |k| {
            if workers == 0 {
                thread::sleep(Duration::from_millis(30));
            }
            Ok::<_, E>(k)
        })
        .unwrap();
        // Inline: a 10 ms bound on 30 ms jobs never fires; threads: a generous bound.
        let wait = Some(Duration::from_millis(if workers == 0 { 10 } else { 2000 }));
        let got: Vec<usize> = std::iter::from_fn(|| p.recv_within(wait).unwrap())
            .map(Result::unwrap)
            .collect();
        assert_eq!(got, vec![0, 1, 2, 3], "{workers}");
    }
}
