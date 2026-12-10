use super::run::{ItemPath, Pass, batch};
use crate::core::scoped_par::Panicked;
use std::sync::Mutex;

#[derive(Debug, PartialEq)]
struct E(String);

impl From<Panicked> for E {
    fn from(p: Panicked) -> Self {
        E(p.0)
    }
}

/// Lifts `i` to `10 * i`, runs `+ 1`, finishes by listing; fails at `fail`; logs every call.
#[derive(Default)]
struct Fake {
    fail_lift: Option<usize>,
    fail_run: Option<usize>,
    log: Mutex<Vec<String>>,
}

impl Fake {
    fn note(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
}

impl ItemPath for Fake {
    type Host<'a> = u64;
    type Out = Vec<u64>;
    type Err = E;

    fn enter<R>(&self, f: impl FnOnce() -> R) -> R {
        self.note("enter".into());
        let r = f();
        self.note("leave".into());
        r
    }
    fn lift(&self, i: usize) -> Result<u64, E> {
        self.note(format!("lift {i}"));
        if self.fail_lift == Some(i) {
            return Err(E(format!("lift {i}")));
        }
        Ok(10 * i as u64)
    }
    fn run(&self, i: usize, host: &mut u64) -> Result<(), E> {
        self.note(format!("run {i}"));
        if self.fail_run == Some(i) {
            return Err(E(format!("run {i}")));
        }
        *host += 1;
        Ok(())
    }
    fn finish(&self, idx: &[usize], hosts: Vec<u64>) -> Result<Vec<u64>, E> {
        self.note(format!("finish {idx:?}"));
        Ok(hosts)
    }
}

#[test]
fn a_batch_lifts_under_one_enter_then_runs_then_finishes_in_order() {
    let f = Fake::default();
    assert_eq!(batch(&f, &[3, 1, 2]), Ok(vec![31, 11, 21]));
    let want = [
        "enter",
        "lift 3",
        "lift 1",
        "lift 2",
        "leave",
        "run 3",
        "run 1",
        "run 2",
        "finish [3, 1, 2]",
    ];
    assert_eq!(f.log(), want);
}

#[test]
fn a_failed_lift_stops_the_lifts_runs_the_earlier_chains_and_raises() {
    let f = Fake {
        fail_lift: Some(1),
        ..Fake::default()
    };
    assert_eq!(batch(&f, &[0, 1, 2]), Err(E("lift 1".into())));
    assert_eq!(f.log(), ["enter", "lift 0", "lift 1", "leave", "run 0"]);
}

#[test]
fn an_earlier_failing_chain_wins_over_a_later_failing_lift() {
    let f = Fake {
        fail_lift: Some(1),
        fail_run: Some(0),
        ..Fake::default()
    };
    assert_eq!(batch(&f, &[0, 1, 2]), Err(E("run 0".into())));
}

#[test]
fn a_failed_chain_names_the_first_failing_sample_and_never_finishes() {
    let f = Fake {
        fail_run: Some(2),
        ..Fake::default()
    };
    assert_eq!(batch(&f, &[2, 5]), Err(E("run 2".into())));
    assert!(
        !f.log()
            .iter()
            .any(|s| s.starts_with("finish") || s == "run 5")
    );
}

#[test]
fn a_pass_returns_results_in_job_order_and_ends_at_the_first_error() {
    for workers in [0, 1, 3] {
        let mut p: Pass<usize, E> = Pass::start(6, workers, 2, |k| {
            if k == 4 {
                Err(E("job 4".into()))
            } else {
                Ok(k * k)
            }
        })
        .unwrap();
        assert_eq!(p.pid(), std::process::id());
        let got: Vec<_> = std::iter::from_fn(|| p.recv()).collect();
        let want: Vec<Result<usize, E>> = vec![Ok(0), Ok(1), Ok(4), Ok(9), Err(E("job 4".into()))];
        assert_eq!(got, want, "workers {workers}");
        p.shutdown();
    }
}
