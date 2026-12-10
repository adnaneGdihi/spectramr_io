use super::queue::{Fill, Queue};
use crate::core::error::Error;
use crate::rng::scope::Missing;

fn fill(max_length: usize, num_subjects: usize, shuffle: bool) -> Fill {
    Fill {
        num_subjects,
        root: Ok("7".into()),
        max_length,
        shuffle,
    }
}

/// Visits of `per` patches named `subject * 10 + k`, in subject passes of `subjects`.
fn visits(per: usize, subjects: usize) -> impl FnMut() -> Result<(Vec<u32>, i64), String> {
    let mut n = 0usize;
    move || {
        let (pass, s) = ((n / subjects) as i64, n % subjects);
        n += 1;
        Ok(((0..per).map(|k| (s * 10 + k) as u32).collect(), pass))
    }
}

fn pop_all(q: &mut Queue<u32>) -> Vec<u32> {
    std::iter::from_fn(|| q.patches.pop()).collect()
}

#[test]
fn an_unshuffled_fill_pops_in_visit_order_and_carries_the_cut_visit() {
    let mut q = Queue::default();
    let mut next = visits(3, 4);
    q.refill(fill(5, 4, false), &mut next, |e: Error| e.to_string())
        .unwrap();
    assert_eq!(pop_all(&mut q), [0, 1, 2, 10, 11]);
    assert_eq!(q.carry, [12]);
    assert_eq!((q.sampled, q.subject_pass, q.fill_index), (2, 0, 1));
    q.refill(fill(5, 4, false), &mut next, |e: Error| e.to_string())
        .unwrap();
    assert_eq!(pop_all(&mut q), [12, 20, 21, 22, 30]);
    assert_eq!(q.carry, [31, 32]);
}

#[test]
fn a_fill_stops_at_the_end_of_the_subject_pass_and_a_new_pass_restarts_the_count() {
    let mut q = Queue::default();
    let mut next = visits(1, 2);
    q.refill(fill(10, 2, false), &mut next, |e: Error| e.to_string())
        .unwrap();
    assert_eq!(pop_all(&mut q), [0, 10]);
    assert_eq!((q.sampled, q.subject_pass), (2, 0));
    q.refill(fill(10, 2, false), &mut next, |e: Error| e.to_string())
        .unwrap();
    assert_eq!((q.sampled, q.subject_pass), (2, 1));
}

#[test]
fn a_shuffled_fill_is_a_permutation_keyed_by_root_and_fill() {
    let run = |root: &str| {
        let mut q = Queue::default();
        let how = Fill {
            root: Ok(root.into()),
            ..fill(8, 4, true)
        };
        q.refill(how, visits(2, 4), |e: Error| e.to_string())
            .unwrap();
        pop_all(&mut q)
    };
    let (a, b) = (run("7"), run("7"));
    assert_eq!(a, b);
    let mut sorted = a.clone();
    sorted.sort();
    assert_eq!(sorted, [0, 1, 10, 11, 20, 21, 30, 31]);
    assert_ne!(a, [0, 1, 10, 11, 20, 21, 30, 31]);
    assert_ne!(a, run("8"));
}

#[test]
fn a_shuffle_without_a_root_raises_and_a_visit_error_passes_through() {
    let mut q: Queue<u32> = Queue::default();
    let how = Fill {
        root: Err(Missing::Root),
        ..fill(2, 1, true)
    };
    assert!(
        q.refill(how, visits(1, 1), |e: Error| e.to_string())
            .is_err()
    );
    let mut q: Queue<u32> = Queue::default();
    let r = q.refill(
        fill(2, 1, false),
        || Err("boom".to_string()),
        |e: Error| e.to_string(),
    );
    assert_eq!(r, Err("boom".to_string()));
}
