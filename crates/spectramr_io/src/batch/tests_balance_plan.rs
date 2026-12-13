use super::balance::{Fault, Mode, Plan, Request, uniform};

fn names(n: usize) -> Vec<String> {
    (0..n).map(|d| format!("d{d}")).collect()
}

fn plan(
    strategy: &str,
    lens: &[usize],
    w: &[(&str, f64)],
    epochs: Option<i64>,
) -> Result<Plan, Fault> {
    let weights: Vec<(String, f64)> = w.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let req = Request {
        strategy,
        names: &names(lens.len()),
        weights: &weights,
        weights_repr: "{w}",
        local_epochs: epochs,
    };
    Plan::new(&req, lens)
}

#[test]
fn weights_round_half_to_even_and_never_below_one() {
    // Python round(0.5) = 0, round(1.5) = 2, round(2.5) = 2; max(1, .) lifts the zero.
    let p = plan("round_robin", &[1, 1], &[("d0", 0.5), ("d1", 2.5)], None).unwrap();
    assert_eq!(p.schedule, [0, 1, 1]);
    let p = plan("round_robin", &[1, 1], &[("d0", 1.5), ("d1", -4.0)], None).unwrap();
    assert_eq!(p.schedule, [0, 1, 0]);
    assert_eq!(
        plan("round_robin", &[1, 1], &[("d0", f64::NAN)], None).unwrap_err(),
        Fault::Value("cannot convert float NaN to integer".into())
    );
    assert!(matches!(
        plan("round_robin", &[1, 1], &[("d0", f64::INFINITY)], None),
        Err(Fault::Overflow(_))
    ));
}

#[test]
fn lengths_follow_each_mode() {
    let lens = [2, 3];
    assert_eq!(
        plan("round_robin", &lens, &[("d1", 3.0)], None)
            .unwrap()
            .len(&lens),
        3 * 4
    );
    assert_eq!(plan("stratified", &lens, &[], None).unwrap().len(&lens), 2);
    assert_eq!(
        plan("domain_labelled", &lens, &[], None)
            .unwrap()
            .len(&lens),
        2
    );
    assert_eq!(
        plan("federated_blocks", &lens, &[], Some(3))
            .unwrap()
            .len(&lens),
        15
    );
    assert_eq!(Plan::chained(2).unwrap().len(&lens), 5);
}

#[test]
fn constructors_refuse_in_the_owners_order_with_the_owners_words() {
    let v = |r: Result<Plan, Fault>| r.unwrap_err().to_string();
    assert_eq!(
        v(plan("round_robin", &[1], &[], None)),
        "Balancer needs at least 2 loaders; got 1."
    );
    assert!(
        v(plan("nope", &[1, 1], &[], None)).starts_with(
            "Unknown balancing strategy: nope. Must be one of: round_robin, stratified"
        )
    );
    // `local_epochs` is checked before the strategy name, as `build_balancer` does.
    assert_eq!(
        v(plan("nope", &[1, 1], &[], Some(2))),
        "local_epochs=2: only 'federated_blocks' reads it"
    );
    assert_eq!(
        v(plan("round_robin", &[1, 1], &[], Some(2))),
        "local_epochs=2: only 'federated_blocks' reads it"
    );
    assert!(matches!(
        plan("stratified", &[1, 1], &[("d0", 1.0), ("d1", 3.0)], None),
        Err(Fault::Unsupported(m)) if m.contains("differentially oversample")
    ));
    assert!(
        v(plan("domain_labelled", &[1, 1, 1], &[], None))
            .contains("exactly 2 domains; got 3 (['d0', 'd1', 'd2'])")
    );
    assert!(matches!(
        plan("domain_labelled", &[1, 1], &[("d0", 1.0), ("d1", 3.0)], None),
        Err(Fault::Unsupported(m)) if m.contains("non-uniform")
    ));
    // Federated: weights, then local_epochs, then the loader count, then each loader.
    assert!(
        v(plan(
            "federated_blocks",
            &[1],
            &[("d0", 1.0), ("d1", 2.0)],
            None
        ))
        .contains("n_k")
    );
    assert!(v(plan("federated_blocks", &[1, 1], &[], None)).contains("federated_config"));
    assert_eq!(
        v(plan("federated_blocks", &[1], &[], Some(0))),
        "Balancer needs at least 2 loaders; got 1."
    );
    assert_eq!(
        v(plan("federated_blocks", &[1, 1], &[], Some(0))),
        "local_epochs must be >= 1, got 0"
    );
    assert_eq!(
        v(plan("federated_blocks", &[1, 0], &[], Some(1))),
        "client 'd1' has an empty train loader"
    );
    assert_eq!(
        Plan::chained(0).unwrap_err().to_string(),
        "ChainedDomainLoader needs at least one site loader"
    );
}

#[test]
fn uniform_weights_are_judged_against_the_first() {
    let w = |v: &[f64]| v.iter().map(|x| ("k".to_string(), *x)).collect::<Vec<_>>();
    assert!(uniform(&[]) && uniform(&w(&[2.0, 2.0 + 1e-10])));
    assert!(!uniform(&w(&[2.0, 2.0 + 1e-8])) && !uniform(&w(&[f64::NAN, f64::NAN])));
    assert_eq!(Mode::parse("concat"), Some(Mode::Concat));
    assert_eq!(Mode::parse("chained"), None);
}
