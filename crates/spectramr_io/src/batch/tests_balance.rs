use super::balance::{Fault, Plan, Request};
use super::balance_run::{Driver, Emit, Source, Stop};

/// Domain `d` serves `actual[d]` batches per pass, named `d.pass.i`; `declared[d]` is its `len`.
/// Every call is logged, so the order of `start` / `len` / `pull` is part of what is pinned.
struct Fake {
    declared: Vec<usize>,
    actual: Vec<usize>,
    pass: Vec<i32>,
    at: Vec<usize>,
    log: Vec<String>,
}

impl Fake {
    fn new(lens: &[usize]) -> Self {
        Fake {
            declared: lens.to_vec(),
            actual: lens.to_vec(),
            pass: vec![-1; lens.len()],
            at: vec![0; lens.len()],
            log: Vec::new(),
        }
    }
}

impl Source for Fake {
    type Item = String;
    type Err = String;
    fn start(&mut self, d: usize) -> Result<(), String> {
        self.pass[d] += 1;
        self.at[d] = 0;
        self.log.push(format!("start {d}"));
        Ok(())
    }
    fn pull(&mut self, d: usize) -> Result<Option<String>, String> {
        if self.at[d] >= self.actual[d] {
            return Ok(None);
        }
        self.at[d] += 1;
        Ok(Some(format!("{d}.{}.{}", self.pass[d], self.at[d] - 1)))
    }
    fn len(&mut self, d: usize) -> Result<usize, String> {
        self.log.push(format!("len {d}"));
        Ok(self.declared[d])
    }
}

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

fn walk(plan: Plan, src: &mut Fake) -> (Vec<Emit<String>>, Option<Stop<String>>) {
    let mut driver = Driver::new(plan);
    let mut out = Vec::new();
    loop {
        match driver.advance(src) {
            Ok(Some(e)) => out.push(e),
            Ok(None) => return (out, None),
            Err(e) => return (out, Some(e)),
        }
    }
}

fn domains(out: &[Emit<String>]) -> Vec<String> {
    out.iter()
        .map(|e| match e {
            Emit::Domain(d, s) => format!("{d}:{s}"),
            _ => panic!("not a round-robin step"),
        })
        .collect()
}

#[test]
fn round_robin_cycles_the_shorter_loader_for_the_longest_epoch() {
    let mut src = Fake::new(&[2, 3]);
    let (out, stop) = walk(plan("round_robin", &[2, 3], &[], None).unwrap(), &mut src);
    assert!(stop.is_none());
    assert_eq!(
        domains(&out),
        [
            "0:0.0.0", "1:1.0.0", "0:0.0.1", "1:1.0.1", "0:0.1.0", "1:1.0.2"
        ]
    );
    // Both streams start, then both lengths are read, before the first batch.
    assert_eq!(&src.log[..4], ["start 0", "start 1", "len 0", "len 1"]);
    assert_eq!(src.log.iter().filter(|l| l.starts_with("start")).count(), 3);
}

#[test]
fn round_robin_weights_oversample_and_interleave() {
    let p = plan("round_robin", &[2, 2], &[("d0", 1.0), ("d1", 3.0)], None).unwrap();
    assert_eq!(p.schedule, [0, 1, 1, 1]);
    let mut src = Fake::new(&[2, 2]);
    let (out, _) = walk(p, &mut src);
    assert_eq!(
        domains(&out),
        [
            "0:0.0.0", "1:1.0.0", "1:1.0.1", "1:1.1.0", "0:0.0.1", "1:1.1.1", "1:1.2.0", "1:1.2.1"
        ]
    );
}

#[test]
fn stratified_yields_one_batch_per_domain_until_the_shortest_ends() {
    for mode in ["stratified", "concat"] {
        let mut src = Fake::new(&[2, 3]);
        let (out, _) = walk(plan(mode, &[2, 3], &[], None).unwrap(), &mut src);
        assert_eq!(
            out,
            [
                Emit::Composite(vec!["0.0.0".into(), "1.0.0".into()]),
                Emit::Composite(vec!["0.0.1".into(), "1.0.1".into()]),
            ]
        );
    }
}

#[test]
fn a_loader_shorter_than_its_len_stops_the_walk_loudly() {
    let mut src = Fake::new(&[3, 3]);
    src.actual[1] = 1;
    let (out, stop) = walk(plan("stratified", &[3, 3], &[], None).unwrap(), &mut src);
    assert_eq!(out.len(), 1);
    assert_eq!(stop, Some(Stop::Exhausted(1)));
    // After the stop the walk stays finished.
    let mut d = Driver::new(plan("stratified", &[3, 3], &[], None).unwrap());
    let mut src = Fake::new(&[3, 3]);
    src.actual[1] = 0;
    assert!(d.advance(&mut src).is_err());
    assert!(matches!(d.advance(&mut src), Ok(None)));
}

#[test]
fn domain_labelled_epoch_is_the_source_and_the_target_cycles() {
    let mut src = Fake::new(&[3, 1]);
    let (out, _) = walk(
        plan("domain_labelled", &[3, 1], &[], None).unwrap(),
        &mut src,
    );
    assert_eq!(
        out,
        [
            Emit::Merged("0.0.0".into(), "1.0.0".into()),
            Emit::Merged("0.0.1".into(), "1.1.0".into()),
            Emit::Merged("0.0.2".into(), "1.2.0".into()),
        ]
    );
    // The target stream starts first, and no length is read.
    assert_eq!(&src.log[..2], ["start 1", "start 0"]);
    assert!(!src.log.iter().any(|l| l.starts_with("len")));
}

#[test]
fn domain_labelled_with_an_empty_target_fails_and_an_empty_source_is_an_empty_epoch() {
    let mut src = Fake::new(&[2, 0]);
    let (out, stop) = walk(
        plan("domain_labelled", &[2, 0], &[], None).unwrap(),
        &mut src,
    );
    assert!(out.is_empty());
    assert_eq!(stop, Some(Stop::Exhausted(1)));
    let mut src = Fake::new(&[0, 2]);
    let (out, stop) = walk(
        plan("domain_labelled", &[0, 2], &[], None).unwrap(),
        &mut src,
    );
    assert!(out.is_empty() && stop.is_none());
}

#[test]
fn federated_blocks_run_each_client_for_its_local_epochs_in_order() {
    let mut src = Fake::new(&[2, 3]);
    let (out, _) = walk(
        plan("federated_blocks", &[2, 3], &[], Some(2)).unwrap(),
        &mut src,
    );
    let got: Vec<String> = out
        .iter()
        .map(|e| match e {
            Emit::Block { domain, item, end } => format!("{domain}:{item}:{end}"),
            _ => panic!("not a block"),
        })
        .collect();
    assert_eq!(
        got,
        [
            "0:0.0.0:false",
            "0:0.0.1:false",
            "0:0.1.0:false",
            "0:0.1.1:true",
            "1:1.0.0:false",
            "1:1.0.1:false",
            "1:1.0.2:false",
            "1:1.1.0:false",
            "1:1.1.1:false",
            "1:1.1.2:true",
        ]
    );
    // Each client's block length is read when its block starts, not before.
    assert_eq!(&src.log[..4], ["len 0", "start 0", "start 0", "len 1"]);
}

#[test]
fn a_block_end_needs_the_loader_to_serve_exactly_its_len() {
    let mut src = Fake::new(&[2, 2]);
    src.actual[0] = 3;
    let (out, _) = walk(
        plan("federated_blocks", &[2, 2], &[], Some(1)).unwrap(),
        &mut src,
    );
    let ends: Vec<bool> = out
        .iter()
        .filter_map(|e| {
            if let Emit::Block { end, .. } = e {
                Some(*end)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(ends, [false, true, false, false, true]);
}

#[test]
fn chained_announces_each_site_before_its_first_batch_even_when_empty() {
    let mut src = Fake::new(&[1, 0, 2]);
    let (out, _) = walk(Plan::chained(3).unwrap(), &mut src);
    assert_eq!(
        out,
        [
            Emit::Site(0),
            Emit::Item("0.0.0".into()),
            Emit::Site(1),
            Emit::Site(2),
            Emit::Item("2.0.0".into()),
            Emit::Item("2.0.1".into()),
        ]
    );
}
