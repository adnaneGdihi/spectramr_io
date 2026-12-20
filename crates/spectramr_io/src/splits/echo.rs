//! The resolved strategy and post steps as JSON values, defaults visible, for the provenance a
//! split stamps: a run's split reproduces from this and the seed.

use super::super::core::py_json::{Value, float_repr};
use super::loo::{Axis, Dest, HeldOut};
use super::presplit::PreSplit;
use super::strategy::{Post, SplitStrategy};

fn s(x: &str) -> Value {
    Value::Str(x.to_owned())
}

fn u(n: u64) -> Value {
    Value::Num(n as f64, n.to_string())
}

fn f(x: f64) -> Value {
    let mut t = String::new();
    // A fraction that reached `validate` is finite; any other prints as null.
    if float_repr(x, &mut t).is_err() {
        return Value::Null;
    }
    Value::Num(x, t)
}

fn list(v: &[&str]) -> Value {
    Value::Arr(v.iter().map(|x| s(x)).collect())
}

fn obj(items: Vec<(&str, Value)>) -> Value {
    Value::Obj(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

pub fn strategy(st: &SplitStrategy<'_>) -> Value {
    match st {
        SplitStrategy::Random {
            val_fraction,
            test_fraction,
            group_by_identity,
        } => obj(vec![
            ("kind", s("random")),
            ("val_fraction", f(*val_fraction)),
            ("test_fraction", f(*test_fraction)),
            ("group_by_identity", Value::Bool(*group_by_identity)),
        ]),
        SplitStrategy::PreSplit(p, sites) => {
            let allow = Value::Bool(p.allows_overlap());
            let mut items = vec![("kind", s("pre_split"))];
            match p {
                PreSplit::Hints => items.push(("by", s("hints"))),
                PreSplit::Ids { val, test } => {
                    items.extend([("by", s("ids")), ("val", list(val)), ("test", list(test))])
                }
                PreSplit::Subjects { val, test } => items.extend([
                    ("by", s("subjects")),
                    ("val", list(val)),
                    ("test", list(test)),
                ]),
                PreSplit::Indices { val, test, .. } => {
                    let n = |v: &[usize]| Value::Arr(v.iter().map(|&i| u(i as u64)).collect());
                    items.extend([("by", s("indices")), ("val", n(val)), ("test", n(test))]);
                }
            }
            items.extend([
                ("allow_overlap", allow),
                ("test_sites", list(sites.test)),
                ("train_sites", list(sites.train)),
            ]);
            obj(items)
        }
        SplitStrategy::LeaveOneOut(l) => {
            let axis = match l.knobs.axis {
                Axis::Site => "site",
                Axis::Subject => "subject",
                Axis::Contrast => "contrast",
            };
            let held = match &l.held_out {
                HeldOut::Values(v) => list(v),
                HeldOut::Fold(k) => obj(vec![("fold", u(*k as u64))]),
            };
            let dest = match l.knobs.dest {
                Dest::HeldToVal => obj(vec![("held_to", s("val"))]),
                Dest::HeldToTest {
                    val_fraction,
                    group_by_identity,
                } => obj(vec![
                    ("held_to", s("test")),
                    ("val_fraction", f(val_fraction)),
                    ("group_by_identity", Value::Bool(group_by_identity)),
                ]),
            };
            obj(vec![
                ("kind", s("leave_one_out")),
                ("axis", s(axis)),
                ("held_out", held),
                ("dest", dest),
                ("test_values", list(l.test_values)),
                ("train_values", list(l.train_values)),
            ])
        }
    }
}

pub fn post(p: &Post) -> Value {
    let few = p.few_shot.map_or(Value::Null, |(n, seed)| {
        Value::Arr(vec![Value::Num(n as f64, n.to_string()), u(seed)])
    });
    let cap = |c: Option<usize>| c.map_or(Value::Null, |n| u(n as u64));
    obj(vec![
        ("few_shot", few),
        (
            "caps",
            obj(vec![
                ("train", cap(p.caps[0])),
                ("val", cap(p.caps[1])),
                ("test", cap(p.caps[2])),
            ]),
        ),
    ])
}
