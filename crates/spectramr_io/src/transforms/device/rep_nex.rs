//! `RepetitionAverage` and `RepetitionTarget` on a batch: every output is an ordered sum of
//! served repetitions, each taken as is or phase-aligned onto the input, then optionally times a
//! scale (`kernels::repetition`: `mean`, `phase_aligned_mean`, `target::value`, `rep_extras`).
//!
//! A group is one stack `(B, N S, C, H, W)`: `voff[b][j]` is the complex offset of item `b`'s
//! served position `j` (its load position `p_order[j]`). A combo is one output slab: per item an
//! ordered list of terms `(j, aligned)` and a scale (`NaN`: none), written at `part_off +
//! s * slice_stride + (c, h, w)` within the item (the n2n stack's parts and layouts). The
//! decisions come from each item's stamps through the host's own readers (`rep_decision`,
//! `rep_group`), so the texts are the host's.
//!
//! Params: `[real (0 f32, 1 f64), groups]`, per group `[read, n, S, C, L, voff_at, combos]`, per
//! combo `[out, item_stride, slice_stride, part_off, terms_at, scale_at]` (`terms`: `n` int32 per
//! item, `-1` padded, `2 j + aligned`). Tables: three `u64` counts, then the int64 offsets, the
//! int32 terms and the float64 scales, each padded to 8 bytes.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::repetition::{
    CONTEXT, INPUT, LOO, ORDER, PAIR, TARGET, TargetMode, key,
};
use super::super::super::sample::subject::Entry;
use super::super::project::rep_decision::{Decision, decision_of, pair_of};
use super::super::project::rep_group::{SUFFIXES, order_of};
use super::super::project::rep_target::RepetitionTarget;
use super::super::project::repetition::{Merge, RepetitionAverage};
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, has, input, meta};

/// `(served position, aligned)` terms and an optional scale, per item.
type Items = Vec<(Vec<(usize, bool)>, Option<f64>)>;

#[derive(Default)]
struct Enc {
    params: Vec<f64>,
    voff: Vec<i64>,
    terms: Vec<i32>,
    scale: Vec<f64>,
}

impl Enc {
    fn group(&mut self, read: usize, n: usize, [s, c, l]: [usize; 3], voff: &[i64], combos: usize) {
        let at = self.voff.len();
        self.voff.extend(voff);
        self.params
            .extend([read, n, s, c, l, at, combos].map(|v| v as f64));
    }

    fn combo(
        &mut self,
        out: usize,
        n: usize,
        (item, slice, part): (usize, usize, usize),
        it: &Items,
    ) {
        let (ta, sa) = (self.terms.len(), self.scale.len());
        for (t, k) in it {
            let mut row: Vec<i32> = t
                .iter()
                .map(|&(j, a)| (2 * j + usize::from(a)) as i32)
                .collect();
            row.resize(n, -1);
            self.terms.extend(row);
            self.scale.push(k.unwrap_or(f64::NAN));
        }
        self.params
            .extend([out, item, slice, part, ta, sa].map(|v| v as f64));
    }

    fn tables(&self) -> Vec<u8> {
        let mut t = Vec::new();
        for n in [self.voff.len(), self.terms.len(), self.scale.len()] {
            t.extend((n as u64).to_ne_bytes());
        }
        t.extend(self.voff.iter().flat_map(|v| v.to_ne_bytes()));
        t.extend(self.terms.iter().flat_map(|v| v.to_ne_bytes()));
        t.resize(t.len().div_ceil(8) * 8, 0);
        t.extend(self.scale.iter().flat_map(|v| v.to_ne_bytes()));
        t
    }
}

/// `1 / n` rounded to the element type, as `scale_by_count`.
fn recip(n: usize, real: DType) -> f64 {
    let k = 1.0 / n as f64;
    if real == DType::F32 {
        f64::from(k as f32)
    } else {
        k
    }
}

/// A stack's `(real dtype, [B, N S, C, H, W])`.
fn stack(call: &Call, name: &str, k: &str, n: usize) -> Result<(DType, [usize; 5])> {
    let t = input(call, k)?;
    let real = match t.dtype {
        DType::C64 => DType::F32,
        DType::C128 => DType::F64,
        d => return Err(Error::Type(format!("{name}: {k:?} held as {}", d.name()))),
    };
    match t.shape[..] {
        [b, ns, c, h, w] if n > 0 && ns % n == 0 && ns * c * h * w > 0 => {
            Ok((real, [b, ns, c, h, w]))
        }
        _ => Err(Error::Value(format!(
            "{name}: {k:?} {:?} does not hold {n} equal non-empty repetitions (N S, C, H, W)",
            &t.shape[1..]
        ))),
    }
}

fn entry(call: &Call, b: usize, k: &str) -> Option<Entry<'static>> {
    meta(call, b, k).map(|m| Entry::Meta(m.clone()))
}

pub fn average(call: &Call) -> Result<Plan> {
    let st: RepetitionAverage = build(shared_options(call)?.clone())?;
    let bn = batch(call)?;
    let mut n = None;
    for b in 0..bn {
        let v = match meta(call, b, &st.count) {
            Some(Meta::Int(v)) => usize::try_from(*v).ok().filter(|&v| v > 0),
            _ => None,
        };
        let v = v.ok_or_else(|| {
            Error::Value(format!(
                "RepetitionAverage: {:?} must be a positive int stamp",
                st.count
            ))
        })?;
        if n.is_some_and(|m| m != v) {
            return Err(Error::Unsupported(format!(
                "RepetitionAverage: the items of one device call must share {:?}",
                st.count
            )));
        }
        n = Some(v);
    }
    let n = n.ok_or_else(|| Error::Value("RepetitionAverage: no items".into()))?;
    let (real, [_, ns, c, h, w]) = stack(call, "RepetitionAverage", &st.key, n)?;
    let s = ns / n;
    let (rep, item) = (s * c * h * w, ns * c * h * w);
    let mut e = Enc::default();
    e.params
        .extend([f64::from(u8::from(real == DType::F64)), 1.0]);
    let voff: Vec<i64> = (0..bn)
        .flat_map(|b| (0..n).map(move |j| (b * item + j * rep) as i64))
        .collect();
    e.group(0, n, [s, c, h * w], &voff, 1);
    let aligned = st.mode == Merge::PhaseAligned;
    let it: Items = (0..bn)
        .map(|_| ((0..n).map(|j| (j, aligned)).collect(), Some(recip(n, real))))
        .collect();
    e.combo(0, n, (rep, c * h * w, 0), &it);
    let x = input(call, &st.key)?;
    Ok(Plan {
        reads: vec![st.key.clone()],
        outputs: vec![Output {
            key: st.key.clone(),
            shape: vec![bn, s, c, h, w],
            dtype: x.dtype,
        }],
        tables: e.tables(),
        params: e.params,
        ..Plan::default()
    })
}

pub fn target(call: &Call) -> Result<Plan> {
    let st: RepetitionTarget = build(shared_options(call)?.clone())?;
    let (groups, mode, public, extras, combine) = st.parts();
    let bn = batch(call)?;
    let mut served = Vec::new();
    for p in groups {
        if has(call, p) {
            served.push(p.as_str());
        } else if let Some(k) = SUFFIXES
            .iter()
            .map(|x| key(p, x))
            .find(|k| (0..bn).any(|b| meta(call, b, k).is_some()))
        {
            return Err(Error::Value(format!(
                "RepetitionTarget: {k:?} was served without its group {p:?}"
            )));
        }
    }
    if served.is_empty() {
        return Err(Error::Value(format!(
            "RepetitionTarget: none of the groups {groups:?} was served"
        )));
    }
    let mut plan = Plan::default();
    let mut e = Enc::default();
    let mut real = None;
    let mut ngroups = 0;
    let mut body = Vec::new();
    for p in served {
        let orders: Vec<Vec<usize>> = (0..bn)
            .map(|b| {
                order_of(
                    "RepetitionTarget",
                    p,
                    entry(call, b, &key(p, ORDER)).as_ref(),
                )
            })
            .collect::<Result<_>>()?;
        let n = orders[0].len();
        if orders.iter().any(|o| o.len() != n) {
            return Err(Error::Unsupported(format!(
                "RepetitionTarget: the items of {p:?} must serve one count"
            )));
        }
        let (r, [_, ns, c, h, w]) = stack(call, "RepetitionTarget", p, n)?;
        if real.is_some_and(|x| x != r) {
            return Err(Error::Unsupported(
                "RepetitionTarget: the groups of one call must share a dtype".into(),
            ));
        }
        real = Some(r);
        let Some(mode) = mode else {
            return Err(Error::Value(format!(
                "RepetitionTarget: the group {p:?} was served and no target_mode was given"
            )));
        };
        let (s, plane) = (ns / n, c * h * w);
        let (rep, item) = (s * plane, ns * plane);
        let is_public = public == Some(p);
        let mut items = Vec::new();
        for (b, o) in orders.iter().enumerate() {
            let d = decision_of(p, entry(call, b, &key(p, LOO)).as_ref())?;
            let used = matches!(d, Decision::Value { .. });
            let j = pair_of(p, mode, (n, used), entry(call, b, &key(p, PAIR)).as_ref())?;
            items.push((d, j, o));
        }
        let stacked = matches!(items[0].0, Decision::Stack);
        if items
            .iter()
            .any(|i| matches!(i.0, Decision::Stack) != stacked)
        {
            return Err(Error::Unsupported(format!(
                "RepetitionTarget: the items of {p:?} must agree on serving the stack"
            )));
        }
        let read = plan.reads.len();
        plan.reads.push(p.to_owned());
        let voff: Vec<i64> = items
            .iter()
            .enumerate()
            .flat_map(|(b, (_, _, o))| o.iter().map(move |&i| (b * item + i * rep) as i64))
            .collect();
        let x = input(call, p)?;
        let shape = |lead: Vec<usize>| [vec![bn], lead, vec![h, w]].concat();
        let mut combos: Vec<(usize, (usize, usize, usize), Items)> = Vec::new();
        let out = |name: String, sh: Vec<usize>, plan: &mut Plan| {
            plan.outputs.push(Output {
                key: name,
                shape: sh,
                dtype: x.dtype,
            });
            plan.outputs.len() - 1
        };
        let name = |k: &str| {
            if is_public {
                k.to_owned()
            } else {
                key(p, if k == "input" { INPUT } else { TARGET })
            }
        };
        let single =
            |j: usize, a: bool| -> Items { (0..bn).map(|_| (vec![(j, a)], None)).collect() };
        let oi = out(name("input"), shape(vec![s, c]), &mut plan);
        plan.like.push(super::like(&name("input"), p, ""));
        combos.push((oi, (rep, plane, 0), single(0, false)));
        if stacked {
            if !is_public {
                return Err(Error::Value(format!(
                    "RepetitionTarget: the source decided 'stack' for {p:?}, which is not served publicly"
                )));
            }
            let comb = (0..bn)
                .map(|b| match meta(call, b, combine.unwrap_or_default()) {
                    Some(Meta::Bool(v)) => Ok(*v),
                    _ => Err(Error::Value(format!(
                        "RepetitionTarget: the stack's shape needs the bool stamp {:?}",
                        combine.unwrap_or_default()
                    ))),
                })
                .collect::<Result<Vec<bool>>>()?;
            if comb.iter().any(|&v| v != comb[0]) {
                return Err(Error::Unsupported(
                    "RepetitionTarget: the items must agree on combine".into(),
                ));
            }
            let parts = if mode.is_split() { 1 } else { n };
            let (sh, slice) = if comb[0] {
                (vec![parts * s, c], plane)
            } else {
                (vec![s, parts * c], parts * plane)
            };
            let o = out("kspace_reps".into(), shape(sh), &mut plan);
            plan.like.push(super::like("kspace_reps", p, ""));
            for q in 0..parts {
                let off = if comb[0] { q * rep } else { q * plane };
                combos.push((o, (parts * rep, slice, off), single(q, q > 0)));
            }
        } else {
            let mut it = Items::new();
            for (d, j, _) in &items {
                it.push(match *d {
                    Decision::Input => (vec![(0, false)], None),
                    Decision::Stack => unreachable!(),
                    Decision::Value { exclude } => {
                        let min = mode.loo_minimum();
                        if (exclude && n < min) || (mode == TargetMode::RepPair && !exclude) {
                            return Err(Error::Value(format!(
                                "RepetitionTarget: the source's decision exclude={exclude} contradicts the {n} \
                                 served repetitions of {p:?} under target_mode={mode:?} (leave-one-out \
                                 needs >= {min}; rep_pair always leaves the input out)"
                            )));
                        }
                        let kept: Vec<usize> = if exclude { (1..n).collect() } else { (0..n).collect() };
                        match mode {
                            TargetMode::RepPair => (vec![(*j, true)], None),
                            TargetMode::ComplexMean if kept.len() == 1 => (vec![(kept[0], false)], None),
                            TargetMode::ComplexMean => (kept.iter().map(|&k| (k, false)).collect(), Some(recip(kept.len(), r))),
                            _ => (kept.iter().map(|&k| (k, true)).collect(), Some(recip(kept.len(), r))),
                        }
                    }
                });
            }
            let o = out(name("target"), shape(vec![s, c]), &mut plan);
            plan.like.push(super::like(&name("target"), p, ""));
            combos.push((o, (rep, plane, 0), it));
        }
        if is_public {
            let zeros = || -> Items { (0..bn).map(|_| (Vec::new(), None)).collect() };
            let mut more: Vec<(&str, Items)> = Vec::new();
            if extras.alt {
                let it = items.iter().map(|(_, _, o)| {
                    (
                        vec![(
                            o.iter().position(|&i| i == (o[0] + 1) % n).unwrap_or(0),
                            true,
                        )],
                        None,
                    )
                });
                more.push(("input_alt", it.collect()));
            }
            if extras.heldout {
                more.push(("heldout_a", single(n - 1, true)));
                more.push(("heldout_b", if n >= 3 { single(1, true) } else { zeros() }));
            }
            if extras.target_alt {
                more.push(("target_alt", if n >= 3 { single(2, true) } else { zeros() }));
            }
            for (k, it) in more {
                let o = out(k.into(), shape(vec![s, c]), &mut plan);
                plan.like.push(super::like(k, p, ""));
                combos.push((o, (rep, plane, 0), it));
            }
        }
        body.push((read, n, [s, c, h * w], voff, combos));
        for k in [
            p.to_owned(),
            key(p, ORDER),
            key(p, CONTEXT),
            key(p, LOO),
            key(p, PAIR),
        ] {
            plan.drops.push(k);
        }
        ngroups += 1;
    }
    let real = real.unwrap_or(DType::F32);
    e.params
        .extend([f64::from(u8::from(real == DType::F64)), ngroups as f64]);
    for (read, n, dims, voff, combos) in body {
        e.group(read, n, dims, &voff, combos.len());
        for (o, strides, it) in &combos {
            e.combo(*o, n, *strides, it);
        }
    }
    plan.tables = e.tables();
    plan.params = e.params;
    Ok(plan)
}
