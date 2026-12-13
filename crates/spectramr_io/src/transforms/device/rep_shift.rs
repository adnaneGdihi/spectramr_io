//! `RepetitionRegister` on a batch: every mode is one phase ramp per moved slab.
//!
//! - `onto_input_kspace`: repetition `i` of a group stack `(B, N S, C, H, W)` times the float64
//!   ramp of `(ay - dy_i, ax - dx_i)` (`kernels::shift::shift_kspace`); the shifts are each item's
//!   `p_shifts` stamp. Under `source: estimate` the ShiftMemo lookup stays on the host, so the
//!   stamp carries the shifts it resolved.
//! - `per_key_image`: key `(B, C, H, W, 1)` times the float32 ramp of its `(dy, dx)`, which is
//!   `fft2c(ifft2c(.))` of the host's move with the four centred transforms cancelled: the device
//!   skips the transforms' rounding, so it matches the host to a stated tolerance, not bitwise.
//!
//! Params: `[ramp (0 float32, 1 float64), real (0 f32, 1 f64), moves]`, per move `[read, out,
//! slabs, slab, h, w, at]`; tables: `(dy, dx)` float64 per `(item, slab)` from `at` (`NaN`:
//! leave the slab as it is, as the host's zero shift).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::repetition::{CONTEXT, FILES, ORDER, SHIFTS, WINDOW, key};
use super::super::super::sample::subject::Entry;
use super::super::project::rep_estimate::tokens_of;
use super::super::project::rep_group::order_of;
use super::super::project::rep_register::RepetitionRegister;
use super::super::project::rep_register_group::{Source, stored_of};
use super::heads::shared_options;
use super::rep_window;
use super::{Call, Output, Plan, batch, build, has, input, meta};

const STAGE: &str = "RepetitionRegister";

fn entry(call: &Call, b: usize, k: &str) -> Option<Entry<'static>> {
    meta(call, b, k).map(|m| Entry::Meta(m.clone()))
}

fn real(dt: DType, k: &str) -> Result<f64> {
    match dt {
        DType::C64 => Ok(0.0),
        DType::C128 => Ok(1.0),
        d => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be complex, got {}",
            d.name()
        ))),
    }
}

/// `(dy, dx)` or `NaN`s when the slab stays.
fn pair(dy: f64, dx: f64) -> [f64; 2] {
    if dy == 0.0 && dx == 0.0 {
        [f64::NAN; 2]
    } else {
        [dy, dx]
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st: RepetitionRegister = build(shared_options(call)?.clone())?;
    let bn = batch(call)?;
    let mut plan = Plan::default();
    let (mut moves, mut tab, mut dt) = (Vec::new(), Vec::<f64>::new(), None);
    let (mut est, mut nest) = (Vec::<f64>::new(), 0usize);
    let mut same = |d: DType| match dt.replace(d) {
        Some(o) if o != d => Err(Error::Unsupported(format!(
            "{STAGE}: the keys of one call must share a dtype"
        ))),
        _ => Ok(()),
    };
    let ramp64 = match &st {
        RepetitionRegister::PerKeyImage { keys, shifts } => {
            let n = keys.len();
            let mut all = Vec::with_capacity(bn);
            for b in 0..bn {
                match meta(call, b, shifts) {
                    Some(Meta::Floats { shape, values, .. }) if shape[..] == [n, 2] => {
                        all.push(values.clone())
                    }
                    _ => {
                        return Err(Error::Value(format!(
                            "RepetitionRegister shifts {shifts:?} must be ({n}, 2) floats, one (dy, dx) per key"
                        )));
                    }
                }
            }
            for (i, k) in keys.iter().enumerate() {
                let t = input(call, k)?;
                let [_, c, h, w, 1] = t.shape[..] else {
                    return Err(Error::Value(format!(
                        "{STAGE}: {k:?} must be complex k-space (C, H, W, 1), got {} {:?}",
                        t.dtype.name(),
                        &t.shape[1..]
                    )));
                };
                real(t.dtype, k)?;
                same(t.dtype)?;
                let at = tab.len() / 2;
                // The host rounds each shift to float32 before its ramp.
                tab.extend(all.iter().flat_map(|v| {
                    pair(f64::from(v[2 * i] as f32), f64::from(v[2 * i + 1] as f32))
                }));
                let r = plan.reads.len();
                plan.reads.push(k.clone());
                plan.outputs.push(Output {
                    key: k.clone(),
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                });
                moves.push([r, r, 1, c * h * w, h, w, at]);
            }
            false
        }
        RepetitionRegister::OntoInputKspace(g) => {
            if !g.prefixes.iter().any(|p| has(call, p)) {
                return Err(Error::Value(format!(
                    "{STAGE}: none of the groups {:?} was served",
                    g.prefixes
                )));
            }
            for p in &g.prefixes {
                if !has(call, p) {
                    continue;
                }
                let sk = key(p, SHIFTS);
                if !g.registration {
                    if let Some(k) = [&sk, &key(p, FILES), &key(p, WINDOW)]
                        .into_iter()
                        .find(|k| has(call, k) || (0..bn).any(|b| meta(call, b, k).is_some()))
                    {
                        return Err(Error::Value(format!(
                            "{STAGE}: {k:?} was served with registration off"
                        )));
                    }
                    continue;
                }
                let orders: Vec<Vec<usize>> = (0..bn)
                    .map(|b| order_of(STAGE, p, entry(call, b, &key(p, ORDER)).as_ref()))
                    .collect::<Result<_>>()?;
                let n = orders[0].len();
                if orders.iter().any(|o| o.len() != n) {
                    return Err(Error::Unsupported(format!(
                        "{STAGE}: the items of {p:?} must serve one count"
                    )));
                }
                let t = input(call, p)?;
                let [_, ns, c, h, w] = t.shape[..] else {
                    return Err(Error::Value(format!(
                        "{STAGE}: group {p:?} must be complex (N S, C, H, W)"
                    )));
                };
                real(t.dtype, p)?;
                if ns % n != 0 || ns == 0 {
                    return Err(Error::Value(format!(
                        "{STAGE}: group {p:?} must be complex (N S, C, H, W) for {n} repetitions, got {:?}",
                        &t.shape[1..]
                    )));
                }
                if n < 2 {
                    continue;
                }
                same(t.dtype)?;
                let at = tab.len() / 2;
                for (b, o) in orders.iter().enumerate() {
                    let ctx = match meta(call, b, &key(p, CONTEXT)) {
                        Some(Meta::Str(c)) => c.clone(),
                        _ => {
                            return Err(Error::Value(format!(
                                "{:?} must be text",
                                key(p, CONTEXT)
                            )));
                        }
                    };
                    if g.source == Source::Estimate {
                        tokens_of(p, n, entry(call, b, &key(p, FILES)).as_ref())?;
                        tab.extend((0..n).flat_map(|_| [f64::NAN; 2]));
                        continue;
                    }
                    let all = stored_of(p, n, &ctx, entry(call, b, &sk).as_ref())?;
                    let (ay, ax) = all[o[0]];
                    for (i, &(dy, dx)) in all.iter().enumerate() {
                        tab.extend(if i == o[0] {
                            [f64::NAN; 2]
                        } else {
                            pair(ay - dy, ax - dx)
                        });
                    }
                }
                let r = plan.reads.len();
                plan.reads.push(p.clone());
                if g.source == Source::Estimate {
                    let win =
                        rep_window::window(call, p, (n, ns / n, [c, h, w]), t.dtype, &mut plan)?;
                    est.extend([r as f64, n as f64]);
                    est.extend(win);
                    est.extend([c, h, w, at].map(|v| v as f64));
                    est.extend(orders.iter().map(|o| o[0] as f64));
                    nest += 1;
                }
                plan.outputs.push(Output {
                    key: p.clone(),
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                });
                moves.push([r, r, n, (ns / n) * c * h * w, h, w, at]);
            }
            true
        }
    };
    let dt = dt.unwrap_or(DType::C64);
    plan.params = [
        f64::from(u8::from(ramp64)),
        real(dt, "")?,
        moves.len() as f64,
    ]
    .to_vec();
    plan.params
        .extend(moves.iter().flatten().map(|&v| v as f64));
    plan.params.push(nest as f64);
    plan.params.extend(est);
    plan.tables = tab.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(plan)
}
