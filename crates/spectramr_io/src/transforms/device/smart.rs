//! `SmartGeometricStandardization` on a batch (`transforms::project::smart_geometric`): per key
//! of the owner's list whose `(H, W)` is not the target, a gather (nearest for a label map when
//! square, centre pad and crop otherwise) or the host's bilinear (its taps, its kernel choice
//! and FMA placement), so bitwise. The kind comes from the collate's image dict; a key whose
//! items disagree raises. Affines are kept, as the host's.
//!
//! Params: per job `[mode (0 gather, 1 bilinear), read, out, code (gather: item bytes; bilinear:
//! 0 f4, 1 f8, 2 c8, 3 c16), planes (B C), h, w, d, th, tw, small, table at]`. Tables per job:
//! gather the `th` then `tw` int32 source indices (-1 zero); bilinear `y0, y1` (`th` int32),
//! `x0, x1` (`tw` int32), then `a0, a1` (`th` float64) and `b0, b1` (`tw` float64).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::interp::bilinear::{Tap, check_sizes, linear_taps, nearest_taps};
use super::super::super::kernels::math::pad::centred_fit_map;
use super::super::project::smart_geometric::{KEYS, SmartGeometric, unserved};
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, has, image_kind, input, is_image};

pub const PARAMS: usize = 12;

fn ints(t: &mut Vec<u8>, v: impl Iterator<Item = i64>) {
    t.extend(v.flat_map(|i| (i as i32).to_ne_bytes()));
}

fn taps<T: super::super::super::kernels::interp::bilinear::Lerp>(
    t: &mut Vec<u8>,
    ty: &[Tap<T>],
    tx: &[Tap<T>],
) {
    for taps in [ty, tx] {
        ints(t, taps.iter().map(|p| p.0 as i64));
        ints(t, taps.iter().map(|p| p.1 as i64));
    }
    t.resize(t.len().div_ceil(8) * 8, 0);
    for taps in [ty, tx] {
        t.extend(taps.iter().flat_map(|p| p.2.to_f64().to_ne_bytes()));
        t.extend(taps.iter().flat_map(|p| p.3.to_f64().to_ne_bytes()));
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st: SmartGeometric = build(shared_options(call)?.clone())?;
    let [th, tw] = st.target;
    let bn = batch(call)?;
    let mut p = Plan::default();
    for key in KEYS.iter().filter(|k| has(call, k) && is_image(call, k)) {
        let t = input(call, key)?;
        let &[_, c, h, w, d] = &t.shape[..] else {
            return Err(Error::Value(format!(
                "SmartGeometricStandardization reads (C, H, W, D) images; {key:?} has shape {:?}",
                &t.shape[1..]
            )));
        };
        if h == th && w == tw {
            continue;
        }
        let kinds: Vec<_> = (0..bn).map(|b| image_kind(call, b, key)).collect();
        if kinds.iter().any(|k| *k != kinds[0]) {
            return Err(Error::Unsupported(format!(
                "SmartGeometricStandardization: the items of {key:?} are not all one kind: {kinds:?}"
            )));
        }
        let label = kinds.first().copied().flatten() == Some("label");
        let at = p.tables.len();
        let small = th + tw <= 128;
        let (mode, code) = if h != w {
            ints(
                &mut p.tables,
                centred_fit_map(h, th).into_iter().map(|v| v as i64),
            );
            ints(
                &mut p.tables,
                centred_fit_map(w, tw).into_iter().map(|v| v as i64),
            );
            (0, t.dtype.size())
        } else if label {
            check_sizes([h, w], [th, tw])?;
            let double = match t.dtype {
                DType::U8 | DType::F32 | DType::C64 => false,
                DType::F64 | DType::C128 => true,
                dt => return Err(unserved(dt, "nearest")),
            };
            for (n, o) in [(h, th), (w, tw)] {
                ints(
                    &mut p.tables,
                    nearest_taps(n, o, small, double)
                        .into_iter()
                        .map(|v| v as i64),
                );
            }
            (0, t.dtype.size())
        } else {
            check_sizes([h, w], [th, tw])?;
            match t.dtype {
                DType::F32 | DType::C64 => taps(
                    &mut p.tables,
                    &linear_taps::<f32>(h, th, false),
                    &linear_taps::<f32>(w, tw, false),
                ),
                DType::F64 | DType::C128 => taps(
                    &mut p.tables,
                    &linear_taps::<f64>(h, th, false),
                    &linear_taps::<f64>(w, tw, false),
                ),
                dt => return Err(unserved(dt, "bilinear")),
            }
            let code = match t.dtype {
                DType::F32 => 0,
                DType::F64 => 1,
                DType::C64 => 2,
                _ => 3,
            };
            (1, code)
        };
        p.tables.resize(p.tables.len().div_ceil(8) * 8, 0);
        let read = p.reads.len();
        p.reads.push((*key).into());
        let mut shape = t.shape.clone();
        (shape[2], shape[3]) = (th, tw);
        p.outputs.push(Output {
            key: (*key).into(),
            shape,
            dtype: t.dtype,
        });
        p.params.extend(
            [
                mode,
                read,
                read,
                code,
                bn * c,
                h,
                w,
                d,
                th,
                tw,
                usize::from(small),
                at,
            ]
            .map(|v| v as f64),
        );
    }
    Ok(p)
}
