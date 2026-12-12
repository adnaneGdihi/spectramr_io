//! `SliceProfileTransform` on the device: each present key's `(B, C, X, Y, Z)` float32/float64
//! image is correlated along `z_axis` with the item's profile (`project::slice_profile::
//! profile_kernel`, built on the host from the item's z spacing and rounded to float32 as the
//! host's), in float64 in the host's tap order (`kernels::conv::correlate1d_threads`, symmetric,
//! antisymmetric or general loop), rounded once to float32, and with `decimate` every `r`-th plane
//! repeated back to the axis length. Bitwise with the host. `slice_profile_ratio` and
//! `slice_profile_z_axis` are stamped per item.
//!
//! Geometry: the z spacing comes from each key's `<key>.affine` (`geometry::spacing`, the host's).
//! Tables: per item the `K` float64 taps, then per item `(sym, r, rep)` as int32.
//! Params: `[K, s1, axis]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::conv::symmetry;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::project::slice_profile::{SliceProfile, profile_kernel};
use super::sim2rank::affine_spacing;
use super::{Call, Plan, build, built_shared, has, input, same_as};

const NAME: &str = "SliceProfileTransform";

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {NAME} status {code}")
}

fn shared(call: &Call) -> Result<SliceProfile> {
    built_shared::<SliceProfile, _>(call, |s| {
        let (p, t, k) = (s.profile, s.thickness_mm.to_bits(), s.kernel_length);
        (p, t, k, s.decimate, s.z_axis, s.keys.clone())
    })?;
    build::<SliceProfile>(call.items[0].clone())
}

/// Item `k`'s taps and `(sym, r, rep)` along an axis of `n` planes, with the host's refusals.
pub(crate) fn item(
    call: &Call,
    st: &SliceProfile,
    key: &str,
    k: usize,
    n: usize,
) -> Result<(Vec<f64>, [i32; 3])> {
    let sp = affine_spacing(call, k, key)?;
    let i = st.z_axis - 1;
    let z = usize::try_from(if i < 0 { 3 + i } else { i })
        .ok()
        .and_then(|i| sp.get(i).copied())
        .ok_or_else(|| Error::Index("tuple index out of range".into()))?;
    if st.thickness_mm < z {
        return Err(Error::Value(format!(
            "slice_thickness_mm={} is thinner than the {} mm slice spacing of {}; a profile \
             narrower than one voxel cannot be represented, and clamping it would be silent.",
            st.thickness_text,
            pyrepr::float(z),
            pyrepr::string(key)
        )));
    }
    if st.z_axis < 0 || st.z_axis >= 4 {
        return Err(Error::Value(format!(
            "axis {} out of bounds for tensor with 4 dims",
            st.z_axis
        )));
    }
    if n == 0 {
        return Err(Error::Runtime(
            "cannot reshape tensor of 0 elements into shape [-1, 1, 0] because the unspecified \
             dimension size -1 can be any value and is ambiguous"
                .into(),
        ));
    }
    let fwhm = st.thickness_mm / z;
    let w: Vec<f64> = profile_kernel(st.profile, fwhm, st.kernel_length)
        .into_iter()
        .map(|v| f64::from(v as f32))
        .collect();
    let r = (fwhm.round_ties_even() as i64).max(1);
    let (r, rep) = if st.decimate && r > 1 {
        let r = r as usize;
        (r, n.div_ceil(n.div_ceil(r)))
    } else {
        (1, 1)
    };
    let sym = symmetry(&w);
    Ok((w, [sym, r as i32, rep as i32]))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = shared(call)?;
    let keys: Vec<&String> = st.keys.iter().filter(|k| has(call, k)).collect();
    let Some(first) = keys.first() else {
        return Ok(Plan::default());
    };
    let b = call.items.len();
    let axis = st.z_axis.clamp(0, 3) as usize + 1;
    let mut outputs = Vec::new();
    let (mut taps, mut flags) = (Vec::new(), Vec::new());
    let n0 = input(call, first)?.shape.get(axis).copied();
    for key in &keys {
        let x = input(call, key)?;
        if x.shape.len() != 5 {
            return Err(Error::Value(format!(
                "{NAME} reads (C, X, Y, Z) images; {key} has shape {:?}",
                x.shape.get(1..).unwrap_or(&[])
            )));
        }
        if !matches!(x.dtype, DType::F32 | DType::F64) {
            return Err(Error::Type(format!(
                "SliceProfileTransform on the plane blurs float32 or float64 images, not torch.{} \
                 (the owner drops a complex image's imaginary part and truncates integers)",
                x.dtype.name()
            )));
        }
        let n = x.shape[axis];
        if Some(n) != n0 {
            return Err(Error::Unsupported(format!(
                "{NAME}: the keys of one device call must share the z length"
            )));
        }
        for k in 0..b {
            let (w, f) = item(call, &st, key, k, n)?;
            if key == first {
                taps.extend(w);
                flags.extend(f);
            } else if st.decimate && f[1] != flags[3 * k + 1] {
                let mut r = [f[1], flags[3 * k + 1]];
                r.sort_unstable();
                let names: Vec<String> = st.keys.iter().map(|k| pyrepr::string(k)).collect();
                let names = match names.as_slice() {
                    [one] => format!("({one},)"),
                    _ => format!("({})", names.join(", ")),
                };
                return Err(Error::Value(format!(
                    "slice_profile decimated keys {names} by different ratios {r:?}; their z \
                     spacings disagree"
                )));
            } else if w[..] != taps[k * w.len()..(k + 1) * w.len()] {
                return Err(Error::Unsupported(format!(
                    "{NAME}: the keys of one device item must share the z spacing"
                )));
            }
        }
        outputs.push(same_as(key, x));
    }
    let kl = taps.len() / b.max(1);
    let mut tables: Vec<u8> = taps.iter().flat_map(|v| v.to_ne_bytes()).collect();
    tables.extend(flags.iter().flat_map(|v| v.to_ne_bytes()));
    let host = if st.decimate {
        let r: Vec<Meta> = (0..b)
            .map(|k| Meta::Int(i64::from(flags[3 * k + 1])))
            .collect();
        vec![
            ("slice_profile_ratio".into(), r),
            ("slice_profile_z_axis".into(), vec![Meta::Int(st.z_axis); b]),
        ]
    } else {
        Vec::new()
    };
    Ok(Plan {
        reads: keys.iter().map(|k| (*k).clone()).collect(),
        outputs,
        tables,
        params: vec![kl as f64, (kl / 2) as f64, axis as f64],
        host,
        ..Plan::default()
    })
}
