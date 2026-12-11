//! `NufftAdjointRecon` on the device: the head stage's density-compensated adjoint NUFFT of
//! `(B, 2C, A, S, 1)` (or readout-major) float32 k-space into complex64 `(B, C, H, W, 1)` on each
//! of `keys`, on the host's geometry (`grid_factor`, `kernel_width`, `kbwidth`). Golden-angle
//! coordinates and their DCF depend only on the shape and options, so they are planned here by
//! the host's own code; coordinates read from a trajectory tensor are scaled, and their DCF
//! (ramp or Pipe-Menon) computed, on the device. Each new image gets the identity affine.
//!
//! Tables: float32 `[k0 k1 (2 A S) and weights (A S) when golden-angle]`, padded to 8 bytes, then
//! the identity affine (16 float64). Params: `[key mode, dcf, iterations, H, W, A, S, C,
//! readout-major, td]`, then per item `[c0, c1, s0, s1]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::nufft::Plan as NufftPlan;
use super::super::project::nufft_recon::{
    Dcf, Layout, NAME, NufftRecon, Scaling, Size, Source, size_of,
};
use super::super::project::nufft_recon_input::{axes_of, budget, golden_angle};
use super::{Call, Output, Plan, build, input, like, meta};

pub const PARAMS: usize = 10;

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, file_id: &str) -> String {
    format!("{file_id}: {NAME} status {code}")
}

/// The stage, its `(H, W)`, `(A, S)` and coil count.
pub(crate) type Shape = (NufftRecon, (usize, usize), (usize, usize), usize);

pub(crate) fn shape(call: &Call) -> Result<Shape> {
    let st = build::<NufftRecon>(call.items[0].clone())?;
    if call.items.iter().any(|o| *o != call.items[0]) {
        return Err(Error::Unsupported(format!(
            "{NAME}: the items of one device call must share the stage's options"
        )));
    }
    let x = input(call, &st.kspace_key)?;
    let sh = &x.shape;
    let bad = || {
        Error::Value(format!(
            "{NAME}: k-space must be (2C, A, S, 1) or (2C, S, A, 1) re/im channels, got {:?}",
            &sh[1.min(sh.len())..]
        ))
    };
    let &[_, c2, d1, d2, one] = sh.as_slice() else {
        return Err(bad());
    };
    if one != 1 || c2 == 0 || !c2.is_multiple_of(2) {
        return Err(bad());
    }
    match x.dtype {
        DType::F32 => {}
        DType::F64 => {
            return Err(Error::Value(format!(
                "{NAME}: precision 'double' (float64 k-space) is refused: kernels::nufft runs \
                 in float32/complex64 only"
            )));
        }
        d => {
            return Err(Error::Value(format!(
                "{NAME}: k-space must be float32 re/im channels, got {}",
                d.name()
            )));
        }
    }
    let (a, s) = match st.layout {
        Layout::AcquisitionMajor => (d1, d2),
        Layout::ReadoutMajor => (d2, d1),
    };
    if a == 0 || s == 0 {
        return Err(Error::Value(format!(
            "{NAME}: k-space {:?} holds no samples ({a} acquisitions of {s}): nothing remains \
             after the discards",
            &sh[1..]
        )));
    }
    let mut size = None;
    for k in 0..x.shape[0] {
        let v = match &st.size {
            Size::Fixed(h, w) => (*h, *w),
            Size::Handed(key) => match meta(call, k, key) {
                Some(m) => size_of(m).ok_or_else(|| {
                    Error::Value(format!("{NAME}: {key} holds no [H, W] image size: {m:?}"))
                })?,
                None => return Err(Error::Value(format!("{NAME}: {key} is not metadata"))),
            },
        };
        if size.is_some_and(|s| s != v) {
            return Err(Error::Unsupported(format!(
                "{NAME}: the items of one device call must share the image size"
            )));
        }
        size = Some(v);
    }
    let size = size.ok_or_else(|| Error::Value(format!("{NAME}: an empty batch")))?;
    Ok((st, size, (a, s), c2 / 2))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let (st, (h, w), (a, s), coils) = shape(call)?;
    let b = input(call, &st.kspace_key)?.shape[0];
    budget(coils, (h, w), st.keys.len(), st.grid_factor)?;
    let p = a * s;
    let mut params = vec![0.0; PARAMS];
    let mut reads = vec![st.kspace_key.clone()];
    let mut drops = Vec::new();
    let mut tab: Vec<f32> = Vec::new();
    for k in 0..b {
        let (c, sc) = match &st.scaling {
            Scaling::Fixed(v) => ([0, 1], [*v, *v]),
            Scaling::Handed(key) => match meta(call, k, key) {
                Some(m) => axes_of(m).ok_or_else(|| {
                    Error::Value(format!(
                        "{NAME}: {key} holds no [c0, c1, s0, s1] axes: {m:?}"
                    ))
                })?,
                None => return Err(Error::Value(format!("{NAME}: {key} is not metadata"))),
            },
        };
        params.extend([c[0] as f64, c[1] as f64, f64::from(sc[0]), f64::from(sc[1])]);
    }
    if let Scaling::Handed(key) = &st.scaling {
        drops.push(key.clone());
    }
    if let Size::Handed(key) = &st.size {
        drops.push(key.clone());
    }
    let dcf = match st.dcf {
        Dcf::None => 0.0,
        Dcf::Radial => 1.0,
        Dcf::Iterative => 2.0,
    };
    match &st.coordinates {
        Source::GoldenAngle => {
            let (k0, k1) = golden_angle((a, s), params[PARAMS + 2] as f32)?;
            let plan = NufftPlan::new(st.geometry((h, w))?, &k0, &k1, 1)?;
            let wts = st.weights(&plan, (&k0, &k1), (a, s))?;
            tab.extend(k0.iter().chain(&k1));
            tab.extend(wts.unwrap_or_default());
        }
        Source::Key(key) => {
            let t = input(call, key)?;
            let td = t.shape.last().copied().unwrap_or(0);
            let lead: usize = t.shape[1..t.shape.len().saturating_sub(1)].iter().product();
            let top = (0..b).map(|k| params[PARAMS + 4 * k].max(params[PARAMS + 4 * k + 1]));
            if t.dtype != DType::F32
                || td < 2
                || top.fold(0.0, f64::max) as usize >= td
                || lead != p
            {
                return Err(Error::Value(format!(
                    "{NAME}: the trajectory must be float32 (..., td >= 2) over the k-space's \
                     {p} samples with columns [{}, {}], got {} {:?}",
                    params[PARAMS],
                    params[PARAMS + 1],
                    t.dtype.name(),
                    &t.shape[1..]
                )));
            }
            if st.dcf == Dcf::Radial && s < 2 {
                return Err(Error::Value(format!(
                    "samples_per_spoke must be >= 2, got {s}"
                )));
            }
            reads.push(key.clone());
            params[0] = 1.0;
            params[9] = td as f64;
        }
    }
    params[1..9].copy_from_slice(&[
        dcf,
        st.iterations as f64,
        h as f64,
        w as f64,
        a as f64,
        s as f64,
        coils as f64,
        f64::from(u8::from(st.layout == Layout::ReadoutMajor)),
    ]);
    let mut tables: Vec<u8> = tab.iter().flat_map(|v| v.to_ne_bytes()).collect();
    while !tables.len().is_multiple_of(8) {
        tables.push(0);
    }
    let eye: [f64; 16] = std::array::from_fn(|i| f64::from(u8::from(i % 5 == 0)));
    tables.extend(eye.iter().flat_map(|v| v.to_ne_bytes()));
    let mut outputs = Vec::new();
    for key in &st.keys {
        outputs.push(Output {
            key: key.clone(),
            shape: vec![b, coils, h, w, 1],
            dtype: DType::C64,
        });
    }
    for key in &st.keys {
        outputs.push(Output {
            key: format!("{key}.affine"),
            shape: vec![b, 4, 4],
            dtype: DType::F64,
        });
    }
    let likes = st
        .keys
        .iter()
        .map(|k| like(k, &st.kspace_key, "intensity"))
        .collect();
    Ok(Plan {
        reads,
        outputs,
        tables,
        params,
        drops,
        like: likes,
        ..Plan::default()
    })
}
