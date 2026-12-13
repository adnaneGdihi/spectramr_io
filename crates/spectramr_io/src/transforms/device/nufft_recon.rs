//! `NufftAdjointRecon` on the device: the head stage's density-compensated adjoint NUFFT of
//! `(B, 2C, D1, D2, 1)` float32 k-space into complex64 `(B, C, H, W, 1)` on each of `keys`, on
//! each item's own geometry (`grid_factor`, `kernel_width`, `kbwidth`), layout, coordinates and
//! DCF. Golden-angle coordinates and their DCF depend only on the shape and options, so they are
//! planned here by the host's own code, once per distinct option set; coordinates read from a
//! trajectory tensor are scaled, and their DCF (ramp or Pipe-Menon) computed, on the device.
//! Each new image gets the identity affine.
//!
//! Tables: float32 coordinates `k0 k1` (and weights) of each distinct golden-angle option set,
//! padded to 8 bytes, then the identity affine (16 float64). Params: `[H, W, C, A S, td]`, then
//! per item [`PER`] values `[key mode, dcf, iterations, readout-major, A, S, c0, c1, s0, s1,
//! coordinate offset, weight offset]` (float offsets into the tables, -1 for none).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::nufft::Plan as NufftPlan;
use super::super::project::nufft_recon::{
    Dcf, Layout, NAME, NufftRecon, Scaling, Size, Source, size_of,
};
use super::super::project::nufft_recon_input::{axes_of, budget, golden_angle};
use super::plan_cache;
use super::{Call, Output, Plan, build, input, like, meta};

pub const PARAMS: usize = 5;
pub const PER: usize = 12;

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {NAME} status {code}")
}

/// Each item's stage, then the shared `(H, W)`, `D1 D2` and coil count.
pub(crate) type Shape = (Vec<NufftRecon>, (usize, usize), usize, usize);

fn size_at(call: &Call, st: &NufftRecon, k: usize) -> Result<(usize, usize)> {
    match &st.size {
        Size::Fixed(h, w) => Ok((*h, *w)),
        Size::Handed(key) => match meta(call, k, key) {
            Some(m) => size_of(m).ok_or_else(|| {
                Error::Value(format!("{NAME}: {key} holds no [H, W] image size: {m:?}"))
            }),
            None => Err(Error::Value(format!("{NAME}: {key} is not metadata"))),
        },
    }
}

pub(crate) fn shape(call: &Call) -> Result<Shape> {
    let sts: Vec<NufftRecon> = (call.items.iter())
        .map(|o| build(o.clone()))
        .collect::<Result<_>>()?;
    let st = &sts[0];
    let x = input(call, &st.kspace_key)?;
    let sh = &x.shape;
    let bad = || {
        Error::Value(format!(
            "{NAME}: k-space must be (2C, A, S, 1) or (2C, S, A, 1) re/im channels, got {:?}",
            &sh[1.min(sh.len())..]
        ))
    };
    let &[b, c2, d1, d2, one] = sh.as_slice() else {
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
    if d1 == 0 || d2 == 0 {
        return Err(Error::Value(format!(
            "{NAME}: k-space {:?} holds no samples: nothing remains after the discards",
            &sh[1..]
        )));
    }
    let size = size_at(call, st, 0)?;
    for (k, s) in sts.iter().enumerate().take(b) {
        let v = size_at(call, s, k)?;
        if v != size || s.keys != st.keys || s.kspace_key != st.kspace_key {
            return Err(Error::Value(format!(
                "{NAME}: items 0 and {k} reconstruct {:?} {size:?} and {:?} {v:?} from '{}' and \
                 '{}'; one batch tensor cannot hold both (the host collate refuses them too)",
                st.keys, s.keys, st.kspace_key, s.kspace_key
            )));
        }
    }
    Ok((sts, size, d1 * d2, c2 / 2))
}

/// Item `k`'s `[c0, c1]` and `[s0, s1]`.
fn axes(call: &Call, s: &NufftRecon, k: usize) -> Result<([usize; 2], [f32; 2])> {
    match &s.scaling {
        Scaling::Fixed(v) => Ok(([0, 1], [*v, *v])),
        Scaling::Handed(key) => match meta(call, k, key) {
            Some(m) => axes_of(m).ok_or_else(|| {
                Error::Value(format!(
                    "{NAME}: {key} holds no [c0, c1, s0, s1] axes: {m:?}"
                ))
            }),
            None => Err(Error::Value(format!("{NAME}: {key} is not metadata"))),
        },
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let (sts, (h, w), m, coils) = shape(call)?;
    let st = &sts[0];
    let x = input(call, &st.kspace_key)?;
    let (sh, x_dtype) = (&x.shape, x.dtype);
    let b = sh[0];
    let mut params = vec![h as f64, w as f64, coils as f64, m as f64, 0.0];
    let (mut reads, mut drops) = (vec![st.kspace_key.clone()], Vec::new());
    let mut tab: Vec<f32> = Vec::new();
    let mut planned: Vec<(f64, f64)> = Vec::new();
    for (k, s) in sts.iter().enumerate().take(b) {
        budget(coils, (h, w), s.keys.len(), s.grid_factor)?;
        let (a, sp) = match s.layout {
            Layout::AcquisitionMajor => (sh[2], sh[3]),
            Layout::ReadoutMajor => (sh[3], sh[2]),
        };
        let (c, sc) = axes(call, s, k)?;
        if let Scaling::Handed(key) = &s.scaling {
            drops.push(key.clone());
        }
        if let Size::Handed(key) = &s.size {
            drops.push(key.clone());
        }
        let dcf = match s.dcf {
            Dcf::None => 0.0,
            Dcf::Radial => 1.0,
            Dcf::Iterative => 2.0,
        };
        let mut key_mode = 0.0;
        let offs = match &s.coordinates {
            // One plan per distinct option set: the items that share it share its tables.
            Source::GoldenAngle => match (0..k).find(|&q| call.items[q] == call.items[k]) {
                Some(q) => planned[q],
                None => {
                    let key = format!(
                        "{NAME}|{:?}|{h}x{w}|{a}x{sp}|{:08x}|{}",
                        call.items[k],
                        sc[0].to_bits(),
                        x_dtype.name()
                    );
                    let planned = plan_cache::get_or_make(key, || {
                        let (k0, k1) = golden_angle((a, sp), sc[0])?;
                        let plan = NufftPlan::new(s.geometry((h, w))?, &k0, &k1, 1)?;
                        let wts = s.weights(&plan, (&k0, &k1), (a, sp))?;
                        Ok((k0, k1, wts))
                    })?;
                    let (k0, k1, wts) = &*planned;
                    let co = tab.len() as f64;
                    tab.extend(k0.iter().chain(k1));
                    let wo = if wts.is_some() {
                        tab.len() as f64
                    } else {
                        -1.0
                    };
                    tab.extend(wts.iter().flatten());
                    (co, wo)
                }
            },
            Source::Key(key) => {
                let t = input(call, key)?;
                let td = t.shape.last().copied().unwrap_or(0);
                let lead: usize = t.shape[1..t.shape.len().saturating_sub(1)].iter().product();
                if t.dtype != DType::F32 || td < 2 || c[0].max(c[1]) >= td || lead != m {
                    return Err(Error::Value(format!(
                        "{NAME}: the trajectory must be float32 (..., td >= 2) over the \
                         k-space's {m} samples with columns {c:?}, got {} {:?}",
                        t.dtype.name(),
                        &t.shape[1..]
                    )));
                }
                if s.dcf == Dcf::Radial && sp < 2 {
                    return Err(Error::Value(format!(
                        "samples_per_spoke must be >= 2, got {sp}"
                    )));
                }
                if !reads.contains(key) {
                    if reads.len() > 1 {
                        return Err(Error::Value(format!(
                            "{NAME}: items read different trajectory keys; one batch holds one \
                             trajectory tensor"
                        )));
                    }
                    reads.push(key.clone());
                }
                key_mode = 1.0;
                params[4] = td as f64;
                (-1.0, -1.0)
            }
        };
        planned.push(offs);
        params.extend([
            key_mode,
            dcf,
            s.iterations as f64,
            f64::from(u8::from(s.layout == Layout::ReadoutMajor)),
            a as f64,
            sp as f64,
            c[0] as f64,
            c[1] as f64,
            f64::from(sc[0]),
            f64::from(sc[1]),
            offs.0,
            offs.1,
        ]);
    }
    drops.sort();
    drops.dedup();
    let mut tables: Vec<u8> = tab.iter().flat_map(|v| v.to_ne_bytes()).collect();
    while !tables.len().is_multiple_of(8) {
        tables.push(0);
    }
    let eye: [f64; 16] = std::array::from_fn(|i| f64::from(u8::from(i % 5 == 0)));
    tables.extend(eye.iter().flat_map(|v| v.to_ne_bytes()));
    let mut outputs: Vec<Output> = (st.keys.iter())
        .map(|key| Output {
            key: key.clone(),
            shape: vec![b, coils, h, w, 1],
            dtype: DType::C64,
        })
        .collect();
    outputs.extend(st.keys.iter().map(|key| Output {
        key: format!("{key}.affine"),
        shape: vec![b, 4, 4],
        dtype: DType::F64,
    }));
    let likes = (st.keys.iter())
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
