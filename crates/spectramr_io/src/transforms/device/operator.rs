//! `OperatorConsistentAugmentation` on a batch (`transforms::project::operator_consistent`): the
//! SENSE adjoint with its relative floor, the group element (an index map), and per k-space key
//! `M fft2c(T x T S) + scale L w (M > 0)`, on the device in the host's compute precision. The
//! element is the host's draw; the noise `w` is drawn on the device from each item's and key's
//! stream (`runtime/rng.cu` `normal_f64`, bitwise the host's). The coil sums, floor, support,
//! mixing and casts follow the host's order; the two FFTs are cuFFT's, so keys are at FFT
//! rounding and the maps bitwise. A float16 key under float64 compute is refused by name.
//!
//! Params: `[double, D, C, P, R, n1, n2, pe (0 W, 1 H), maps (0 c64, 1 c128), magnitude (0 none,
//! 1 complex, 2 real), keys, frac, scale, elements at, seeds at]`, then per key `[read, out,
//! dtype (0 f32, 1 f64, 2 f16)]`. Tables: `L` (`C x C` complex128), per item `[group, dy, dx]`
//! int32, per item and key the stream seed (u64).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::layout::PeAxis;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Entry;
use super::super::project::coils::{MAGNITUDE_MAPS, MAPS};
use super::super::project::operator_consistent::{
    ELEMENT_SALT, MIN_SUPPORT_FRAC, NAME, OperatorConsistent, noise_salt, stamp,
};
use super::super::project::operator_sim::Group;
use super::super::stage::StageCtx;
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, input, meta};

pub const HEAD: usize = 15;

fn keys_of(call: &Call, b: usize) -> Vec<&str> {
    let mut k: Vec<&str> = call.meta[b].iter().map(|(n, _)| n.as_str()).collect();
    k.extend(
        call.inputs
            .iter()
            .map(|(n, _)| n.as_str())
            .filter(|n| !n.contains('.')),
    );
    k.sort_unstable();
    k.dedup();
    k
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st: OperatorConsistent = build(shared_options(call)?.clone())?;
    let bn = batch(call)?;
    let present = |k: &str| call.inputs.iter().any(|(n, _)| n == k) || meta(call, 0, k).is_some();
    let missing: Vec<&str> = st
        .kspace_keys
        .iter()
        .map(String::as_str)
        .chain([MAPS])
        .filter(|k| !present(k))
        .collect();
    if !missing.is_empty() {
        return Err(Error::Value(format!(
            "{NAME} needs {} in the subject, which has {}.",
            pyrepr::list(&missing),
            pyrepr::list(&keys_of(call, 0))
        )));
    }
    let stray: Vec<&str> = (call.inputs.iter())
        .filter(|(n, t)| !n.contains('.') && t.shape.len() == 5)
        .map(|(n, _)| n.as_str())
        .filter(|n| !st.non_coil.iter().any(|k| k == n) && *n != MAPS && *n != MAGNITUDE_MAPS)
        .filter(|n| !st.kspace_keys.iter().any(|k| k == n))
        .collect();
    if !stray.is_empty() {
        return Err(Error::Value(format!(
            "{NAME} would leave {} in the old pose; declare them in kspace_keys or drop them \
             from the subject.",
            pyrepr::list(&stray)
        )));
    }
    let maps = input(call, MAPS)?;
    if !maps.dtype.is_complex() {
        return Err(Error::Value(format!(
            "subject['{MAPS}'] must be complex coil maps, got torch.{}.",
            maps.dtype.name()
        )));
    }
    if !matches!(maps.dtype, DType::C64 | DType::C128) {
        return Err(Error::Unsupported(format!(
            "{NAME} on CUDA: torch.{} coil maps",
            maps.dtype.name()
        )));
    }
    let src = input(call, &st.source_key)?;
    let double = maps.dtype == DType::C128 || src.dtype == DType::F64;
    let canonical = |key: &str| -> Result<[usize; 4]> {
        let t = input(call, key)?;
        let &[_, c2, n1, n2, d] = &t.shape[..] else {
            return Err(Error::Value(format!(
                "{NAME}: {key:?} is not (2C, W, H, D)"
            )));
        };
        if !c2.is_multiple_of(2) {
            return Err(Error::Value(format!(
                "k-space needs interleaved Re/Im channels, got {c2}."
            )));
        }
        if !matches!(t.dtype, DType::F32 | DType::F64 | DType::F16) {
            return Err(Error::Runtime(format!(
                "view_as_complex is only supported for half, float and double tensors, but got \
                 a tensor of scalar type: {}",
                t.dtype.name()
            )));
        }
        Ok(match st.pe {
            PeAxis::W => [d, c2 / 2, n1, n2],
            PeAxis::H => [d, c2 / 2, n2, n1],
        })
    };
    let can = canonical(&st.source_key)?;
    let same = |what: &str, got: [usize; 4]| -> Result<()> {
        if got != can {
            return Err(Error::Value(format!(
                "{NAME} on the plane needs {what} of the source's canonical shape {can:?}, got \
                 {got:?} (the owner would broadcast a singleton dimension)"
            )));
        }
        Ok(())
    };
    let &[_, mc, m1, m2, md] = &maps.shape[..] else {
        return Err(Error::Value(format!("{NAME}: {MAPS} is not (C, W, H, D)")));
    };
    same(
        MAPS,
        match st.pe {
            PeAxis::W => [md, mc, m1, m2],
            PeAxis::H => [md, mc, m2, m1],
        },
    )?;
    let [d, c, p, r] = can;
    if c > 64 {
        return Err(Error::Unsupported(format!(
            "{NAME} on CUDA: {c} coils (at most 64)"
        )));
    }
    let mut p_out = Plan::default();
    let mut els = Vec::with_capacity(bn);
    let item = |b: usize| {
        let e = |k: &str| meta(call, b, k).map(|m| Entry::Meta(m.clone()));
        (e("file_id"), e("slice_index"))
    };
    for b in 0..bn {
        let (f, s) = item(b);
        let keys = || pyrepr::list(&keys_of(call, b));
        let stream = StageCtx::per_sample_stream_of(
            (f.as_ref(), s.as_ref()),
            NAME,
            st.run_seed,
            Some(ELEMENT_SALT),
            keys,
        )?;
        let el = st.drawn(&stream)?;
        if el.group == Group::Rot90 && p != r {
            return Err(Error::Value(format!(
                "rot90 needs a square grid, got ({p}, {r})."
            )));
        }
        els.push(el);
    }
    let chol_c = (st.chol.len() as f64).sqrt() as usize;
    p_out.reads = vec![st.source_key.clone(), MAPS.into()];
    let mut jobs = Vec::new();
    for key in &st.kspace_keys {
        same(key, canonical(key)?)?;
        if c != chol_c {
            return Err(Error::Value(format!(
                "coil dimension shape[-3]={c} does not match the covariance ({chol_c} coils). \
                 The R2R identity Sigma_z = Sigma_n holds per coil; mismatched coils mean the \
                 wrong noise model, not a broadcastable one. Serve the coils uncombined \
                 (data.coils.processing_mode: none)."
            )));
        }
        let t = input(call, key)?;
        let code = match t.dtype {
            DType::F32 => 0,
            DType::F64 => 1,
            _ if double => {
                return Err(Error::Unsupported(format!(
                    "{NAME} on CUDA: a float16 key ({key:?}) under float64 compute"
                )));
            }
            _ => 2,
        };
        let read = match p_out.reads.iter().position(|k| k == key) {
            Some(i) => i,
            None => {
                p_out.reads.push(key.clone());
                p_out.reads.len() - 1
            }
        };
        jobs.push([read, p_out.outputs.len(), code]);
        p_out.outputs.push(Output {
            key: key.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
    }
    p_out.outputs.push(Output {
        key: MAPS.into(),
        shape: maps.shape.clone(),
        dtype: maps.dtype,
    });
    let real = if maps.dtype == DType::C128 {
        DType::F64
    } else {
        DType::F32
    };
    let magnitude = match call.inputs.iter().find(|(n, _)| n == MAGNITUDE_MAPS) {
        None => 0,
        Some((_, t)) if t.dtype.is_complex() => {
            p_out.outputs.push(Output {
                key: MAGNITUDE_MAPS.into(),
                shape: maps.shape.clone(),
                dtype: maps.dtype,
            });
            1
        }
        Some(_) => {
            p_out.outputs.push(Output {
                key: MAGNITUDE_MAPS.into(),
                shape: maps.shape.clone(),
                dtype: real,
            });
            2
        }
    };
    let t = &mut p_out.tables;
    t.extend(
        st.chol
            .iter()
            .flat_map(|z| [z.re, z.im])
            .flat_map(|v| v.to_ne_bytes()),
    );
    let el_at = t.len();
    for el in &els {
        let g: i32 = match el.group {
            Group::FlipPe => 0,
            Group::FlipRo => 1,
            Group::Rot90 => 2,
            Group::Shift => 3,
        };
        t.extend(
            [g, el.shift.0 as i32, el.shift.1 as i32]
                .iter()
                .flat_map(|v| v.to_ne_bytes()),
        );
    }
    t.resize(t.len().div_ceil(8) * 8, 0);
    let seeds_at = t.len();
    for b in 0..bn {
        let (f, s) = item(b);
        for key in &st.kspace_keys {
            let keys = || pyrepr::list(&keys_of(call, b));
            let salt = noise_salt(key);
            let stream = StageCtx::per_sample_stream_of(
                (f.as_ref(), s.as_ref()),
                NAME,
                st.run_seed,
                Some(&salt),
                keys,
            )?;
            t.extend(stream.seed().to_ne_bytes());
        }
    }
    let frac = MIN_SUPPORT_FRAC;
    p_out.params = vec![
        f64::from(u8::from(double)),
        d as f64,
        c as f64,
        p as f64,
        r as f64,
        m1 as f64,
        m2 as f64,
        f64::from(u8::from(st.pe == PeAxis::H)),
        f64::from(u8::from(maps.dtype == DType::C128)),
        f64::from(magnitude),
        st.kspace_keys.len() as f64,
        frac,
        st.noise_scale,
        el_at as f64,
        seeds_at as f64,
    ];
    p_out
        .params
        .extend(jobs.iter().flatten().map(|&v| v as f64));
    p_out.host = vec![(
        super::super::project::operator_consistent::STAMP_KEY.into(),
        els.iter()
            .map(|&el| Meta::Str(stamp(el, st.sigma)))
            .collect(),
    )];
    Ok(p_out)
}
