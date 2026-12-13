//! `BundleMultiEcho` on a batch (`transforms::project::multi_echo`).
//!
//! Without echoes the stage only counts: `n_echoes` is `input`'s channel count, an `int64 (B,)`
//! upload, and the TE check runs here on the host metadata. With echoes (the shell's file reads,
//! a resource per item) each echo's bytes go up as they were read and one kernel per echo casts
//! them to the compute dtype and permutes them out of their Fortran order into `input`
//! `(B, rows, X, Y, Z)`; `input.affine` is the identity the host's new image carries.
//!
//! Echo-mode params: `[-1, real (0 f32, 1 f64), echoes]`, per `(item, echo)` `[at, code, out,
//! o0..o3, s0..s3]` (`at`: byte offset in the tables, `out`: element offset in `input`, `o`: the
//! echo's block shape, `s`: its source strides per block axis), then `[echo bytes, n_echoes at,
//! affine at]`. The tables hold the echo bytes (8-aligned each), then the two uploads.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::array::Array;
use super::super::project::multi_echo::BundleMultiEcho;
use super::heads::Builder;
use super::{Call, Output, Plan, batch, build_with, has, input};

/// The kernel's source code of a read echo's dtype (`cast_to`'s accepted set).
fn code(dt: DType) -> Result<u8> {
    Ok(match dt {
        DType::Bool | DType::U8 => 0,
        DType::I8 => 1,
        DType::I16 => 2,
        DType::U16 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::I64 => 6,
        DType::U64 => 7,
        DType::F16 => 8,
        DType::F32 => 9,
        DType::F64 => 10,
        d => {
            return Err(Error::Type(format!(
                "BundleMultiEcho reads real echoes (nibabel's get_fdata), got {}",
                d.name()
            )));
        }
    })
}

/// An echo's block shape (`torch.cat` item) and its source strides along each block axis.
fn block(e: &Array<'_>) -> Result<([usize; 4], [usize; 4])> {
    let sh = e.shape();
    let st = e.strides();
    match sh.len() {
        3 => Ok(([1, sh[2], sh[1], sh[0]], [0, st[2], st[1], st[0]])),
        4 => Ok(([sh[3], sh[2], sh[1], sh[0]], [st[3], st[2], st[1], st[0]])),
        n => Err(Error::Value(format!(
            "BundleMultiEcho stacks 3-D or 4-D echoes, got a {n}-D volume"
        ))),
    }
}

fn te_check(st: &BundleMultiEcho, n: usize) -> Result<()> {
    match st.te_len {
        Some(te) if st.validate && te != n => Err(Error::Value(format!(
            "BundleMultiEcho: input has {n} channels but acquisition_metadata['TE'] has {te} \
             entries. Silent mismatch corrupts T2 fitting — fix the source or update the \
             BIDS sidecar."
        ))),
        _ => Ok(()),
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let bn = batch(call)?;
    let none = Vec::new();
    let stages: Vec<BundleMultiEcho> = (0..bn)
        .map(|b| build_with(call.items[b].clone(), call.res.get(b).unwrap_or(&none)))
        .collect::<Result<_>>()?;
    let with = !stages[0].echoes.is_empty();
    if stages.iter().any(|s| s.echoes.is_empty() == with) {
        return Err(Error::Unsupported(
            "BundleMultiEcho: the items of one device call must all bundle echoes or none".into(),
        ));
    }
    if !with {
        if !has(call, "input") {
            return Ok(Plan::default());
        }
        let n = match input(call, "input")?.shape[..] {
            [_, n, ..] => n,
            _ => return Err(Error::Type("BundleMultiEcho: input has no data".into())),
        };
        stages.iter().try_for_each(|s| te_check(s, n))?;
        let mut b = Builder::new(call);
        b.ints("n_echoes", &vec![n as i64; bn]);
        return Ok(b.finish());
    }
    let compute = stages[0].compute;
    if stages.iter().any(|s| s.compute != compute) || !matches!(compute, DType::F32 | DType::F64) {
        return Err(Error::Unsupported(format!(
            "BundleMultiEcho: one float32 or float64 compute dtype per call, got {}",
            compute.name()
        )));
    }
    let mut shape: Option<Vec<usize>> = None;
    let mut params = vec![-1.0, f64::from(u8::from(compute == DType::F64)), 0.0];
    let mut tables = Vec::<u8>::new();
    let mut echoes = 0;
    for (b, st) in stages.iter().enumerate() {
        let blocks: Vec<([usize; 4], [usize; 4])> =
            st.echoes.iter().map(block).collect::<Result<_>>()?;
        for (k, (o, _)) in blocks.iter().enumerate().skip(1) {
            if let Some(a) = (1..4).find(|&a| o[a] != blocks[0].0[a]) {
                return Err(Error::Runtime(format!(
                    "Sizes of tensors must match except in dimension 0. Expected size {} but got \
                     size {} for tensor number {k} in the list.",
                    blocks[0].0[a], o[a]
                )));
            }
        }
        let rows: usize = blocks.iter().map(|(o, _)| o[0]).sum();
        let sh = vec![rows, blocks[0].0[1], blocks[0].0[2], blocks[0].0[3]];
        match &shape {
            Some(s) if *s != sh => {
                return Err(Error::Value(format!(
                    "BundleMultiEcho: the items' bundles differ in shape, {s:?} and {sh:?}"
                )));
            }
            _ => shape = Some(sh.clone()),
        }
        te_check(st, rows)?;
        let mut at = b * sh.iter().product::<usize>();
        for (e, (o, s)) in st.echoes.iter().zip(&blocks) {
            params.extend([tables.len(), usize::from(code(e.dtype())?), at].map(|v| v as f64));
            params.extend(o.iter().chain(s).map(|&v| v as f64));
            tables.extend(e.bytes());
            tables.resize(tables.len().div_ceil(8) * 8, 0);
            at += o.iter().product::<usize>();
            echoes += 1;
        }
    }
    params[2] = echoes as f64;
    let sh = shape.unwrap_or_default();
    let echo_bytes = tables.len();
    let n_at = tables.len();
    tables.extend((0..bn).flat_map(|_| (sh[0] as i64).to_ne_bytes()));
    let a_at = tables.len();
    let eye: [f64; 16] = std::array::from_fn(|i| f64::from(u8::from(i % 5 == 0)));
    tables.extend((0..bn).flat_map(|_| eye.iter().flat_map(|v| v.to_ne_bytes())));
    params.extend([echo_bytes, n_at, a_at].map(|v| v as f64));
    Ok(Plan {
        outputs: vec![
            Output {
                key: "input".into(),
                shape: [vec![bn], sh].concat(),
                dtype: compute,
            },
            Output {
                key: "n_echoes".into(),
                shape: vec![bn],
                dtype: DType::I64,
            },
            Output {
                key: "input.affine".into(),
                shape: vec![bn, 4, 4],
                dtype: DType::F64,
            },
        ],
        tables,
        params,
        // The new image's host fields, as the host collate gives a fresh image's.
        host: ["type", "path", "stem"]
            .iter()
            .zip(["intensity", "", ""])
            .map(|(f, v)| (format!("input.{f}"), vec![Meta::Str(v.into()); bn]))
            .collect(),
        ..Plan::default()
    })
}
