//! `CentredFit` on the device: the array field `key` cropped or zero-padded about its centre to
//! the target shape, one gather (`backend::cuda::subject::crop_pad`) with a channel map, since
//! the fit may change the leading axis too. No target shape is the host's no-op: a copy.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::pad::centred_fit_map;
use super::super::stage::centred_fit::CentredFit;
use super::{Call, Output, Plan, batch, build, input};

pub fn describe(call: &Call) -> Result<Plan> {
    let mut fits = call.items.iter().map(|o| build::<CentredFit>(o.clone()));
    let f = fits
        .next()
        .ok_or_else(|| Error::Value("CentredFit: no items".into()))??;
    for g in fits {
        let g = g?;
        if (&g.key, &g.shape) != (&f.key, &f.shape) {
            return Err(Error::Unsupported(
                "CentredFit: the items of one device call must share key and shape".into(),
            ));
        }
    }
    let t = input(call, &f.key)?;
    if !matches!(t.dtype.size(), 1 | 2 | 4 | 8 | 16) {
        return Err(Error::Unsupported(format!(
            "CentredFit: {:?} of {:?} has no device gather",
            f.key, t.dtype
        )));
    }
    let src = &t.shape[1..];
    let dst = f.shape.clone().unwrap_or_else(|| src.to_vec());
    if dst.len() != src.len() || !(1..=4).contains(&src.len()) {
        return Err(Error::Value(format!(
            "CentredFit: {:?} has {} axes, the target shape {dst:?} has {} (the device fits 1 to 4)",
            f.key,
            src.len(),
            dst.len()
        )));
    }
    let pad = |v: &[usize]| {
        let mut d = [1usize; 4];
        d[4 - v.len()..].copy_from_slice(v);
        d
    };
    let (s4, d4) = (pad(src), pad(&dst));
    let map = |a: usize| -> Vec<i32> {
        centred_fit_map(s4[a], d4[a])
            .iter()
            .map(|&v| v.max(-1) as i32)
            .collect()
    };
    let b = batch(call)?;
    let spatial: Vec<i32> = (1..4).flat_map(map).collect();
    let chan = map(0);
    let mut tables: Vec<u8> = Vec::new();
    for _ in 0..b {
        tables.extend(spatial.iter().flat_map(|v| v.to_ne_bytes()));
    }
    for _ in 0..b {
        tables.extend(chan.iter().flat_map(|v| v.to_ne_bytes()));
    }
    tables.resize(tables.len().div_ceil(16) * 16 + 16 * b, 0);
    let mut shape = vec![b];
    shape.extend(&dst);
    Ok(Plan {
        warnings: Vec::new(),
        host: Vec::new(),
        drops: Vec::new(),
        like: Vec::new(),
        reads: vec![f.key.clone()],
        outputs: vec![Output {
            key: f.key.clone(),
            shape,
            dtype: t.dtype,
        }],
        tables,
        status: false,
        params: [d4[1], d4[2], d4[3], 0, d4[0]].map(|v| v as f64).to_vec(),
    })
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: CentredFit status {code}")
}
