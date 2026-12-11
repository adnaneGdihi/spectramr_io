//! `GraphEncodingTransform` on a batch (`transforms::project::graph_encoding`): `graph_nodes`
//! `(B, D, N', 5)` gathered on the device, the coordinates the host's float32 `linspace` and the
//! subsample the host's own per-item permutation (drawn from each item's `file_id` and
//! `slice_index`), uploaded as int32 node indices; the three ints are int64 `(B,)` uploads.
//! Bitwise. Params: `[code, c, h, w, d, keep, permuted, ints at, perm at]`; tables: `kx`, `ky`
//! (float32), the ints, the indices `(B, D, keep)`. Codes in `CODES` order.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Entry;
use super::super::project::graph_encoding::{GraphEncoding, NODE, order, unported};
use super::super::stage::StageCtx;
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, has, input, meta};

/// The source dtypes, in kernel-code order.
pub const CODES: [DType; 12] = [
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
];

pub fn describe(call: &Call) -> Result<Plan> {
    let st: GraphEncoding = build(shared_options(call)?.clone())?;
    if !has(call, "kspace") {
        return Ok(Plan::default());
    }
    let max_nodes = st.checked()?;
    let t = input(call, "kspace")?;
    let &[_, c, h, w, d] = &t.shape[..] else {
        return Err(Error::Value(format!(
            "graph_encoding: kspace is (C, H, W, D), got {:?}",
            &t.shape[1..]
        )));
    };
    if c == 0 {
        return Err(Error::Value(
            "graph_encoding: kspace has no channels (C == 0)".into(),
        ));
    }
    let code = CODES
        .iter()
        .position(|&x| x == t.dtype)
        .ok_or_else(|| unported(t.dtype))?;
    let out = match t.dtype {
        DType::F64 | DType::C64 | DType::C128 => t.dtype,
        _ => DType::F32,
    };
    let bn = batch(call)?;
    let (n, keep) = (h * w, (h * w).min(max_nodes));
    let axis = |m: usize| -> Vec<f32> {
        if st.normalize_coords {
            linspace_f32(-1.0, 1.0, m)
        } else {
            (0..m).map(|i| i as f32).collect()
        }
    };
    let mut tables: Vec<u8> = axis(w)
        .into_iter()
        .chain(axis(h))
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    tables.resize(tables.len().div_ceil(8) * 8, 0);
    let ints_at = tables.len();
    for v in [st.k_neighbors, h as i64, w as i64] {
        tables.extend((0..bn).flat_map(|_| v.to_ne_bytes()));
    }
    let permuted = max_nodes < n;
    let perm_at = tables.len();
    if permuted {
        for b in 0..bn {
            let e = |k: &str| meta(call, b, k).map(|m| Entry::Meta(m.clone()));
            let keys = || {
                let mut k: Vec<&str> = call.meta[b].iter().map(|(n, _)| n.as_str()).collect();
                k.extend(
                    call.inputs
                        .iter()
                        .map(|(n, _)| n.as_str())
                        .filter(|n| !n.contains('.')),
                );
                k.sort_unstable();
                pyrepr::list(&k)
            };
            let stream = StageCtx::per_sample_stream_of(
                (e("file_id").as_ref(), e("slice_index").as_ref()),
                "graph_encoding",
                st.run_seed,
                None,
                keys,
            )?;
            for dd in 0..d {
                let o = order(n, keep, Some(stream), dd)?;
                tables.extend(o.iter().flat_map(|&q| (q as i32).to_ne_bytes()));
            }
        }
    }
    Ok(Plan {
        reads: vec!["kspace".into()],
        outputs: [("graph_nodes", vec![bn, d, keep, NODE], out)]
            .into_iter()
            .chain(["graph_k_neighbors", "graph_h", "graph_w"].map(|k| (k, vec![bn], DType::I64)))
            .map(|(k, shape, dtype)| Output {
                key: k.into(),
                shape,
                dtype,
            })
            .collect(),
        tables,
        params: [
            code,
            c,
            h,
            w,
            d,
            keep,
            usize::from(permuted),
            ints_at,
            perm_at,
        ]
        .map(|v| v as f64)
        .to_vec(),
        ..Plan::default()
    })
}
