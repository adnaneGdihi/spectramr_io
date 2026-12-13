//! `B0FromEcho` on a batch (`transforms::project::b0_from_echo`): per pixel, the coil sum of
//! `echo1 conj(echo0)` in complex64 in channel order, its angle over `2 pi delta_te`, cast to the
//! plan's float; written as a new image `out_key` `(B, 1, H, W, 1)` with the identity affine the
//! host's new image carries. Each item's `[C, E]` layout goes up as an int32 pair.
//!
//! The angle is float64 `atan2` rounded once, where the host calls float32 `atan2`: at most 1 ulp
//! apart. Params: `[delta_te scale (float32 2 pi delta_te), h w, channels, out code (0 f32, 1 f64,
//! 2 f16), affine at]`; tables: the layouts, then the identity affines.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::project::b0_from_echo::{B0FromEcho, NAME, layout_of};
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, input, meta};

pub fn describe(call: &Call) -> Result<Plan> {
    let st: B0FromEcho = build(shared_options(call)?.clone())?;
    let Some(dte) = st.delta_te else {
        return Ok(Plan::default());
    };
    let bn = batch(call)?;
    let mut tables = Vec::<u8>::new();
    let t = input(call, &st.image_key)?;
    for b in 0..bn {
        let (coils, echoes) = layout_of(meta(call, b, &st.layout_key), &st.layout_key)?;
        if echoes < 2 {
            return Err(Error::Value(format!(
                "bart.b0_from_echo requires >= 2 echoes; got {echoes} along the 'echo' axis."
            )));
        }
        if t.dtype != DType::C64 {
            return Err(Error::Type(format!(
                "{NAME}: {:?} must hold the adjoint's complex64 coil images, got {}",
                st.image_key,
                t.dtype.name()
            )));
        }
        let &[_, n, _, _, one] = &t.shape[..] else {
            return Err(Error::Value(format!(
                "{NAME}: {:?} is not 4-D",
                st.image_key
            )));
        };
        let want = coils.checked_mul(echoes);
        if one != 1 || want != Some(n) {
            return Err(Error::Value(format!(
                "{NAME}: {:?} has shape {:?}; the layout [{coils}, {echoes}] needs ({}, H, W, 1)",
                st.image_key,
                &t.shape[1..],
                want.map_or_else(|| "overflow".to_owned(), |v| v.to_string())
            )));
        }
        tables.extend(
            [coils as i32, echoes as i32]
                .iter()
                .flat_map(|v| v.to_ne_bytes()),
        );
    }
    let (h, w) = (t.shape[2], t.shape[3]);
    let out = st.plan.as_float(DType::F32)?;
    let code = match out {
        DType::F32 => 0.0,
        DType::F64 => 1.0,
        DType::F16 => 2.0,
        d => {
            return Err(Error::Type(format!(
                "{NAME}: no float32 map as {}",
                d.name()
            )));
        }
    };
    tables.resize(tables.len().div_ceil(8) * 8, 0);
    let at = tables.len();
    let eye: [f64; 16] = std::array::from_fn(|i| f64::from(u8::from(i % 5 == 0)));
    tables.extend((0..bn).flat_map(|_| eye.iter().flat_map(|v| v.to_ne_bytes())));
    let div = f64::from((2.0 * std::f64::consts::PI * dte) as f32);
    Ok(Plan {
        reads: vec![st.image_key.clone()],
        outputs: vec![
            Output {
                key: st.out_key.clone(),
                shape: vec![bn, 1, h, w, 1],
                dtype: out,
            },
            Output {
                key: format!("{}.affine", st.out_key),
                shape: vec![bn, 4, 4],
                dtype: DType::F64,
            },
        ],
        tables,
        params: vec![div, (h * w) as f64, t.shape[1] as f64, code, at as f64],
        host: ["type", "path", "stem"]
            .iter()
            .zip(["intensity", "", ""])
            .map(|(f, v)| (format!("{}.{f}", st.out_key), vec![Meta::Str(v.into()); bn]))
            .collect(),
        ..Plan::default()
    })
}
