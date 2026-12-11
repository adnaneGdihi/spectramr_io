//! The two homomorphic bias-field stages on a batch (`transforms::project::homomorphic`): the
//! host's float64 element steps and roundings, the Gaussian as the host's two correlate passes
//! (its taps, symmetry and tap order), the per-channel peak a device max and the correction's
//! per-channel centre a fixed-order tree sum. Device `log`/`exp` are within an ulp of libm's,
//! so both run at a stated tolerance. Outputs are new images like `image_key`; when two output
//! keys coincide only the one the host writes last is produced.
//!
//! Params: `[mode (0 decomposition, 1 correction), code (0 f4, 1 f8, 2 c8, 3 c16), planes (B C),
//! W, H, D, k, s1, sym, eps or fraction, writes (bit 0 first output, bit 1 second)]`; tables:
//! the `k` float64 taps.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::conv::symmetry;
use super::super::super::sample::pyrepr;
use super::super::project::homomorphic::{Correction, Decomposition, taps};
use super::heads::shared_options;
use super::{Call, Output, Plan, build, has, image5, input};

fn code(dt: DType, complex_ok: bool, op: &str) -> Result<(f64, DType)> {
    Ok(match dt {
        DType::F32 => (0.0, DType::F32),
        DType::F64 => (1.0, DType::F64),
        DType::C64 if complex_ok => (2.0, DType::F32),
        DType::C128 if complex_ok => (3.0, DType::F64),
        d => {
            return Err(Error::Type(format!(
                "{op} on the plane reads float32 or float64{} images, not torch.{}",
                if complex_ok { " (or complex)" } else { "" },
                d.name()
            )));
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn plan(
    call: &Call,
    mode: f64,
    image: &str,
    keys: [&str; 2],
    code: f64,
    (sigma, k, extra): (f64, usize, f64),
    out_dtypes: [DType; 2],
) -> Result<Plan> {
    let t = input(call, image)?;
    let [b, c, w, h, d] = image5(&call.name, image, t)?;
    if k == 0 {
        return Err(Error::Value("axis 1 out of range or empty weights".into()));
    }
    let g = taps(sigma, k);
    let same = keys[0] == keys[1];
    let mut outputs = Vec::new();
    let mut like = Vec::new();
    for (i, key) in keys.iter().enumerate() {
        if same && i == 0 {
            continue;
        }
        outputs.push(Output {
            key: (*key).into(),
            shape: t.shape.clone(),
            dtype: out_dtypes[i],
        });
        if *key != image {
            like.push(((*key).into(), image.into(), "intensity".into()));
        }
    }
    Ok(Plan {
        reads: vec![image.into()],
        outputs,
        like,
        tables: g.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        params: vec![
            mode,
            code,
            (b * c) as f64,
            w as f64,
            h as f64,
            d as f64,
            k as f64,
            (k / 2) as f64,
            f64::from(symmetry(&g)),
            extra,
            if same { 2.0 } else { 3.0 },
        ],
        ..Plan::default()
    })
}

pub fn decomposition(call: &Call) -> Result<Plan> {
    let st: Decomposition = build(shared_options(call)?.clone())?;
    if !st.enabled {
        return Ok(Plan::default());
    }
    if !has(call, &st.image_key) {
        return Err(Error::Key(format!(
            "HomomorphicBiasField: image key {} is not in the subject.",
            pyrepr::string(&st.image_key)
        )));
    }
    let t = input(call, &st.image_key)?;
    let (c, dt) = code(t.dtype, true, "HomomorphicBiasFieldDecomposition")?;
    let keys = [st.bias_key.as_str(), st.anatomy_key.as_str()];
    let extra = (st.smoothness, st.kernel_size, st.epsilon);
    plan(call, 0.0, &st.image_key, keys, c, extra, [dt, dt])
}

pub fn correction(call: &Call) -> Result<Plan> {
    let st: Correction = build(shared_options(call)?.clone())?;
    let op = "homomorphic_bias_correction";
    if !has(call, &st.image_key) {
        let mut keys: Vec<String> = call
            .inputs
            .iter()
            .map(|(k, _)| k.clone())
            .filter(|k| !k.contains('.'))
            .collect();
        keys.extend(
            call.meta
                .first()
                .into_iter()
                .flatten()
                .map(|(k, _)| k.clone()),
        );
        keys.sort();
        keys.dedup();
        let keys: Vec<String> = keys.iter().map(|k| pyrepr::string(k)).collect();
        return Err(Error::Key(format!(
            "{op}: subject has no {} image (keys: [{}])",
            pyrepr::string(&st.image_key),
            keys.join(", ")
        )));
    }
    let t = input(call, &st.image_key)?;
    if t.dtype.is_complex() {
        return Err(Error::Value(format!(
            "{op} needs a real magnitude image (C, H, W) or (C, W, H, D); got dtype=torch.{}, \
             shape={}",
            t.dtype.name(),
            pyrepr::shape(&t.shape[1..])
        )));
    }
    let (c, dt) = code(t.dtype, false, "HomomorphicBiasFieldCorrection")?;
    let keys = [st.image_key.as_str(), st.store_bias_key.as_str()];
    let extra = (st.smoothness, st.kernel_size, st.foreground_fraction);
    plan(call, 1.0, &st.image_key, keys, c, extra, [t.dtype, dt])
}
