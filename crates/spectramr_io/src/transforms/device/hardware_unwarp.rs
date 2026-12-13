//! `HardwareUnwarp` on the device: `image_key` `(B, C, I, J, K)` pulled back through the item's
//! calibrated harmonic warp. One thread per voxel evaluates the host's float64 field (six
//! fixed-point steps of `hardware_field::observed`, the Jacobian factor by cofactors) in the host's
//! sum order, writes the offset `x - r` into `displacement_key` and the float32 grid point; a
//! second pass samples with the host's trilinear rule (`border`, `align_corners=True`) and applies
//! the factor. The powers `p ** e` are CUDA's `pow` (the host's is libm's), so the field agrees to
//! float64 ulps and the image within the grid's float32 rounding (REPIN.md).
//!
//! Tables: int32 `(n_mono, n_b, poly, coeff, exps, mult)` offsets per block, then the uint32
//! exponents, then the float64 values (polynomials, coefficients, multipliers), the items'
//! `(lin, t, inv)` and the centre. Params: `[blocks, top, jacobian, ints, exps, geo, floats]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::project::hardware_field::{Tables, inv3};
use super::super::project::hardware_unwarp::HardwareUnwarp;
use super::super::project::intensity_aug::torch_int_name;
use super::{Call, Output, Plan, build, host_affine, image5, input, like, same_as};

const NAME: &str = "HardwareUnwarp";
/// The device's power table holds exponents up to this.
const TOP: usize = 16;

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {NAME} status {code}")
}

/// The blocks as the device reads them: `(ints, exps, floats)`.
fn flatten(st: &HardwareUnwarp) -> (Vec<i32>, Vec<u32>, Vec<f64>) {
    let t = Tables::new(&st.blocks);
    let (mut ints, mut exps, mut fl) = (Vec::new(), Vec::new(), Vec::new());
    for (bi, b) in st.blocks.iter().enumerate() {
        let (nm, nb) = (b.exps.len(), b.coeffs.len());
        let poly = fl.len();
        fl.extend(&b.poly);
        let coeff = fl.len();
        fl.extend(&b.coeffs);
        let (eo, mo) = (exps.len(), fl.len());
        let mut mults = Vec::new();
        for table in t.derivatives(bi) {
            for (e, m) in table {
                exps.extend(e);
                mults.push(*m);
            }
        }
        fl.extend(mults);
        ints.extend([nm, nb, poly, coeff, eo, mo].map(|v| v as i32));
    }
    (ints, exps, fl)
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = build::<HardwareUnwarp>(call.items[0].clone())?;
    for item in &call.items[1..] {
        let o = build::<HardwareUnwarp>(item.clone())?;
        let same = (&o.image_key, o.apply_jacobian, &o.displacement_key)
            == (&st.image_key, st.apply_jacobian, &st.displacement_key)
            && o.center == st.center
            && format!("{:?}", o.blocks) == format!("{:?}", st.blocks);
        if !same {
            return Err(Error::Unsupported(format!(
                "{NAME}: the items of one device call must share the stage's options"
            )));
        }
    }
    if st.chunk_size < 1 {
        return Err(Error::Value(format!(
            "chunk_size must be >= 1, got {}",
            st.chunk_size
        )));
    }
    let key = st.image_key.as_str();
    let x = input(call, key).map_err(|_| {
        let keys: Vec<&str> = call.inputs.iter().map(|(k, _)| k.as_str()).collect();
        Error::Key(format!(
            "hardware_unwarp: subject has no {} image; keys are {keys:?}",
            pyrepr::string(key)
        ))
    })?;
    let [b, _, ni, nj, nk] = image5(NAME, key, x)?;
    if x.shape.len() != 5 || [ni, nj, nk].iter().any(|&n| n < 2) {
        return Err(Error::Value(format!(
            "hardware_unwarp is a 3-D resampling and needs (C, I, J, K) with every spatial extent \
             >= 2, got {}; apply it before slicing",
            pyrepr::shape(&x.shape[1..])
        )));
    }
    let wide = match x.dtype {
        DType::F32 | DType::C64 => false,
        DType::F64 | DType::C128 => true,
        DType::F16 | DType::BF16 => {
            return Err(Error::Type(format!(
                "HardwareUnwarp on the plane samples float32/64 and complex images, not torch.{} \
                 (the owner samples on a half-precision grid)",
                x.dtype.name()
            )));
        }
        d => {
            return Err(Error::Unsupported(format!(
                "\"grid_sampler3d_cpu\" not implemented for '{}'",
                torch_int_name(d).unwrap_or(d.name())
            )));
        }
    };
    let (ints, exps, mut fl) = flatten(&st);
    let top = Tables::new(&st.blocks).top();
    if top > TOP {
        return Err(Error::Unsupported(format!(
            "{NAME}: monomial degree {top} exceeds the device's {TOP}"
        )));
    }
    let geo = fl.len();
    for k in 0..b {
        let a = host_affine(call, k, key)?
            .ok_or_else(|| Error::Value(format!("{NAME}: item {k} has no {key}.affine")))?;
        let lin = [0, 1, 2].map(|r| [a[r][0], a[r][1], a[r][2]]);
        let inv = inv3(&lin).ok_or_else(|| {
            Error::Value("linalg.inv: the image affine's linear part is singular".into())
        })?;
        fl.extend(lin.iter().flatten());
        fl.extend([a[0][3], a[1][3], a[2][3]]);
        fl.extend(inv.iter().flatten());
    }
    fl.extend(st.center);
    let mut tables: Vec<u8> = fl.iter().flat_map(|v| v.to_ne_bytes()).collect();
    tables.extend(ints.iter().flat_map(|v| v.to_ne_bytes()));
    tables.extend(exps.iter().flat_map(|v| v.to_ne_bytes()));
    let dt = if wide { DType::F64 } else { DType::F32 };
    let outputs = vec![
        same_as(key, x),
        Output {
            key: st.displacement_key.clone(),
            shape: vec![b, 3, ni, nj, nk],
            dtype: dt,
        },
    ];
    Ok(Plan {
        reads: vec![key.into()],
        outputs,
        tables,
        params: [
            st.blocks.len(),
            top,
            usize::from(st.apply_jacobian),
            ints.len(),
            exps.len(),
            geo,
            fl.len(),
        ]
        .map(|v| v as f64)
        .to_vec(),
        like: vec![like(&st.displacement_key, key, "intensity")],
        ..Plan::default()
    })
}
