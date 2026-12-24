//! `ComplementaryRepMasking` (`data/transforms/complementary_rep_masking.py:186`): `input`
//! (`(C, H, W, S)`, any dtype) and `input_alt` multiplied by `M1`; `mask` = M1, `loss_mask` = M2,
//! `measured_kspace` (the masked input) and `support_mask` added as scalar images with the
//! input's affine, and `realised_acceleration` (0-d float32, the mean achieved R over slices)
//! written first. `equispaced` keeps every R-th supported column plus the centre band, so R is
//! its line step and the achieved R is lower. `partial_fourier` keeps one run of the supported
//! columns from one edge past the centre, at acceleration 1. The masks of each slice come from [`rep_draw`](crate::masks::rep_draw).
//!
//! A column is supported when any `|x| > 0` over coils and rows (complex: `sqrt(re^2 + im^2)` in
//! the data's precision, as torch's vectorised `abs`). The product is torch's: an integer times
//! 0/1, a float `x * m`, a complex `(re m - im 0, re 0 + im m)`, float16/bfloat16 through float32.
//! Peak memory: the masked input (`input` and `measured_kspace` share it) and three float32 mask
//! volumes.

use super::super::super::coils::apply::CoilElem;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::{BF16, F16};
use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::{Draw, Given, Pattern};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::Kind;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, image_like, put};
use super::rep_spec::TAG;
use num_complex::Complex;

pub struct ComplementaryRepMasking {
    pub acceleration: f64,
    pub center_fraction: f64,
    pub mode: Mode,
    pub seed: i64,
    pub pattern: Pattern,
    pub pattern_name: String,
}

/// An element whose column counts as supported; its product with a mask is [`CoilElem::times`].
trait Support: PlaneElem + CoilElem {
    fn nonzero(self) -> bool;
}

macro_rules! ints {
    ($($t:ty),*) => {$(
        impl Support for $t {
            fn nonzero(self) -> bool { self != 0 }
        }
    )*};
}
ints!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! floats {
    ($($t:ty),*) => {$(
        impl Support for $t {
            fn nonzero(self) -> bool { self.abs() > 0.0 }
        }
        impl Support for Complex<$t> {
            fn nonzero(self) -> bool { self.re * self.re + self.im * self.im > 0.0 }
        }
    )*};
}
floats!(f32, f64);

impl Support for F16 {
    fn nonzero(self) -> bool {
        self.to_f32().abs() > 0.0
    }
}

impl Support for BF16 {
    fn nonzero(self) -> bool {
        self.to_f32().abs() > 0.0
    }
}

/// `(W, S)` column support of a `(C, H, W, S)` array.
fn support<T: Support>(x: &[T], sh: &[usize]) -> Vec<u8> {
    let ws = sh[2] * sh[3];
    let mut out = vec![0u8; ws];
    if ws == 0 {
        return out;
    }
    // Row by row on the unit-stride axis, so the test vectorises; the flag is an OR either way.
    for row in x.chunks(ws) {
        for (o, &v) in out.iter_mut().zip(row) {
            *o |= u8::from(v.nonzero());
        }
    }
    out
}

/// `x * m` with `m` `(H, W, S)` broadcast over channels.
fn masked<T: Support>(x: &[T], m: &[u8]) -> Vec<T> {
    let n = m.len();
    let mut out = Vec::with_capacity(x.len());
    if n == 0 {
        return out;
    }
    let planes = x.chunks_exact(n);
    let rest = planes.remainder();
    for plane in planes.chain(std::iter::once(rest)) {
        out.extend(plane.iter().zip(m).map(|(&v, &k)| v.times(k != 0)));
    }
    out
}

macro_rules! by_dtype {
    ($a:expr, $f:ident ( $($arg:expr),* )) => {
        match $a.dtype() {
            DType::I8 => $f($a.view::<i8>()?, $($arg),*),
            DType::U8 => $f($a.view::<u8>()?, $($arg),*),
            DType::I16 => $f($a.view::<i16>()?, $($arg),*),
            DType::U16 => $f($a.view::<u16>()?, $($arg),*),
            DType::I32 => $f($a.view::<i32>()?, $($arg),*),
            DType::U32 => $f($a.view::<u32>()?, $($arg),*),
            DType::I64 => $f($a.view::<i64>()?, $($arg),*),
            DType::U64 => $f($a.view::<u64>()?, $($arg),*),
            DType::F16 => $f($a.view::<F16>()?, $($arg),*),
            DType::BF16 => $f($a.view::<BF16>()?, $($arg),*),
            DType::F32 => $f($a.view::<f32>()?, $($arg),*),
            DType::F64 => $f($a.view::<f64>()?, $($arg),*),
            DType::C64 => $f($a.view::<Complex<f32>>()?, $($arg),*),
            DType::C128 => $f($a.view::<Complex<f64>>()?, $($arg),*),
            DType::Bool => Err(Error::Type("a bool image is not k-space".into())),
        }
    };
}

fn apply_mask(x: &Array<'_>, m: &[u8]) -> Result<Array<'static>> {
    fn go<T: Support>(v: &[T], m: &[u8], sh: &[usize]) -> Result<Array<'static>> {
        Array::owned(sh, masked(v, m))
    }
    let sh = x.shape().to_vec();
    by_dtype!(x, go(m, &sh))
}

/// `str(file_id)` of a str or int entry; `None` when absent or `None`.
fn file_id(s: &Subject<'_>) -> Result<Option<String>> {
    Ok(match s.get("file_id") {
        None | Some(Entry::Meta(Meta::None)) => None,
        Some(Entry::Meta(Meta::Str(v))) => Some(v.clone()),
        Some(Entry::Meta(Meta::Int(v))) => Some(v.to_string()),
        Some(_) => {
            return Err(Error::Type(
                "ComplementaryRepMasking on the plane seeds from a str or int file_id".into(),
            ));
        }
    })
}

/// `int(subject["slice_index"])` of an int, a float or a one-element integer or float tensor.
fn slice_index(s: &Subject<'_>) -> Result<Option<i64>> {
    let one = |a: &Array<'_>| -> Result<i64> {
        if a.len() != 1 {
            return Err(Error::Value(
                "only one element tensors can be converted to Python scalars".into(),
            ));
        }
        Ok(match a.dtype() {
            DType::I64 => a.view::<i64>()?[0],
            DType::I32 => i64::from(a.view::<i32>()?[0]),
            DType::I16 => i64::from(a.view::<i16>()?[0]),
            DType::U8 => i64::from(a.view::<u8>()?[0]),
            DType::F32 => a.view::<f32>()?[0] as i64,
            DType::F64 => a.view::<f64>()?[0] as i64,
            d => return Err(Error::Type(format!("slice_index of {}", d.torch_name()))),
        })
    };
    Ok(match s.get("slice_index") {
        None | Some(Entry::Meta(Meta::None)) => None,
        Some(Entry::Meta(Meta::Int(v))) => Some(*v),
        Some(Entry::Meta(Meta::Float(v))) => Some(v.trunc() as i64),
        Some(Entry::Array { data, .. }) => Some(one(data)?),
        Some(_) => return Err(Error::Type("slice_index must be a number".into())),
    })
}

impl Stage for ComplementaryRepMasking {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let Some(fid) = file_id(s)? else {
            let keys: Vec<String> = s.sorted_keys().into_iter().map(str::to_string).collect();
            return Err(Error::Value(format!(
                "complementary_rep_masking seeds its masks from `file_id` so that validation is \
                 reproducible, and this subject carries none (keys: {}).",
                pyrepr::list(&keys)
            )));
        };
        let x = s.image("input")?.data();
        let sh = x.shape().to_vec();
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        fn sup<T: Support>(v: &[T], sh: &[usize]) -> Result<Vec<u8>> {
            Ok(support(v, sh))
        }
        let cols = by_dtype!(x, sup(&sh))?;
        let ids: Vec<i64> = match (d, slice_index(s)?) {
            (1, Some(i)) => vec![i],
            _ => (0..d as i64).collect(),
        };
        // The owner's per-slice draws (parity); the masks' own streams count no counter draw.
        let given = ctx.replayed_as::<Vec<Given>>(TAG, "draws", 0)?;
        if let Some(g) = &given
            && g.len() != d
        {
            return Err(Error::Value(format!(
                "{} given draws for {d} slices",
                g.len()
            )));
        }
        let (mut m1, mut m2) = (vec![0u8; h * w * d], vec![0u8; h * w * d]);
        let mut achieved = Vec::with_capacity(d);
        for (k, &id) in ids.iter().enumerate() {
            let col: Vec<u8> = (0..w).map(|j| cols[j * d + k]).collect();
            let draw = Draw {
                pattern: self.pattern,
                name: &self.pattern_name,
                acceleration: self.acceleration,
                center_fraction: self.center_fraction,
                mode: self.mode,
                seed: self.seed,
                file_id: &fid,
                given: given.as_ref().map(|g| &g[k]),
            };
            let (a, b) = if self.pattern.is_lines() {
                let (a, b) = draw.lines(&col, id)?;
                let n1 = a.iter().filter(|&&v| v != 0).count();
                let n_sup = col.iter().filter(|&&v| v != 0).count();
                achieved.push(n_sup as f64 / n1 as f64);
                (
                    (0..h * w).map(|q| a[q % w]).collect(),
                    (0..h * w).map(|q| b[q % w]).collect(),
                )
            } else {
                let (a, b, r) = draw.grid(&col, h, id)?;
                achieved.push(r);
                (a, b)
            };
            for q in 0..h * w {
                m1[q * d + k] = a[q];
                m2[q * d + k] = b[q];
            }
        }
        let mean = achieved.iter().sum::<f64>() / achieved.len() as f64;
        let input = s.image("input")?;
        let mut masked_input = apply_mask(input.data(), &m1)?;
        masked_input.canonical_nan();
        // `measured_kspace` is the masked input itself (the owner's link), one read-only buffer.
        let masked_input = masked_input.into_shared();
        let f32s = |m: &[u8]| m.iter().map(|&v| f32::from(v)).collect::<Vec<f32>>();
        let vol = [1, h, w, d];
        let mask = image_like(Array::owned(&vol, f32s(&m1))?, input, Kind::Scalar)?;
        let measured = image_like(masked_input.clone(), input, Kind::Scalar)?;
        let loss = image_like(Array::owned(&vol, f32s(&m2))?, input, Kind::Scalar)?;
        let sup_vol: Vec<f32> = (0..h * w * d)
            .map(|q| f32::from(cols[q % (w * d)]))
            .collect();
        let support_mask = image_like(Array::owned(&vol, sup_vol)?, input, Kind::Scalar)?;
        s.insert_array(
            "realised_acceleration",
            Array::owned(&[], vec![mean as f32])?,
            false,
        );
        put(s, "input", masked_input)?;
        if s.contains("input_alt") {
            let mut alt = apply_mask(s.image("input_alt")?.data(), &m1)?;
            alt.canonical_nan();
            put(s, "input_alt", alt)?;
        }
        s.insert("mask".into(), mask);
        s.insert("measured_kspace".into(), measured);
        s.insert("loss_mask".into(), loss);
        s.insert("support_mask".into(), support_mask);
        Ok(())
    }
}
