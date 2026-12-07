//! `BartKspaceDataset` (`bart_dataset.py`), Cartesian: one BART pair per item read whole
//! (`core::cfl`), permuted into the owner's canonical role order (`canonicalize_bart_array`, its
//! two refusals), then `input`/`target` (a copy) = `ifft2c` over (readout, phase), RSS over `coil`
//! (or the magnitude), leading roles folded into channels `(C, H, W, 1)`; `kspace` = the canonical
//! k-space as `(2L, H, W, 1)` re/im channels; `b1_map` (given `b1_nominal_flip_deg`) =
//! `arccos(clamp(|S_1| / (2 |S_0| + 1e-8))) / alpha` from the recon's flip 0 and 1 channels (other
//! leading roles at 0, the owner's `[0]`). Dtypes are the owner's: complex64 held as the plan holds
//! it, the recon in that precision, every key `as_float`. The radial recon (a non-uniform FFT) is a
//! planned option (`planned::BART`). Equivalence: `kspace` bitwise; the recon and `b1_map`
//! allclose (FFT; measured in `test_bart.py`); bitwise across thread counts. Peak memory: three
//! complex arrays of the payload's size plus the outputs.

use super::super::core::cfl::Cfl;
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::math::permute::permute_threads;
use super::super::kernels::math::reduce::{Magnitude, rss_threads};
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::pyrepr;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::held::held;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::read_file;
use num_complex::Complex;

/// The owner's `_CANONICAL_ROLE_ORDER`; option `role_dims` gives each role's BART dim (-1: absent).
#[rustfmt::skip]
pub const ROLES: [&str; 11] = [
    "coil", "echo", "flip", "frame", "repetition", "slice", "map", "readout", "phase", "phase2",
    "spoke",
];

/// Real types the recon runs in.
pub trait Precision: Real + FftReal + PlaneElem {
    fn acos(self) -> Self;
}
impl Precision for f32 {
    fn acos(self) -> f32 {
        f32::acos(self)
    }
}
impl Precision for f64 {
    fn acos(self) -> f64 {
        f64::acos(self)
    }
}

pub struct Bart {
    /// `(role, BART dim)` of the declared roles, in canonical order.
    roles: Vec<(&'static str, usize)>,
    flip_deg: Option<f64>,
    plan: PrecisionPlan,
}

impl Family for Bart {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let raw = o.ints("role_dims")?;
        if raw.len() != ROLES.len() {
            return Err(Error::Value(format!(
                "bart_kspace option role_dims holds {} dims; one per role of {ROLES:?}",
                raw.len()
            )));
        }
        let mut roles = Vec::new();
        for (&role, &d) in ROLES.iter().zip(&raw) {
            if d == -1 {
                continue;
            }
            if !(0..=15).contains(&d) {
                return Err(Error::Value(format!(
                    "bart_dim_map['{role}']={d} is outside the BART dim range [0, 15]."
                )));
            }
            if roles.iter().any(|&(_, e)| e == d as usize) {
                return Err(Error::Value(format!(
                    "bart_dim_map assigns the same BART dim index to two roles: dim {d}."
                )));
            }
            roles.push((role, d as usize));
        }
        let has = |r: &str| roles.iter().any(|&(n, _)| n == r);
        if !has("readout") || !has("phase") {
            return Err(Error::Value(
                "bart_kspace: the Cartesian recon reads the 'readout' and 'phase' roles".into(),
            ));
        }
        let flip_deg = if o.given("b1_nominal_flip_deg") {
            let f = o.float("b1_nominal_flip_deg")?;
            if !(f.is_finite() && f > 0.0) || !has("flip") {
                return Err(Error::Value(format!(
                    "bart_kspace: b1_nominal_flip_deg={f} needs a positive value and a 'flip' role"
                )));
            }
            Some(f)
        } else {
            None
        };
        Ok(Bart {
            roles,
            flip_deg,
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        self.item_threads(&e.path, scoped_par::threads()?)
    }
}

impl Bart {
    /// The item of the pair at `path` on exactly `t` threads.
    pub fn item_threads(&self, path: &str, t: usize) -> Result<Item> {
        let (k, shape) = self.canonical(&read_file::<Cfl>(path)?, t)?;
        if self.plan.target(DType::C64) == DType::C128 {
            let k = k
                .iter()
                .map(|z| Complex::new(f64::from(z.re), f64::from(z.im)))
                .collect();
            return self.serve::<f64>(k, &shape, t);
        }
        self.serve::<f32>(k, &shape, t)
    }

    /// `canonicalize_bart_array`: the payload in canonical role order and its shape.
    fn canonical(&self, a: &Array<'static>, t: usize) -> Result<(Vec<Complex<f32>>, Vec<usize>)> {
        let dims = a.shape().to_vec();
        let nd = dims.len();
        for &(role, d) in &self.roles {
            if d >= nd {
                return Err(Error::Value(format!(
                    "bart_dim_map['{role}']={d} exceeds BART array rank {nd} (shape {}).",
                    pyrepr::shape(&dims)
                )));
            }
        }
        let mapped = |d: usize| self.roles.iter().any(|&(_, e)| e == d);
        if let Some(d) = (0..nd).find(|&d| !mapped(d) && dims[d] != 1) {
            let map: Vec<String> = self
                .roles
                .iter()
                .map(|(r, e)| format!("'{r}': {e}"))
                .collect();
            return Err(Error::Value(format!(
                "BART dim {d} has size {} but no role in bart_dim_map={{{}}}; refusing to \
                 silently drop a non-singleton dimension (pitfall #9).",
                dims[d],
                map.join(", ")
            )));
        }
        // The reader's bytes are Fortran-ordered: the C array of the reversed dims.
        let rev: Vec<usize> = dims.iter().rev().copied().collect();
        let axis = |d: usize| nd - 1 - d;
        let mut perm: Vec<usize> = self.roles.iter().map(|&(_, d)| axis(d)).collect();
        perm.extend((0..nd).filter(|&d| !mapped(d)).map(axis));
        let src = a.view::<Complex<f32>>()?;
        let mut out = vec![Complex::new(0.0f32, 0.0); src.len()];
        permute_threads(src, &rev, &perm, &mut out, t)?;
        Ok((out, self.roles.iter().map(|&(_, d)| dims[d]).collect()))
    }

    fn at(&self, role: &str) -> Option<usize> {
        self.roles.iter().position(|&(r, _)| r == role)
    }

    fn image<T: PlaneElem>(&self, shape: &[usize], v: Vec<T>) -> Result<Slot<'static>> {
        let a = Array::owned(shape, v)?;
        let to = self.plan.as_float(a.dtype())?;
        Ok(Slot::Image(Image::new(
            held(a, to)?,
            None,
            Kind::Scalar,
            Domain::Image,
        )?))
    }

    fn serve<T: Precision>(&self, k: Vec<Complex<T>>, shape: &[usize], t: usize) -> Result<Item>
    where
        Complex<T>: Magnitude<R = T> + PlaneElem,
    {
        let n = shape.len();
        let (r, p) = (self.at("readout"), self.at("phase"));
        let (r, p) = (r.unwrap_or(0), p.unwrap_or(0));
        let others: Vec<usize> = (0..n).filter(|&a| a != r && a != p).collect();
        let mut perm = others.clone();
        perm.extend([r, p]);
        let (h, w) = (shape[r], shape[p]);
        let hw = h * w;
        let mut img = vec![Complex::new(T::ZERO, T::ZERO); k.len()];
        permute_threads(&k, shape, &perm, &mut img, t)?;
        fft2c(&mut img, (h, w, 1), Dir::Inverse, t)?;
        // Coil is the first canonical role, so it leads the recon's axes when present.
        let mag: Vec<T> = match self.at("coil") {
            Some(_) => {
                let c = shape[0];
                let post = img.len() / c.max(1);
                let mut out = vec![T::ZERO; post];
                rss_threads(&img, &[1, c, post], 1, &mut out, t)?;
                out
            }
            None => img.iter().map(|z| z.magnitude()).collect(),
        };
        drop(img);
        let channels = mag.len() / hw.max(1);
        let b1 = self.b1(&mag, shape, &others, hw)?;
        let (kh, kw) = (shape[n - 2], shape[n - 1]);
        let lead = k.len() / (kh * kw).max(1);
        let mut ks = vec![T::ZERO; 2 * k.len()];
        complex_to_channel_stacked(&k, &[lead, kh, kw], 0, &mut ks)?;
        let one = [channels, h, w, 1];
        let mut slots = vec![
            ("input".to_owned(), self.image(&one, mag.clone())?),
            ("target".to_owned(), self.image(&one, mag)?),
            ("kspace".to_owned(), self.image(&[2 * lead, kh, kw, 1], ks)?),
        ];
        if let Some(b1) = b1 {
            slots.push(("b1_map".to_owned(), self.image(&[1, h, w, 1], b1)?));
        }
        let order = slots.iter().map(|(k, _)| k.clone()).collect();
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }

    /// `_b1_map_from_dam` from the recon magnitudes `(leading..., H, W)` (coil reduced).
    fn b1<T: Precision>(
        &self,
        mag: &[T],
        shape: &[usize],
        others: &[usize],
        hw: usize,
    ) -> Result<Option<Vec<T>>> {
        let (Some(deg), Some(f)) = (self.flip_deg, self.at("flip")) else {
            return Ok(None);
        };
        if shape[f] < 2 {
            return Err(Error::Value(format!(
                "bart.b1_from_dam requires >= 2 flip measurements; got {} along the 'flip' axis.",
                shape[f]
            )));
        }
        let coil = self.at("coil");
        let after = others
            .iter()
            .skip_while(|&&a| a != f)
            .skip(1)
            .filter(|&&a| Some(a) != coil);
        let stride = after.map(|&a| shape[a]).product::<usize>() * hw;
        let (s1, s2) = (&mag[..hw], &mag[stride..stride + hw]);
        let alpha = <T as Real>::from_f64(deg.to_radians());
        let (two, eps, one) = (
            <T as Real>::from_f64(2.0),
            <T as Real>::from_f64(1e-8),
            <T as Real>::from_f64(1.0),
        );
        Ok(Some(
            s1.iter()
                .zip(s2)
                .map(|(&a, &b)| {
                    let q = b / (two * a + eps);
                    // torch's clamp: NaN passes through.
                    let q = if q < T::ZERO - one {
                        T::ZERO - one
                    } else if q > one {
                        one
                    } else {
                        q
                    };
                    q.acos() / alpha
                })
                .collect(),
        ))
    }
}
