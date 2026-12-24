//! `BartKspaceDataset` (`bart_dataset.py`), Cartesian: one BART pair per item read whole
//! (`core::cfl`), permuted into the owner's canonical role order (`canonicalize_bart_array`, its
//! two refusals). The family serves `input` as complex k-space `(coil, H, W, L)` (coil 1 when the
//! role is absent; `L` the other leading roles in canonical order) and `kspace` = the canonical
//! k-space as `(2L', H, W, 1)` re/im channels. The row's heads (`specs_files::BART_KSPACE_HEAD`)
//! make the recon: `ifft2c` over (readout, phase) and the coil RSS on the coil stage, `L` to
//! channels `(L, H, W, 1)`, and `DoubleAngleB1` (given `b1_nominal_flip_deg`) from the flip
//! layout this family stamps. `after_heads` casts every real key `as_float` and serves `target`
//! as a real copy of `input`, as the owner does: a `Link::shared` aliases the tensor, so an in-place
//! op on either key would write through. The read pass widens for the double plan, and the coil-first
//! reorder is skipped when it moves only singleton axes; both are bitwise with the former path
//! (`tests_bart_fold.rs`). Dtypes are the owner's: complex64 held as the plan
//! holds it, the recon in that precision. The radial recon is the source `bart_kspace_radial`
//! (`bart_radial`).
//!
//! Equivalence: `kspace` bitwise; the recon and `b1_map` allclose (FFT; measured in
//! `test_bart.py`); bitwise across thread counts. Without a coil role the recon is a one-coil RSS
//! `sqrt(re^2 + im^2)`, within about one ulp of the owner's `abs` (hypot). Peak memory: the
//! payload, the canonical buffer, the coil-first one when the reorder moves data, and `kspace`.

use super::super::core::cfl::Cfl;
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::permute::{permute_map_threads, permute_threads};
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::pyrepr;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{CoilHeadUse, Family, Key};
use super::held::held;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::specs_files::BART_FLIP_LAYOUT;
use super::steps::read_file;
use num_complex::Complex;

/// Mirrors `BART_ROLE_ORDER` (config/schemas/data/bart.py), pinned by a test; option `role_dims` gives each role's BART dim (-1: absent).
#[rustfmt::skip]
pub const ROLES: [&str; 11] = [
    "coil", "echo", "flip", "frame", "repetition", "slice", "map", "readout", "phase", "phase2",
    "spoke",
];

pub struct Bart {
    /// `(role, BART dim)` of the declared roles, in canonical order.
    roles: Vec<(&'static str, usize)>,
    /// Whether the arm derives the B1 map (`b1_nominal_flip_deg` given).
    b1: bool,
    plan: PrecisionPlan,
}

/// Option `role_dims` as the declared `(role, BART dim)` pairs in canonical order, each checked.
pub(super) fn parse_roles(o: &Options<'_>) -> Result<Vec<(&'static str, usize)>> {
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
    Ok(roles)
}

/// `canonicalize_bart_array` of `a` under `roles`: the payload in canonical role order and its
/// shape, with the owner's two refusals.
pub(super) fn canonical(
    roles: &[(&'static str, usize)],
    a: &Array<'static>,
    t: usize,
) -> Result<(Vec<Complex<f32>>, Vec<usize>)> {
    let (perm, shape) = canonical_perm(roles, a)?;
    let src = a.view::<Complex<f32>>()?;
    let mut out = vec![Complex::new(0.0f32, 0.0); src.len()];
    permute_threads(src, a.shape(), &perm, &mut out, t)?;
    Ok((out, shape))
}

/// [`canonical`]'s checks without the copy: the file dim of each canonical axis (then the
/// unmapped singleton dims) and the canonical shape.
fn canonical_perm(
    roles: &[(&'static str, usize)],
    a: &Array<'static>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let dims = a.shape().to_vec();
    let nd = dims.len();
    for &(role, d) in roles {
        if d >= nd {
            return Err(Error::Value(format!(
                "bart_dim_map['{role}']={d} exceeds BART array rank {nd} (shape {}).",
                pyrepr::shape(&dims)
            )));
        }
    }
    let mapped = |d: usize| roles.iter().any(|&(_, e)| e == d);
    if let Some(d) = (0..nd).find(|&d| !mapped(d) && dims[d] != 1) {
        let map: Vec<String> = roles.iter().map(|(r, e)| format!("'{r}': {e}")).collect();
        return Err(Error::Value(format!(
            "BART dim {d} has size {} but no role in bart_dim_map={{{}}}; refusing to \
             silently drop a non-singleton dimension (pitfall #9).",
            dims[d],
            map.join(", ")
        )));
    }
    // `read_file` hands a Fortran-ordered file back in `numpy.load`'s order: C over `dims`.
    let mut perm: Vec<usize> = roles.iter().map(|&(_, d)| d).collect();
    perm.extend((0..nd).filter(|&d| !mapped(d)));
    Ok((perm, roles.iter().map(|&(_, d)| dims[d]).collect()))
}

impl Family for Bart {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let roles = parse_roles(o)?;
        let has = |r: &str| roles.iter().any(|&(n, _)| n == r);
        if !has("readout") || !has("phase") {
            return Err(Error::Value(
                "bart_kspace: the Cartesian recon reads the 'readout' and 'phase' roles".into(),
            ));
        }
        // `DoubleAngleB1` reads and validates the angle; the family owns only the role.
        let b1 = o.head_owned("b1_nominal_flip_deg")?;
        if b1 && !has("flip") {
            return Err(Error::Value(
                "bart_kspace: b1_nominal_flip_deg needs a 'flip' role".into(),
            ));
        }
        Ok(Bart {
            roles,
            b1,
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        self.item_threads(&e.path, scoped_par::threads()?)
    }

    /// The owner's `as_float` on every real key, then `target` as a copy of `input`.
    fn coil_head_use(&self) -> CoilHeadUse {
        CoilHeadUse::Read("`target` is a copy of the recon it leaves")
    }

    fn after_heads(&self, _e: &Entry, it: &mut Item) -> Result<()> {
        for key in ["input", "kspace", "b1_map"] {
            if !it.subject.contains(key) {
                continue;
            }
            let image = it.subject.image_mut(key)?;
            let a = image.take_data()?;
            let to = self.plan.as_float(a.dtype())?;
            image.replace_data(held(a, to)?)?;
        }
        let target = it.subject.image("input")?.clone();
        it.subject.insert("target".to_owned(), Slot::Image(target));
        Ok(())
    }
}

impl Bart {
    /// The item of the pair at `path` on exactly `t` threads.
    pub fn item_threads(&self, path: &str, t: usize) -> Result<Item> {
        let a = read_file::<Cfl>(path)?;
        let (to_canon, shape) = canonical_perm(&self.roles, &a)?;
        let src = a.view::<Complex<f32>>()?;
        // The double plan widens on the read pass rather than in a pass of its own. The payload is
        // freed before `serve` allocates, so the allocator reuses its pages (dam8: 3-9% per item).
        if self.plan.target(DType::C64) == DType::C128 {
            let mut k = vec![Complex::new(0.0f64, 0.0); src.len()];
            let widen = |z: Complex<f32>| Complex::new(f64::from(z.re), f64::from(z.im));
            permute_map_threads(src, a.shape(), &to_canon, &mut k, widen, t)?;
            drop(a);
            return self.serve::<f64>(k, &shape, t);
        }
        let mut k = vec![Complex::new(0.0f32, 0.0); src.len()];
        permute_threads(src, a.shape(), &to_canon, &mut k, t)?;
        drop(a);
        self.serve::<f32>(k, &shape, t)
    }

    fn at(&self, role: &str) -> Option<usize> {
        self.roles.iter().position(|&(r, _)| r == role)
    }

    /// The other leading roles: every canonical axis but coil, readout and phase, in order.
    fn lead(&self, n: usize) -> Vec<usize> {
        let (r, p, coil) = (self.at("readout"), self.at("phase"), self.at("coil"));
        (0..n)
            .filter(|&a| Some(a) != r && Some(a) != p && Some(a) != coil)
            .collect()
    }

    /// The coil stage's `(C, H, W, D)` as canonical axes: coil, readout, phase, the lead innermost.
    fn coil_first(&self, shape: &[usize]) -> Vec<usize> {
        let mut cf: Vec<usize> = self.at("coil").into_iter().collect();
        cf.extend([self.at("readout"), self.at("phase")].map(|a| a.unwrap_or(0)));
        cf.extend(self.lead(shape.len()));
        cf
    }

    /// `k` is the canonical payload.
    fn serve<T: Real + PlaneElem>(
        &self,
        k: Vec<Complex<T>>,
        shape: &[usize],
        t: usize,
    ) -> Result<Item>
    where
        Complex<T>: PlaneElem,
    {
        let n = shape.len();
        let (r, p) = (self.at("readout"), self.at("phase"));
        let (r, p) = (r.unwrap_or(0), p.unwrap_or(0));
        let lead = self.lead(n);
        let c = self.at("coil").map_or(1, |a| shape[a]);
        let d = lead.iter().map(|&a| shape[a]).product::<usize>();
        // The coil stage's order keeps the canonical buffer when the reorder moves only singletons.
        // The strided reorder runs before the split, while `k` is still in cache from the read.
        let cf = self.coil_first(shape);
        let moved: Vec<usize> = cf.iter().copied().filter(|&a| shape[a] != 1).collect();
        let reordered = if moved.windows(2).all(|w| w[0] < w[1]) {
            None
        } else {
            let mut coils = vec![Complex::new(T::ZERO, T::ZERO); k.len()];
            permute_threads(&k, shape, &cf, &mut coils, t)?;
            Some(coils)
        };
        let (kh, kw) = (shape[n - 2], shape[n - 1]);
        let planes = k.len() / (kh * kw).max(1);
        let mut ks = vec![T::ZERO; 2 * k.len()];
        complex_to_channel_stacked(&k, &[planes, kh, kw], 0, &mut ks)?;
        let ks = Array::owned(&[2 * planes, kh, kw, 1], ks)?;
        let coils = Array::owned(&[c, shape[r], shape[p], d], reordered.unwrap_or(k))?;
        let input = Image::new(coils, None, Kind::Scalar, Domain::KSpace)?;
        let mut slots = vec![
            ("input".to_owned(), Slot::Image(input)),
            (
                "kspace".to_owned(),
                Slot::Image(Image::new(ks, None, Kind::Scalar, Domain::Image)?),
            ),
        ];
        if let Some(layout) = self.flip_layout(shape, &lead)? {
            slots.push((BART_FLIP_LAYOUT.to_owned(), Slot::Meta(layout)));
        }
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order: ["input", "target", "kspace"].map(str::to_owned).to_vec(),
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }

    /// `[flip count, channel stride]` of the recon's channels for `DoubleAngleB1`: the stride is
    /// the product of the leading roles after `flip` (the owner's `[0]` on the others).
    fn flip_layout(&self, shape: &[usize], lead: &[usize]) -> Result<Option<Meta>> {
        let (true, Some(f)) = (self.b1, self.at("flip")) else {
            return Ok(None);
        };
        let stride = lead
            .iter()
            .filter(|&&a| a > f)
            .map(|&a| shape[a])
            .product::<usize>();
        Ok(Some(Meta::List(vec![
            layout_int(shape[f])?,
            layout_int(stride)?,
        ])))
    }
}

/// One stamped layout value as the `Meta` int the stage reads; a value past int64 is refused.
pub(super) fn layout_int(v: usize) -> Result<Meta> {
    i64::try_from(v)
        .map(Meta::Int)
        .map_err(|_| Error::Value(format!("bart_kspace: flip layout value {v} exceeds int64")))
}
