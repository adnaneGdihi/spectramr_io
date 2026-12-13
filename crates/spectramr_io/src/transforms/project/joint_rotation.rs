//! `JointKSpaceImageRotation` (`data/transforms/joint_rotation.py:144`): one group element per
//! sample, an angle `u 2π` (`u` uniform) and for `SE2` an integer shift `(dy, dx)` uniform in
//! `[-max_shift_px, max_shift_px]`, applied to every subject image named in `include_keys`
//! (labels too, bilinearly, as the owner). Each `(C, H, W, D)` image is rotated in its `(H, W)`
//! planes (TorchIO dims 1 and 2, no phase-encode axis) about the centre: `affine_grid` of the
//! rotation (`degrade::rotation_grid`) and `grid_sample` bilinear, zeros padding,
//! `align_corners=False` (`kernels::interp::grid_sample_2d`), then `torch.roll` by the shift, done
//! by sampling at the grid rolled with `kernels::math::pad::roll_maps` (each output point depends
//! only on its grid point, so the two orders give the same bytes). The images of one `(H, W)` are
//! sampled in one call as channels of one grid, so each point's taps are made once for all of
//! them (a channel's value depends on its own plane only); `D = 1` images need no permute. The
//! owner's class never takes an FFT (`rotate_kspace` is a helper nobody calls), so none is ported.
//!
//! Equivalence: float32 and complex64 at the grid's rounding (the owner's `bmm` against
//! `x c + y (-s)`, and libm `cos`/`sin` against torch's), bound and measured error in the parity
//! test; the roll bitwise. float64 and complex128 are computed in float32 and widened (the owner
//! computes them in float64). Integer and bool images raise the owner's `affine_grid` error;
//! float16 and bfloat16 are refused by name (the owner samples on a half-precision grid, which is
//! not reproduced). Draws: Philox streams keyed as the owner's `per_sample_generator`
//! `(run_seed, file_id, slice_index, seed)` (off the counter), equal in distribution only; the
//! owner's angle and `(dy, dx)` replay as `JointKSpaceImageRotation.angle` and `.shift`. The owner records no draw, and neither does the stage.
//! Peak memory: per image size, a float32 (complex64) copy of its images, their sampled planes
//! and the outputs beside the originals, and the grid `2 H W` float32.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::names::{List, Names};
use super::super::super::core::refusal::Refusal;
use super::super::super::degrade::rotation_grid;
use super::super::super::kernels::interp::grid_sample::{F32Parts, Padding, grid_sample_2d};
use super::super::super::kernels::math::pad::roll_maps;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::rng::Stream;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, StageSpec, put_computed};
use super::marker::maybe_int;
use num_complex::Complex;

pub const OP: &str = "joint_rotation";

/// The owner's draw: the angle (a float32 value as a Python float) and the `(dy, dx)` shift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Element {
    pub angle: f64,
    pub shift: (i64, i64),
}

pub struct JointRotation {
    /// `group == "SE2"` (else `SO2`, rotation only).
    pub se2: bool,
    pub max_shift_px: i64,
    pub seed: Option<i64>,
    pub run_seed: Option<i64>,
    pub include_keys: Vec<String>,
}

/// The replay key: the shell's class name (`OP` is the owner's stream salt).
const ROW: &str = "JointKSpaceImageRotation";

impl StageSpec for JointRotation {
    const SPEC: Spec = Spec {
        name: ROW,
        options: &[
            Opt::required("group", Ty::Text),
            Opt::required("angle_distribution", Ty::Text),
            Opt::required("max_shift_px", Ty::Int),
            Opt::required("seed", Ty::Maybe(&Ty::Int)),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
            Opt::required("include_keys", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let se2 = JointRotation::parse(a.text("group")?, a.text("angle_distribution")?)
            .map_err(Refusal::of_error)?;
        Ok(JointRotation {
            se2,
            max_shift_px: a.int("max_shift_px")?,
            seed: maybe_int(a, "seed")?,
            run_seed: maybe_int(a, "run_seed")?,
            include_keys: a
                .texts("include_keys")?
                .into_iter()
                .map(str::to_owned)
                .collect(),
        })
    }
}

impl JointRotation {
    /// The stage for the owner's options; an unknown distribution or group raises by name.
    pub fn parse(group: &str, angle_distribution: &str) -> Result<bool> {
        if angle_distribution != "uniform" {
            return Err(Error::Value(format!(
                "Unsupported angle_distribution '{angle_distribution}'. Only 'uniform' is \
                 implemented."
            )));
        }
        const GROUPS: Names<bool> = Names::pairs(
            &[("SO2", false), ("SE2", true)],
            "Unsupported group '{name}'. Expected one of {legal}.",
            List::Parens,
        );
        Ok(GROUPS.parse(group)?)
    }

    /// The sample's element: replayed, else drawn, after the owner's `file_id` and shift checks.
    /// A replayed angle alone keeps the shift at zero; a shift needs its angle.
    fn element(&self, s: &Subject<'_>, ctx: &mut StageCtx) -> Result<Element> {
        let salt = self.salt();
        let st = StageCtx::per_sample_stream(s, OP, self.run_seed, salt.as_deref())?;
        self.check_shift()?;
        let angle = ctx.replayed_as::<f64>(ROW, "angle", 0)?;
        match (angle, ctx.replayed_as::<(i64, i64)>(ROW, "shift", 0)?) {
            (Some(angle), shift) => {
                let shift = shift.unwrap_or((0, 0));
                return Ok(Element { angle, shift });
            }
            (None, Some(_)) => {
                return Err(Error::Value(
                    "JointKSpaceImageRotation parity injection needs the angle with the shift"
                        .into(),
                ));
            }
            (None, None) => {}
        }
        ctx.open(ROW)?;
        self.drawn(&st)
    }

    /// The owner's `random_` refusal of a negative SE2 shift bound.
    pub fn check_shift(&self) -> Result<()> {
        let m = self.max_shift_px;
        if self.se2 && m < 0 {
            return Err(Error::Runtime(format!(
                "random_ expects 'from' to be less than 'to', but got from={} >= to={}",
                -m,
                m + 1
            )));
        }
        Ok(())
    }

    /// The element drawn from the sample's stream `st`.
    pub fn drawn(&self, st: &Stream) -> Result<Element> {
        let m = self.max_shift_px;
        let mut u = [0f32; 1];
        st.fill_uniform_f32(0, &mut u)?;
        let angle = f64::from(u[0] * std::f64::consts::TAU as f32);
        let mut shift = (0, 0);
        if self.se2 {
            let mut k = [0u64; 2];
            st.fill_below((2 * m + 1) as u64, 1, &mut k)?;
            shift = (k[0] as i64 - m, k[1] as i64 - m);
        }
        Ok(Element { angle, shift })
    }

    /// The per-sample stream's salt: the fixed `seed`, as text.
    pub fn salt(&self) -> Option<String> {
        self.seed.map(|v| v.to_string())
    }
}

/// The rotation grid of `el` on `[H, W]` (`[H, W, 2]`), rolled by the shift: sampling at the
/// rolled grid is the roll of the sampled image, point for point.
fn grid(h: usize, w: usize, el: Element) -> Result<Vec<f32>> {
    let a = el.angle as f32;
    let g = rotation_grid(h, w, a.cos(), a.sin());
    if el.shift == (0, 0) {
        return Ok(g);
    }
    let m = roll_maps(&[h, w], &[el.shift.0, el.shift.1])?;
    let mut out = Vec::with_capacity(g.len());
    for &yy in &m[0] {
        for &xx in &m[1] {
            let q = 2 * (yy as usize * w + xx as usize);
            out.extend_from_slice(&g[q..q + 2]);
        }
    }
    Ok(out)
}

/// The included images of one `(H, W)` and one part type (float32, or complex64 sampled part by
/// part), sampled in one call so that each point's taps are made once for all of them.
struct Group<T> {
    hw: (usize, usize),
    items: Vec<(String, DType, [usize; 4], Vec<T>)>,
}

fn add<T>(gs: &mut Vec<Group<T>>, name: String, dt: DType, sh: [usize; 4], v: Vec<T>) {
    let hw = (sh[1], sh[2]);
    let item = (name, dt, sh, v);
    match gs.iter_mut().find(|g| g.hw == hw) {
        Some(g) => g.items.push(item),
        None => gs.push(Group {
            hw,
            items: vec![item],
        }),
    }
}

impl<T: F32Parts + Copy + Default + PlaneElem> Group<T> {
    /// Each image rotated by `el`, back in its own dtype through `widen` (float64 and complex128);
    /// `D = 1` images need no permute.
    fn rotated<W: PlaneElem>(
        self,
        el: Element,
        t: usize,
        widen: fn(T) -> W,
    ) -> Result<Vec<(String, Array<'static>)>> {
        let (h, w) = self.hw;
        let g = grid(h, w, el)?;
        let total: usize = self.items.iter().map(|x| x.3.len()).sum();
        let mut planes = Vec::with_capacity(total);
        for (_, _, [c, _, _, d], x) in &self.items {
            let at = planes.len();
            planes.extend_from_slice(x);
            if *d > 1 {
                permute_threads(x, &[*c, h, w, *d], &[0, 3, 1, 2], &mut planes[at..], t)?;
            }
        }
        let mut out = vec![T::default(); total];
        let dims = [1, total / (h * w), h, w];
        grid_sample_2d(
            &planes,
            dims,
            &g,
            [h, w],
            &mut out,
            Padding::Zeros,
            false,
            t,
        )?;
        let mut at = 0;
        let mut res = Vec::with_capacity(self.items.len());
        for (name, dt, sh, x) in self.items {
            let o = &out[at..at + x.len()];
            at += x.len();
            let mut v = o.to_vec();
            if sh[3] > 1 {
                permute_threads(o, &[sh[0], sh[3], h, w], &[0, 2, 3, 1], &mut v, t)?;
            }
            let a = match dt {
                DType::F64 | DType::C128 => Array::owned(&sh, v.into_iter().map(widen).collect()),
                _ => Array::owned(&sh, v),
            };
            res.push((name, a?));
        }
        Ok(res)
    }
}

/// The owner's refusal of an image dtype the rotation does not serve.
pub fn refused(dt: DType) -> Error {
    match dt {
        DType::F16 | DType::BF16 => Error::Type(format!(
            "JointKSpaceImageRotation on the plane rotates float32/64 and complex images, not \
             torch.{} (the owner samples on a half-precision grid)",
            dt.name()
        )),
        dt => Error::Value(format!(
            "Expected theta to have floating point type, but got torch.{}",
            dt.name()
        )),
    }
}

impl Stage for JointRotation {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let el = self.element(s, ctx)?;
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| self.include_keys.contains(n))
            .collect();
        let (mut real, mut cplx) = (Vec::new(), Vec::new());
        // Read in subject order, so the first refused image's error is the one raised.
        for name in names {
            let x = s.image(&name)?.data();
            if x.is_empty() {
                continue;
            }
            let dt = x.dtype();
            let sh = [x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]];
            match dt {
                DType::F32 => add(&mut real, name, dt, sh, x.view::<f32>()?.to_vec()),
                DType::F64 => {
                    let v = x.view::<f64>()?.iter().map(|&v| v as f32).collect();
                    add(&mut real, name, dt, sh, v);
                }
                DType::C64 => add(&mut cplx, name, dt, sh, x.view::<Complex<f32>>()?.to_vec()),
                DType::C128 => {
                    let v = (x.view::<Complex<f64>>()?.iter())
                        .map(|z| Complex::new(z.re as f32, z.im as f32))
                        .collect();
                    add(&mut cplx, name, dt, sh, v);
                }
                dt => return Err(refused(dt)),
            }
        }
        let t = ctx.threads;
        let mut outs = Vec::new();
        for g in real {
            outs.extend(g.rotated(el, t, f64::from)?);
        }
        let wide = |z: Complex<f32>| Complex::new(f64::from(z.re), f64::from(z.im));
        for g in cplx {
            outs.extend(g.rotated(el, t, wide)?);
        }
        for (name, out) in outs {
            put_computed(s, &name, out)?;
        }
        Ok(())
    }
}
