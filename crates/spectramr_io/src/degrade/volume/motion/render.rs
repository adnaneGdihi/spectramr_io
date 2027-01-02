//! How a pose is rendered: torch's 3-D `grid_sample` of the image at one grid point per voxel.
//! [`Render`] holds what the grid is built from, one table of per-axis values and a few numbers
//! per pose or sample, and [`Form`] the float32 expression; the host evaluates it in
//! [`Render::grid`] and the device in `volume_motion.cu`, operation for operation.

use super::super::super::super::core::error::Result;
use super::super::super::super::core::scoped_par::try_for_each_run;
use super::super::super::super::kernels::interp::grid_sample::Padding;
use super::super::super::super::kernels::math::axis::linspace_f32;
use super::super::Vol;

/// The expression of a grid point `(x, y, z)` from the axis values `a_z[k], a_y[j], a_x[i]` and
/// the numbers `q`. All but the first two displace the voxel by `d` voxels: `linspace(-1, 1) + 2 d
/// / max(n - 1, 1)`, and 0 on an axis of one voxel (`warp_volume`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// The axis values are the grid.
    Axes = 0,
    /// The 3 x 3 rows `q` on the `affine_grid` base.
    Affine = 1,
    /// In-plane rotation `q = (cos, sin)` about the stack's centre on positions in mm, plus `q[2]`
    /// slices; `q[3..]` the in-plane voxel size.
    InPlane = 2,
    /// The radial pulse of amplitude `q[0]`, peak `q[1]` mm and voxel size `q[2..]`, on the
    /// normalised positions.
    Pulse = 3,
    /// The regional bump on the axis terms, peak `q[0]` mm along `q[1..4]`, voxel size `q[4..]`.
    Region = 4,
}

impl Form {
    /// The `(padding, align_corners)` of the sampling.
    pub(crate) fn rule(self) -> (Padding, bool) {
        match self {
            Form::Axes | Form::InPlane => (Padding::Zeros, true),
            Form::Affine => (Padding::Zeros, false),
            Form::Pulse | Form::Region => (Padding::Border, true),
        }
    }

    /// How many numbers `q` holds.
    pub(crate) fn numbers(self) -> usize {
        match self {
            Form::Axes => 0,
            Form::Affine => 9,
            Form::InPlane | Form::Pulse => 5,
            Form::Region => 7,
        }
    }
}

/// Where the entry of pose `p`, sample `s` is: `p * pose + s * sample`.
#[derive(Clone, Copy, Default)]
pub(crate) struct Step {
    pub pose: usize,
    pub sample: usize,
}

impl Step {
    fn at(self, (p, s): (usize, usize)) -> usize {
        p * self.pose + s * self.sample
    }
}

pub(crate) struct Render {
    pub form: Form,
    /// Entries of `D + H + W` axis values.
    pub axes: Vec<f32>,
    pub axes_step: Step,
    /// Entries of [`Form::numbers`] values.
    pub q: Vec<f32>,
    pub q_step: Step,
    /// The poses that are the image itself, not resampled.
    pub image: Vec<bool>,
}

/// `exp(-r² / 0.5)` is over this at its peak slope, `0.5 e^-0.5`.
pub(crate) fn pulse_norm() -> f32 {
    (0.5 * (-0.5f64).exp()) as f32
}

/// The grid of an axis of `n` voxels at the displacement `d`.
fn moved(lin: f32, d: f32, n: usize) -> f32 {
    let steps = n.saturating_sub(1).max(1) as f32;
    lin + 2.0 * d / steps * if n > 1 { 1.0 } else { 0.0 }
}

/// The grid values of one axis of `n` voxels displaced by `d(i)`.
pub(super) fn displaced(n: usize, d: impl Fn(usize) -> f32) -> Vec<f32> {
    let lin = linspace_f32(-1.0, 1.0, n);
    (0..n).map(|i| moved(lin[i], d(i), n)).collect()
}

impl Render {
    /// Whether two samples of a pose have different grids.
    pub(crate) fn per_sample(&self) -> bool {
        self.axes_step.sample + self.q_step.sample > 0
    }

    /// The offsets into `axes` and `q` of pose `p`, sample `s`.
    pub(crate) fn entry(&self, at: (usize, usize), [d, h, w]: [usize; 3]) -> (usize, usize) {
        (
            self.axes_step.at(at) * (d + h + w),
            self.q_step.at(at) * self.form.numbers(),
        )
    }

    /// The grid of pose `p`, sample `s` on `slices`, `[slices, H, W, 3]` of `(x, y, z)`.
    pub(super) fn grid(
        &self,
        v: &Vol,
        at: (usize, usize),
        slices: &[usize],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let [_, _, d, h, w] = v.shape;
        let (a, q) = self.entry(at, [d, h, w]);
        let (az, a) = self.axes[a..a + d + h + w].split_at(d);
        let (ay, ax) = a.split_at(h);
        let q = &self.q[q..q + self.form.numbers()];
        let lin = [d, h, w].map(|n| linspace_f32(-1.0, 1.0, n));
        let point = Point {
            form: self.form,
            q,
            size: [d, h, w],
            norm: pulse_norm(),
        };
        out.resize(slices.len() * h * w * 3, 0.0);
        try_for_each_run(out, 3 * w, v.threads, |first, run| -> Result<()> {
            for (row, g) in (first..).zip(run.chunks_exact_mut(3 * w)) {
                let (k, j) = (slices[row / h], row % h);
                let near = [lin[0][k], lin[1][j]];
                for (i, g) in g.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let p = point.at([az[k], ay[j], ax[i]], [near[0], near[1], lin[2][i]]);
                    g.copy_from_slice(&p);
                }
            }
            Ok(())
        })
    }
}

struct Point<'a> {
    form: Form,
    q: &'a [f32],
    size: [usize; 3],
    norm: f32,
}

impl Point<'_> {
    /// The grid point `(x, y, z)` at the axis values `[z, y, x]` and the `linspace` values `lin`.
    #[inline(always)]
    fn at(&self, [z, y, x]: [f32; 3], lin: [f32; 3]) -> [f32; 3] {
        let q = self.q;
        let [dz, dy, dx] = match self.form {
            Form::Axes => return [x, y, z],
            Form::Affine => {
                let row = |r: usize| (x * q[r] + y * q[r + 1]) + z * q[r + 2];
                return [row(0), row(3), row(6)];
            }
            Form::InPlane => {
                let (c, s) = (q[0], q[1]);
                let dy = ((s * x + c * y) - y) / q[3];
                [q[2], dy, ((c * x - s * y) - x) / q[4]]
            }
            Form::Pulse => {
                let r2 = (z * z + y * y) + x * x;
                let env = q[1] * ((-r2 / 0.5).exp() / self.norm);
                let of = |p: f32, vox: f32| q[0] * (env * p / vox);
                [of(z, q[2]), of(y, q[3]), of(x, q[4])]
            }
            Form::Region => {
                let inside = 1.0 - ((z + y) + x);
                let bump = if inside < 0.0 { 0.0 } else { inside };
                let m = q[0] * (bump * bump);
                [m * q[1] / q[4], m * q[2] / q[5], m * q[3] / q[6]]
            }
        };
        let [d, h, w] = self.size;
        [
            moved(lin[2], dx, w),
            moved(lin[1], dy, h),
            moved(lin[0], dz, d),
        ]
    }
}
