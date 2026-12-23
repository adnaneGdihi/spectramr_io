//! The Toeplitz normal operator `A^H W A` (`kernels::nufft::toeplitz`) on torch's device and
//! stream. The kernel is the device adjoint NUFFT of the weights on a `2 N` image (`ops`, its own
//! `2 N` plan), laid out circularly, one forward cuFFT and the `1 / (4 N0 N1)` scale; applying it
//! is pad, forward cuFFT, multiply, inverse cuFFT, crop. Every buffer is the caller's; the kernel
//! build waits once, for the plan's out-of-range check, and the apply only enqueues.
//!
//! Equivalence against the host: allclose at float32 rounding. The kernel's adjoint is the device
//! adjoint the NUFFT tests hold to the host's, and the inverse DFT here is cuFFT's where the host
//! conjugates around its forward one. Repeated calls are bitwise equal (the sorted scatter).

use crate::backend::cuda::nufft::{self, Arg, Launch, fft, ops};
use crate::backend::cuda::runtime::common::{BLOCK, aligned, grid_checked, u};
use crate::backend::cuda::runtime::rt::Module;
use crate::core::error::{Error, Result};
use crate::kernels::nufft::plan::Geometry;

pub(crate) static MODULE: Module = Module {
    name: "nufft_toeplitz.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("toeplitz.cu")
    ),
    kernels: &[
        "toep_ones",
        "toep_roll",
        "toep_scale",
        "toep_pad",
        "toep_mul",
        "toep_crop",
    ],
};

/// The Toeplitz kernels on `ordinal`, launched on torch's `stream`.
pub fn launch(ordinal: i32, stream: u64) -> Result<Launch> {
    Launch::new(&MODULE, ordinal, stream)
}

/// One thread per element over `n` elements.
fn run(l: &Launch, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
    l.run(name, grid_checked(n)?, BLOCK, args)
}

/// The `2 N` geometry the kernel's adjoint runs on (`Toeplitz::new`'s).
fn kernel_geometry(geo: &Geometry) -> Result<Geometry> {
    let twice = |v: usize| {
        v.checked_mul(2)
            .ok_or_else(|| Error::Value(format!("Toeplitz size {v} overflows")))
    };
    Geometry::new(
        (twice(geo.image.0)?, twice(geo.image.1)?),
        (twice(geo.grid.0)?, twice(geo.grid.1)?),
        geo.window,
    )
}

/// Offsets of the kernel build's scratch: the `2 N` plan at 0, the unit samples, the `4 N` grid.
pub struct Scratch {
    pub ones: usize,
    pub grid: usize,
    pub bytes: usize,
}

impl Scratch {
    pub fn new(geo: &Geometry, m: usize) -> Result<Self> {
        let big = kernel_geometry(geo)?;
        let lay = ops::Layout::new(&big, m)?;
        let ones = aligned(lay.bytes);
        let grid = ones + aligned(8 * m);
        Ok(Scratch {
            ones,
            grid,
            bytes: grid + 8 * big.grid_len(),
        })
    }
}

/// cuFFT work bytes of the kernel build: the `4 N` grid's inverse and the `2 N` grid's forward.
pub fn kernel_work_bytes(l: &Launch, ordinal: i32, geo: &Geometry) -> Result<usize> {
    let big = kernel_geometry(geo)?;
    let a = fft::work_bytes(l, ordinal, big.grid, 1)?;
    let b = fft::work_bytes(l, ordinal, big.image, 1)?;
    Ok(a.max(b))
}

/// The pointers of one kernel build, every one a device address on the call's device.
pub struct KernelJob {
    /// `(2, m)` float32 trajectory, radians per voxel.
    pub traj: u64,
    pub m: usize,
    /// `(m,)` complex64 factors of the weights, or 0 for 1.
    pub samples: u64,
    /// `(m,)` float32, or 0 for unit weights.
    pub weights: u64,
    /// [`Scratch::bytes`] bytes.
    pub scratch: u64,
    /// At least [`kernel_work_bytes`].
    pub work: (u64, usize),
    /// `(2 N0, 2 N1)` complex64 output.
    pub khat: u64,
}

/// The kernel DFT of `job.traj` for `geo`'s image into `job.khat`, as `Toeplitz::new` builds it.
/// Refuses a sample outside `[-pi, pi]` or non-finite, as the host plan does.
pub fn build_kernel(device: i32, stream: u64, geo: &Geometry, job: &KernelJob) -> Result<()> {
    plan_kernel(device, stream, geo, job)?;
    kernel_from_plan(device, stream, geo, job)
}

/// The plan of `job.traj` into `job.scratch`, for every [`kernel_from_plan`] of that trajectory; it
/// waits once, for the range check.
pub fn plan_kernel(device: i32, stream: u64, geo: &Geometry, job: &KernelJob) -> Result<()> {
    let nl = nufft::launch(device, stream)?;
    let big = kernel_geometry(geo)?;
    ops::build_checked_plan(&nl, &big, job.traj, job.m, job.scratch).map(|_| ())
}

/// The kernel of the plan [`plan_kernel`] left in `job.scratch`.
pub fn kernel_from_plan(device: i32, stream: u64, geo: &Geometry, job: &KernelJob) -> Result<()> {
    let big = kernel_geometry(geo)?;
    let sc = Scratch::new(geo, job.m)?;
    let at = |o: usize| job.scratch + o as u64;
    let nl = nufft::launch(device, stream)?;
    let lay = ops::Layout::new(&big, job.m)?;
    let tl = launch(device, stream)?;
    let m = job.m;
    let mut samples = job.samples;
    if samples == 0 {
        samples = at(sc.ones);
        let mut a = [Arg::P(samples), Arg::L(m as u64)];
        run(&tl, "toep_ones", m, &mut a)?;
    }
    let p = ops::Planned {
        geo: &big,
        m,
        plan: job.scratch,
        lay,
    };
    // The adjoint of the 2 N plan, its crop landing in `khat` before the circulant layout.
    p.spread(&nl, samples, job.weights, at(sc.grid), 1, true)?;
    fft::fft_grids(&nl, device, at(sc.grid), big.grid, 1, job.work, true)?;
    p.crop(&nl, at(sc.grid), job.khat, 1)?;
    let (n0, n1) = geo.image;
    let cells = big.image_len();
    let mut a = [
        Arg::P(job.khat),
        Arg::P(at(sc.grid)),
        u(n0),
        u(n1),
        Arg::L(cells as u64),
    ];
    run(&tl, "toep_roll", cells, &mut a)?;
    fft::fft_grids(&tl, device, at(sc.grid), big.image, 1, job.work, false)?;
    let scale = (1.0 / (big.image.0 as f64 * big.image.1 as f64)) as f32;
    let mut a = [
        Arg::P(at(sc.grid)),
        Arg::P(job.khat),
        Arg::F(scale),
        Arg::L(cells as u64),
    ];
    run(&tl, "toep_scale", cells, &mut a)
}

/// Bytes of the `items` complex64 `(2h, 2w)` grids [`convolve_grids`] works in.
pub fn grid_bytes((h, w): (usize, usize), items: usize) -> usize {
    32 * items * h * w
}

/// cuFFT work bytes of [`apply`] on `items` `(h, w)` images.
pub fn apply_work_bytes(
    l: &Launch,
    ordinal: i32,
    (h, w): (usize, usize),
    items: usize,
) -> Result<usize> {
    fft::work_bytes(l, ordinal, (2 * h, 2 * w), items)
}

/// Images `z` `(items, h, w)` on the zero grids `g` `(items, 2h, 2w)`, through the forward DFT,
/// times `khat`, and back through the inverse DFT, in place in `g`.
#[allow(clippy::too_many_arguments)]
pub fn convolve_grids(
    l: &Launch,
    ordinal: i32,
    (h, w): (usize, usize),
    items: usize,
    z: u64,
    g: u64,
    khat: u64,
    work: (u64, usize),
) -> Result<()> {
    let cells = 4 * h * w;
    let n = items * cells;
    let mut a = [Arg::P(z), Arg::P(g), u(h), u(w), Arg::L(n as u64)];
    run(l, "toep_pad", n, &mut a)?;
    fft::fft_grids(l, ordinal, g, (2 * h, 2 * w), items, work, false)?;
    let mut a = [
        Arg::P(g),
        Arg::P(khat),
        Arg::L(cells as u64),
        Arg::L(n as u64),
    ];
    run(l, "toep_mul", n, &mut a)?;
    fft::fft_grids(l, ordinal, g, (2 * h, 2 * w), items, work, true)
}

/// `A^H W A x` of `items` images `x` `(items, h, w)` into `out` with the kernel DFT `khat`
/// `(2h, 2w)`; `grid` holds `items` `(2h, 2w)` complex64 grids, `work` [`apply_work_bytes`].
/// `items` must be at least 1; `toeplitz_entries.apply_cuda` returns early on an empty batch.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    l: &Launch,
    ordinal: i32,
    image: (usize, usize),
    items: usize,
    (x, out): (u64, u64),
    grid: u64,
    khat: u64,
    work: (u64, usize),
) -> Result<()> {
    convolve_grids(l, ordinal, image, items, x, grid, khat, work)?;
    let n = items * image.0 * image.1;
    let mut a = [
        Arg::P(grid),
        Arg::P(out),
        u(image.0),
        u(image.1),
        Arg::L(n as u64),
    ];
    run(l, "toep_crop", n, &mut a)
}
