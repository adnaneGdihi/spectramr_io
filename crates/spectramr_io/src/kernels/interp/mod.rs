//! Resampling a 3-D volume onto another grid, SimpleITK's `ResampleImageFilter` semantics.
//!
//! Owners (`data/volumes/`): `Resample`/`Resize`/`RandomAnisotropy` (`resample.py`, grid to
//! grid, identity transform), `PointMap`/`RandomAffine` (`affine.py`, an affine chain about the
//! image centre, [`grid::affine_py_inverse`]) and `ElasticDeformation`/`RandomElasticDeformation`
//! (`elastic.py`, a cubic B-spline transform, [`bspline_field`]). SimpleITK is their default
//! path, so its sample positions are reproduced: ITK index `(i, j, k)` is array element
//! `[i][j][k]` of a C-contiguous `(X, Y, Z)` channel; a voxel whose continuous input index lies
//! outside `[-0.5, n - 0.5)` on any axis takes the default value; float32 output is clamped to
//! `[-FLT_MAX, FLT_MAX]` as `CastComponentWithBoundsChecking` does (float64 is not clamped).
//!
//! Interpolators ([`interp_of`]): production configs reach `nearest`, `linear` and `bspline`
//! (`config/schemas/data/geometry.py` `Interpolation`, and the defaults linear/nearest of every
//! owner); `cubic` is SimpleITK's same order-3 B-spline. `gaussian`, `label_gaussian`, `hamming`,
//! `cosine`, `welch`, `lanczos` and `blackman` raise `Unsupported` by name. Labels use nearest:
//! bitwise. Integer images take every interpolator, cast back as ITK does (clamp, truncate).
//!
//! Equivalence (measured in `native/README.md`): grid-to-grid nearest and linear are bitwise,
//! oblique grids included (the scanline rule, ITK's SSE2 floor/round and its vnl SVD inverse,
//! `svd.rs`, are reproduced); B-spline and the elastic field follow ITK's operation order, so they
//! differ only where an `exp`/`ln`/`pow` differs. PointMap transforms are composed in float64 here
//! while ITK chains vnl-inverted sub-transforms: allclose. `Resample(antialias=True)`'s smoothing
//! is `kernels::conv::recursive`.
//!
//! Parallel over output planes on scoped threads; bitwise independent of the thread count.
//! Peak memory: `dst + 48 * Y_out * Z_out` bytes (scanline table, linear maps) `+ 8 * voxels_in`
//! (B-spline coefficients, one channel at a time) `+ threads * 16 * n * 8` (prefilter tiles).
//!
//! [`grid_sample`] is a sibling with torch's `grid_sample` rule (2-D bilinear), not ITK's.

use super::super::core::error::{Error, Result};
pub mod area;
pub mod bicubic;
pub mod bilinear;
pub mod bspline_field;
pub mod grid;
pub mod grid_sample;
pub mod prefilter;
pub mod run;
pub mod sample;
pub use super::super::kernels::svd;
#[cfg(test)]
mod tests;

use super::super::core::scoped_par;
pub use grid::{Grid, PointMap};

/// The interpolators this kernel provides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Nearest,
    Linear,
    BSpline,
}

/// An owner's interpolation name (`sitk_bridge.Interpolation`, lower case).
pub fn interp_of(name: &str) -> Result<Interp> {
    match name {
        "nearest" => Ok(Interp::Nearest),
        "linear" => Ok(Interp::Linear),
        "bspline" | "cubic" => Ok(Interp::BSpline),
        "gaussian" | "label_gaussian" | "hamming" | "cosine" | "welch" | "lanczos" | "blackman" => {
            Err(Error::Unsupported(format!(
                "interpolation {name:?} is not implemented by the native resampler \
                 (implemented: nearest, linear, bspline, cubic)"
            )))
        }
        _ => Err(Error::Value(format!(
            "interpolation {name:?} is not one of nearest, linear, bspline, cubic, gaussian, \
             label_gaussian, hamming, cosine, welch, lanczos, blackman"
        ))),
    }
}

/// A pixel type: how ITK casts the interpolated float64 into it.
pub trait Pixel: Copy + Send + Sync + 'static {
    const FLOAT: bool;
    fn to_f64(self) -> f64;
    /// The interpolator's float64 result, cast with `CastComponentWithBoundsChecking`.
    fn from_interp(v: f64) -> Self;
    /// A nearest-neighbour value after ITK's round trip through float64.
    fn nearest_out(self) -> Self;
    /// `SetDefaultPixelValue(v)` as this type.
    fn from_default(v: f64) -> Self;
}

impl Pixel for f32 {
    const FLOAT: bool = true;
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_interp(v: f64) -> Self {
        if v <= f32::MIN as f64 {
            f32::MIN
        } else if v >= f32::MAX as f64 {
            f32::MAX
        } else {
            super::math::canon::canon(v as f32)
        }
    }
    /// The float64 round trip clamps the infinities; a NaN is moved with its bytes.
    #[inline]
    fn nearest_out(self) -> Self {
        if self.is_nan() {
            self
        } else {
            Self::from_interp(self as f64)
        }
    }
    fn from_default(v: f64) -> Self {
        super::math::canon::canon(v as f32)
    }
}

impl Pixel for f64 {
    const FLOAT: bool = true;
    fn to_f64(self) -> f64 {
        self
    }
    fn from_interp(v: f64) -> Self {
        super::math::canon::canon(v)
    }
    fn nearest_out(self) -> Self {
        self
    }
    fn from_default(v: f64) -> Self {
        super::math::canon::canon(v)
    }
}

macro_rules! int_pixel {
    ($($t:ty),*) => {$(
        impl Pixel for $t {
            const FLOAT: bool = false;
            fn to_f64(self) -> f64 { self as f64 }
            fn from_interp(v: f64) -> Self { v as $t }
            fn nearest_out(self) -> Self { self }
            fn from_default(v: f64) -> Self { v as $t }
        }
    )*};
}
int_pixel!(u8, i8, u16, i16, u32, i32, u64, i64);

fn sizes(src: &Grid, dst: &Grid) -> Result<()> {
    for g in [src, dst] {
        g.len()
            .ok_or_else(|| Error::Value(format!("grid {:?} overflows", g.size)))?;
    }
    Ok(())
}

/// Resample `channels` channels of `src` (on `src_grid`) onto `dst_grid` through an affine chain
/// mapping output points to input points (empty: identity, i.e. `Resample`), on `threads`.
#[allow(clippy::too_many_arguments)]
pub fn resample_threads<T: Pixel>(
    src: &[T],
    src_grid: &Grid,
    dst: &mut [T],
    dst_grid: &Grid,
    channels: usize,
    chain: &[PointMap],
    interp: Interp,
    default: f64,
    threads: usize,
) -> Result<()> {
    sizes(src_grid, dst_grid)?;
    let (i, o) = (src_grid.maps()?, dst_grid.maps()?);
    run::run(
        src,
        &i,
        dst,
        &o,
        channels,
        run::Map::Chain(chain),
        interp,
        default,
        threads,
    )
}

/// [`resample_threads`] on the library's thread count.
#[allow(clippy::too_many_arguments)]
pub fn resample_into<T: Pixel>(
    src: &[T],
    src_grid: &Grid,
    dst: &mut [T],
    dst_grid: &Grid,
    channels: usize,
    chain: &[PointMap],
    interp: Interp,
    default: f64,
) -> Result<()> {
    let t = scoped_par::threads()?;
    resample_threads(
        src, src_grid, dst, dst_grid, channels, chain, interp, default, t,
    )
}

/// Warp `channels` channels of `src` (on `grid`, output on the same grid, as `elastic.py`) through
/// the B-spline transform with control grid `control` and coefficients `coef` `(nx, ny, nz, 3)`.
#[allow(clippy::too_many_arguments)]
pub fn warp_bspline_threads<T: Pixel>(
    src: &[T],
    grid: &Grid,
    dst: &mut [T],
    channels: usize,
    control: &Grid,
    coef: &[f64],
    interp: Interp,
    default: f64,
    threads: usize,
) -> Result<()> {
    sizes(grid, control)?;
    let field = bspline_field::Field::new(control, coef)?;
    let m = grid.maps()?;
    run::run(
        src,
        &m,
        dst,
        &m,
        channels,
        run::Map::BSpline(&field),
        interp,
        default,
        threads,
    )
}
