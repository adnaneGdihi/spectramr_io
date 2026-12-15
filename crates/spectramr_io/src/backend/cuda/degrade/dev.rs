//! One call's launch context ([`Dev`]) and the domain kernels around an op (lift, `|y|`).

use crate::backend::cuda::degrade::{BLOCK, Layout};
use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};

/// The launch context of one call: the device, its stream, the shape and the workspace.
pub(crate) struct Dev {
    pub l: Launch,
    pub ordinal: i32,
    pub shape: [usize; 4],
    pub ws: u64,
    pub lay: Layout,
    /// `int32 (B,)` per-item status codes (0: the host passes), or 0 when the op reports none.
    pub status: u64,
}

impl Dev {
    pub fn at(&self, offset: usize) -> u64 {
        self.ws + offset as u64
    }

    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }

    /// `n` threads in blocks of [`BLOCK`].
    pub fn grid(n: usize) -> Result<(u32, u32)> {
        u32::try_from(n.div_ceil(BLOCK as usize))
            .map(|b| (b, 1))
            .map_err(|_| Error::Unsupported(format!("{n} elements exceed one launch")))
    }

    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        self.l.run(name, Self::grid(n)?, BLOCK, args)
    }

    /// The unnormalised 2-D DFT of every `(sample, coil)` plane from `src` into `dst`.
    pub fn fft(&self, src: u64, dst: u64, inverse: bool) -> Result<()> {
        let [b, c, h, w] = self.shape;
        let work = (self.at(self.lay.fft), self.lay.fft_bytes);
        plan::fft2(
            &self.l,
            self.ordinal,
            (h, w),
            b * c,
            src,
            dst,
            work,
            inverse,
        )
    }

    /// Upload a host table into the workspace's table region.
    pub fn table(&self, t: &[f32]) -> Result<u64> {
        if 4 * t.len() > self.lay.tab_bytes {
            return Err(Error::Value(format!(
                "a host table of {} floats exceeds the {}-byte table region",
                t.len(),
                self.lay.tab_bytes
            )));
        }
        let at = self.at(self.lay.tab);
        self.l.upload(at, t)?;
        Ok(at)
    }

    /// `1 / sqrt(H W)` in float32: the centred FFT's orthonormal scale.
    pub fn ortho(&self) -> f32 {
        (1.0 / ((self.shape[2] * self.shape[3]) as f64).sqrt()) as f32
    }
}

/// Complex `(v, 0)` of the float32 `x` into `z`.
pub(super) fn lift(dev: &Dev, x: u64, z: u64) -> Result<()> {
    lift_n(&dev.l, dev.elems(), x, z)
}

pub(super) fn abs(dev: &Dev, z: u64, out: u64) -> Result<()> {
    abs_n(&dev.l, dev.elems(), z, out)
}

/// [`lift`] of `n` values on `l`'s stream.
pub(super) fn lift_n(l: &Launch, n: usize, x: u64, z: u64) -> Result<()> {
    l.run(
        "st_lift",
        Dev::grid(n)?,
        BLOCK,
        &mut [Arg::P(x), Arg::P(z), Arg::L(n as u64)],
    )
}

/// [`abs`] of `n` values on `l`'s stream.
pub(super) fn abs_n(l: &Launch, n: usize, z: u64, out: u64) -> Result<()> {
    l.run(
        "st_abs",
        Dev::grid(n)?,
        BLOCK,
        &mut [Arg::P(z), Arg::P(out), Arg::L(n as u64)],
    )
}

/// `MemoryError` when `bytes` of workspace, which `op`'s `option` sized, exceed device
/// `ordinal`'s memory: raised before the caller allocates it.
pub(crate) fn fits(ordinal: i32, bytes: usize, op: &str, option: &str) -> Result<()> {
    use cudarc::driver::result as drv;
    let rt = crate::backend::cuda::runtime::rt::rt;
    drv::init().map_err(|e| rt("cuInit", e))?;
    let dev = drv::device::get(ordinal).map_err(|e| rt("cuDeviceGet", e))?;
    // SAFETY: `dev` came from `device::get` after `cuInit`.
    let total = unsafe { drv::device::total_mem(dev) }.map_err(|e| rt("cuDeviceTotalMem", e))?;
    if bytes > total {
        return Err(Error::Memory(format!(
            "{op}: {option} asks for {bytes} bytes of device workspace, more than device \
             {ordinal}'s {total}"
        )));
    }
    Ok(())
}

/// The canonical NaN over the complex `out` (`Outcome::Computed`).
pub(super) fn canon(dev: &Dev, out: u64) -> Result<()> {
    let n = 2 * dev.elems();
    dev.run("st_canon", n, &mut [Arg::P(out), Arg::L(n as u64)])
}
