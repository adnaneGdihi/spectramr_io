//! `RandomMotionBlur` on the device: each item's kernel is the host's (`motion_blur::kernel` on
//! the direction its instance stream draws), and the correlation sums the taps in the host's
//! order in float64, so the result is bitwise the host stage's.

use crate::backend::cuda::runtime::rt::Arg;
use crate::backend::cuda::transforms::common::{aligned, built, same, u};
use crate::backend::cuda::transforms::{Call, Dev};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::transforms::project::motion_blur::{self, MotionBlur};

/// Outputs per thread along the last axis (`ZR` of `stage.cu`).
const ZR: usize = 8;

/// Table bytes of a blur call.
pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let (tab, skip, _) = blur_plan(call)?;
    Ok(aligned(8 * tab.len()) + 4 * skip.len())
}
/// Each item's motion-blur kernel (the host's `kernel` on its direction, drawn from the item's
/// instance stream as the host draws it), or `None` for an item the host leaves untouched.
fn blur_plan(call: &Call) -> Result<(Vec<f64>, Vec<f32>, usize)> {
    let b = call.shape[0];
    let seeds = call.seeds.ok_or_else(|| {
        Error::Value("RandomMotionBlur on the device needs each item's instance stream key".into())
    })?;
    if seeds.len() != b {
        return Err(Error::Value(format!(
            "{} stream keys for {b} items",
            seeds.len()
        )));
    }
    let sh = [call.shape[1], call.shape[2], call.shape[3], call.shape[4]];
    let (mut w, mut skip, mut ks) = (Vec::new(), Vec::with_capacity(b), Vec::with_capacity(b));
    for (k, &seed) in seeds.iter().enumerate() {
        let o = built::<MotionBlur>(call, k)?;
        motion_blur::checks(DType::F32, o.kernel_size, &sh, o.intensity)?;
        ks.push(o.kernel_size as usize);
        if o.intensity == 0.0 {
            skip.push(1.0);
            continue;
        }
        let mut v = [0f64; 3];
        Stream::from_owner_seed(seed).fill_normal_f64(0, &mut v)?;
        let kk = o.kernel_size as usize;
        w.push((
            k,
            motion_blur::kernel(kk, o.intensity, motion_blur::unit(v)),
        ));
        skip.push(0.0);
    }
    let k = same(&ks, "RandomMotionBlur's blur_kernel_size")?;
    let mut tab = vec![0f64; b * k * k * k];
    for (i, wi) in w {
        tab[i * k * k * k..(i + 1) * k * k * k].copy_from_slice(&wi);
    }
    Ok((tab, skip, k))
}

/// `RandomMotionBlur`: the dense float64 correlation in the host's tap order (bitwise).
pub(super) fn blur(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let (tab, skip, k) = blur_plan(call)?;
    let tw = dev.table(0, &tab)?;
    let ts = dev.table(aligned(8 * tab.len()), &skip)?;
    let [b, c, nx, ny, nz] = call.shape;
    let per = c * nx * ny * nz.div_ceil(ZR);
    let blocks = u32::try_from(per.div_ceil(256))
        .map_err(|_| Error::Unsupported(format!("{per} threads exceed one launch")))?;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(tw),
        Arg::P(ts),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        u(k),
    ];
    dev.l.run("tf_blur", (blocks, b as u32), 256, &mut a)
}
