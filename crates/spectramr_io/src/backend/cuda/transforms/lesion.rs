//! `SyntheticLesionTransform` on the device, one channel per item, the subject having no
//! `brain_mask` and no `acquisition_params` (the transform's default spin-echo metadata). Each
//! item's lesions are drawn on the host from its `seed` or its sample's stream key
//! (`SyntheticLesion::draw_lesions`, the host stage's own draw) and uploaded as blob terms (`blob_terms`). On the device: the volume
//! mean in float64 (fixed-order partials), the crude tissue's two tertiles over the voxels above
//! it by radix selection (torch's quantile rule, the order statistics exact), then one pass for
//! tissue, blobs and the Bloch signal with the item's min/max, and one for the normalisation.
//! Values match the host to libm against CUDA's `exp`/`expf`; the mean's summation order differs
//! from the host's sequential sum, which can only move a voxel equal to the mean to the last bit.

use crate::backend::cuda::runtime::rt::Arg;
use crate::backend::cuda::transforms::common::{aligned, built, same, u};
use crate::backend::cuda::transforms::{BLOCK, Call, Dev};
use crate::core::error::{Error, Result};
use crate::kernels::bloch::Contrast;
use crate::kernels::select::quantile::ranks_in_f64;
use crate::rng::Stream;
use crate::transforms::project::lesion::SyntheticLesion;
use crate::transforms::project::lesion_tissue::sequence;

/// Partial-sum blocks per item (`LS_BLK` of `lesion.cu`).
const BLK: usize = 256;

/// Byte offsets of the op's buffers in the table region.
struct Lay {
    keys: usize,
    part: usize,
    mean: usize,
    count: usize,
    lohi: usize,
    state: usize,
    hist: usize,
    weight: usize,
    q: [usize; 2],
    blobs: usize,
    shifts: usize,
    seq: usize,
    bytes: usize,
}

fn lay(call: &Call, nl: usize) -> Lay {
    let b = call.shape[0];
    let n: usize = call.shape[2..].iter().product();
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += aligned(bytes);
        o
    };
    Lay {
        keys: take(4 * b * n),
        part: take(8 * BLK * b),
        mean: take(8 * b),
        count: take(4 * b),
        lohi: take(8 * b),
        state: take(20 * b),
        hist: take(2048 * b),
        weight: take(4 * b),
        q: [take(4 * b), take(4 * b)],
        blobs: take(40 * nl * b),
        shifts: take(12),
        seq: take(32),
        bytes: at,
    }
}

/// Every item's stage, built through its `Spec`.
fn stages(call: &Call) -> Result<Vec<SyntheticLesion>> {
    (0..call.shape[0])
        .map(|k| built::<SyntheticLesion>(call, k))
        .collect()
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    let st = stages(call)?;
    let nl = same(
        &st.iter().map(|s| s.n_lesions).collect::<Vec<_>>(),
        "n_lesions",
    )?;
    Ok(lay(call, nl).bytes)
}

pub(super) fn lesion(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, nx, ny, nz] = call.shape;
    if c != 1 {
        return Err(Error::Value(format!(
            "SyntheticLesionTransform on the device takes one channel per item, got {c}"
        )));
    }
    let st = stages(call)?;
    let nl = same(
        &st.iter().map(|s| s.n_lesions).collect::<Vec<_>>(),
        "n_lesions",
    )?;
    let shifts = same(
        &st.iter().map(|s| s.shifts).collect::<Vec<_>>(),
        "the lesion type",
    )?;
    let spatial = [nx, ny, nz];
    let mut blobs = Vec::with_capacity(5 * nl * b);
    for (k, s) in st.iter().enumerate() {
        let stream = match (s.seed, call.seeds) {
            (Some(_), _) => s.item_stream((None, None))?,
            (None, Some(keys)) => Stream::from_owner_seed(keys[k]),
            (None, None) => {
                return Err(Error::Value(
                    "SyntheticLesionTransform on the device needs each item's seed, or its file_id \
                     to key the stream"
                        .into(),
                ));
            }
        };
        for l in s.draw_lesions(&stream, spatial, &[])? {
            blobs.extend(SyntheticLesion::blob_terms(&l, spatial, 1.0));
        }
    }
    let (contrast, p) = sequence(None)?;
    let code = match contrast {
        Contrast::SpinEcho => 0u32,
        Contrast::InversionRecovery => 1,
        Contrast::GradientEcho => 2,
        Contrast::DiffusionWeighted => 3,
    };
    let seq = [
        p.tr_ms,
        p.te_ms,
        p.ti_ms,
        p.alpha,
        p.b_value,
        p.adc,
        p.alpha.cos(),
        p.alpha.sin(),
    ];
    let z = lay(call, nl);
    let tab = |o: usize| dev.at(dev.lay.tab + o);
    dev.table(z.blobs, &blobs)?;
    dev.table(z.shifts, &shifts.map(|v| v as f32))?;
    dev.table(z.seq, &seq)?;
    let n = nx * ny * nz;
    let l = &dev.l;
    let grid = |m: usize| -> Result<(u32, u32)> {
        u32::try_from(m.div_ceil(BLOCK as usize))
            .map(|g| (g, b as u32))
            .map_err(|_| Error::Unsupported(format!("{m} voxels exceed one launch")))
    };
    let nn = Arg::L(n as u64);
    let mut a = [Arg::P(x), nn, Arg::P(tab(z.part))];
    l.run("ls_partial", (BLK as u32, b as u32), BLOCK, &mut a)?;
    let mut a = [
        Arg::P(tab(z.part)),
        u(BLK),
        u(b),
        nn,
        Arg::P(tab(z.mean)),
        Arg::P(tab(z.count)),
        Arg::P(tab(z.lohi)),
    ];
    dev.run("ls_mean", b, &mut a)?;
    let mut a = [
        Arg::P(x),
        nn,
        Arg::P(tab(z.mean)),
        Arg::P(tab(z.keys)),
        Arg::P(tab(z.count)),
    ];
    l.run("ls_keys", grid(n)?, BLOCK, &mut a)?;
    let rule = Arg::U(ranks_in_f64()?.into());
    let blocks = (n.div_ceil(BLOCK as usize * 8).clamp(1, 120)) as u32;
    for (qv, qo) in [(0.33f32, z.q[0]), (0.66f32, z.q[1])] {
        let mut a = [
            Arg::P(tab(z.state)),
            Arg::P(tab(z.hist)),
            Arg::P(tab(z.weight)),
            Arg::P(tab(z.count)),
            u(b),
            Arg::F(qv),
            rule,
        ];
        dev.run("q_init_count", 512 * b, &mut a)?;
        for shift in [24u32, 16, 8, 0] {
            let mut a = [
                Arg::P(tab(z.keys)),
                u(n),
                Arg::U(shift),
                Arg::P(tab(z.state)),
                Arg::P(tab(z.hist)),
            ];
            l.run("q_hist", (blocks, b as u32), BLOCK, &mut a)?;
            let mut a = [
                Arg::P(tab(z.hist)),
                Arg::P(tab(z.state)),
                u(b),
                Arg::U(shift),
            ];
            dev.run("q_pick", 2 * b, &mut a)?;
        }
        let mut a = [
            Arg::P(tab(z.state)),
            Arg::P(tab(z.weight)),
            u(b),
            Arg::P(tab(qo)),
        ];
        dev.run("ls_quantile", b, &mut a)?;
    }
    let mut a = [
        Arg::P(x),
        u(nx),
        u(ny),
        u(nz),
        Arg::P(tab(z.mean)),
        Arg::P(tab(z.count)),
        Arg::P(tab(z.q[0])),
        Arg::P(tab(z.q[1])),
        Arg::P(tab(z.blobs)),
        u(nl),
        Arg::P(tab(z.shifts)),
        Arg::U(code),
        Arg::P(tab(z.seq)),
        Arg::P(out),
        Arg::P(tab(z.lohi)),
    ];
    l.run("ls_synth", grid(n)?, BLOCK, &mut a)?;
    let mut a = [Arg::P(out), nn, Arg::P(tab(z.lohi))];
    l.run("ls_norm", grid(n)?, BLOCK, &mut a)
}
