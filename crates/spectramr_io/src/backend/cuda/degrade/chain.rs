//! A compound degradation chain on a device batch (`degrade::DegradationChain`'s device sibling):
//! the validated links `[(axis, theta), ...]` run one after another on the stream with the batch
//! resident on the device, each link seeded as `degrade::axis_seed(master, axis)`.
//!
//! Every link is the single-link [`apply`] on a complex batch (its own checks, `Spec` option
//! reader, host plan and device body), so a link's output is bitwise the single-link call on the
//! previous one. A real input is lifted to complex once and `|y|` is written once, at the end,
//! as the host chain does. The links ping-pong between two complex buffers and share one link
//! workspace sized to the largest of the links' own. Nothing synchronises or copies to the host.
//!
//! Workspace: [`ChainLayout`]. Links are taken as already checked (axis, theta in `[0, 1]`,
//! declared requirements): the host `DegradationChain` is the one owner of those checks.

use super::dev::{abs_n, fits, lift_n};
use super::{Buffers, MODULE, WsCtx, apply, check_shape, workspace};
use crate::backend::cuda::runtime::rt::Launch;
use crate::backend::cuda::status;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::inputs::{Input, InputShapes, Inputs, Values};
use crate::degrade::table::declared_inputs;
use crate::degrade::{Call, Source};

const NO_OPTS: &[(String, Meta)] = &[];

/// Byte offsets into the caller's workspace, each 256-byte aligned: the two complex ping-pong
/// buffers (`B C H W` each; `pong` also holds a real input's lift) and the region every link
/// runs in (the largest [`super::Layout`] among the links).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainLayout {
    pub ping: usize,
    pub pong: usize,
    pub link: usize,
    pub link_bytes: usize,
    pub bytes: usize,
}

/// The device pointers of one chain call; `status` and `record` as [`Buffers`]'.
pub struct ChainBuffers {
    pub x: u64,
    /// `float32 (B, C, H, W)`: the magnitude.
    pub out: u64,
    pub workspace: (u64, usize),
    pub status: u64,
    pub record: status::Record,
}

/// The caller's inputs a link declares, plus the owners' unknown voxel (`voxel_mm` stated
/// absent) unless given: the chain passes no kwargs, so the default 2-D geometry has none.
fn link_inputs(axis: &str, given: &[Input]) -> Result<Inputs> {
    let declared = declared_inputs(Source::Registry, axis)?;
    let mut v: Vec<Input> = given
        .iter()
        .filter(|i| declared.contains(&i.name.as_str()))
        .cloned()
        .collect();
    if declared.contains(&"voxel_mm") && !v.iter().any(|i| i.name == "voxel_mm") {
        v.push(Input {
            name: "voxel_mm".into(),
            shape: vec![],
            values: Values::None,
        });
    }
    Inputs::new(v)
}

fn call<'a>(axis: &'a str, theta: f64, shape: [usize; 4], seed: i128) -> Call<'a> {
    Call {
        source: Source::Registry,
        name: axis,
        shape,
        theta,
        master_seed: Some(seed),
        threads: 1,
        pool: None,
        chain: &[],
    }
}

fn nonempty(links: &[(&str, f64)]) -> Result<()> {
    if links.is_empty() {
        return Err(Error::Value(
            "a degradation chain must have at least one link".into(),
        ));
    }
    Ok(())
}

/// The workspace bytes of `links` on a `real` (float32) or complex64 batch of `shape` on
/// `ordinal`; `master_seed` and `given` are the seed and inputs the caller will pass to
/// [`apply_chain`].
pub fn chain_workspace(
    links: &[(&str, f64)],
    shape: [usize; 4],
    real: bool,
    ordinal: i32,
    master_seed: i128,
    given: &[Input],
) -> Result<ChainLayout> {
    nonempty(links)?;
    check_shape(shape)?;
    let mut link_bytes = 0usize;
    for (axis, theta) in links {
        let shapes = InputShapes::from(&link_inputs(axis, given)?);
        let ws = WsCtx {
            ordinal,
            inputs: &shapes,
        };
        let lay = workspace(&call(axis, *theta, shape, master_seed), false, &ws, NO_OPTS)?;
        link_bytes = link_bytes.max(lay.bytes);
    }
    let complex = 8 * shape.iter().product::<usize>();
    let two = real || links.len() > 1;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at = at.saturating_add(bytes.div_ceil(256).saturating_mul(256));
        o
    };
    let ping = take(complex);
    let pong = take(if two { complex } else { 0 });
    let link = take(link_bytes);
    fits(ordinal, at, "degradation chain", "its links")?;
    Ok(ChainLayout {
        ping,
        pong,
        link,
        link_bytes,
        bytes: at,
    })
}

/// Compound `links` onto the device batch `x` and write `|y|` to `out`, enqueued on `stream`.
pub fn apply_chain(
    links: &[(&str, f64)],
    shape: [usize; 4],
    real: bool,
    (ordinal, stream): (i32, u64),
    b: ChainBuffers,
    master_seed: i128,
    given: &[Input],
) -> Result<()> {
    let lay = chain_workspace(links, shape, real, ordinal, master_seed, given)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let n: usize = shape.iter().product();
    l.check_extent(b.x, n * if real { 4 } else { 8 }, "x")?;
    l.check_extent(b.out, 4 * n, "out")?;
    l.check_extent(b.workspace.0, b.workspace.1, "workspace")?;
    if b.workspace.1 < lay.bytes {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the chain needs {}",
            b.workspace.1, lay.bytes
        )));
    }
    let at = |o: usize| b.workspace.0 + o as u64;
    let (ping, pong, link) = (at(lay.ping), at(lay.pong), at(lay.link));
    let mut src = b.x;
    if real {
        lift_n(&l, n, b.x, pong)?;
        src = pong;
    }
    for (i, (axis, theta)) in links.iter().enumerate() {
        let dst = if i % 2 == 0 { ping } else { pong };
        let buffers = Buffers {
            x: src,
            out: dst,
            workspace: (link, lay.link_bytes),
            status: b.status,
            record: b.record,
        };
        let ins = link_inputs(axis, given)?;
        let c = call(axis, *theta, shape, master_seed);
        apply(&c, false, (ordinal, stream), buffers, NO_OPTS, &ins)?;
        src = dst;
    }
    abs_n(&l, n, src, b.out)
}
