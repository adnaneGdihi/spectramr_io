//! The body of the relabel/concatenate stages (`transforms::device::heads`): the plan's copies
//! (`transforms::device::copies`) launched one per copy, the per-item offset table uploaded once
//! through pinned staging, and any host-valued integer outputs uploaded into their buffers.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::copies::{Copy, canonical, decode};
use crate::transforms::device::heads::table_parts;
use crate::transforms::device::{Call, Plan};

const BLOCK: u32 = 256;

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(table_parts(&p.tables)?.0.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, _call: &Call, bufs: &Buffers) -> Result<()> {
    let (tab, uploads) = table_parts(&p.tables)?;
    if !tab.is_empty() {
        dev.l.upload(dev.at(0), tab)?;
    }
    for (out, vals) in uploads {
        let dst = *bufs
            .outputs
            .get(out)
            .ok_or_else(|| Error::Value(format!("upload to output {out}")))?;
        dev.l.upload(dst, vals)?;
    }
    let (copies, _) = decode(&p.params)?;
    for c in &copies {
        launch(dev, c, bufs)?;
    }
    Ok(())
}

/// One copy on the stream.
pub(super) fn launch(dev: &Dev, c: &Copy, bufs: &Buffers) -> Result<()> {
    if c.n.contains(&0) {
        return Ok(());
    }
    let (n, ss, ds) = canonical(c)?;
    let (Some(&x), Some(&y)) = (bufs.inputs.get(c.src), bufs.outputs.get(c.dst)) else {
        return Err(Error::Value(format!("copy {} -> {}", c.src, c.dst)));
    };
    let rows: u64 = n[..5].iter().map(|&v| u64::from(v)).product();
    let bx = n[5].div_ceil(BLOCK);
    let by = rows.min(65535) as u32;
    let tab = c.tab.map_or(0, |t| dev.at(8 * t));
    let mut a: Vec<Arg> = vec![Arg::P(x), Arg::P(y)];
    a.extend(n.iter().map(|&v| Arg::U(v)));
    a.extend(ss.iter().map(|&v| Arg::L(v as u64)));
    a.extend(ds.iter().map(|&v| Arg::L(v as u64)));
    a.extend([Arg::L(c.so as u64), Arg::L(c.dof as u64), Arg::P(tab)]);
    dev.l.run(
        &format!("lf_copy_{}", c.kind.tag()),
        (bx, by),
        BLOCK,
        &mut a,
    )
}
