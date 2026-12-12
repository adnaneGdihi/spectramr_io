//! `ConcatRole` on a batch: each group's parts placed on the channel axis of its output through
//! the copy `Builder` (`heads`).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::stage::concat_role::ConcatRole;
use super::heads::{Builder, shared_options};
use super::{Call, Plan, TensorDesc, batch, build, input};

/// `ConcatRole`: each group's parts (an earlier group's `into` read as its own parts) placed on
/// the channel axis of its output, widened to the widest float part as `sample::concat`.
pub fn concat_role(call: &Call) -> Result<Plan> {
    let st: ConcatRole = build(shared_options(call)?.clone())?;
    let mut b = Builder::new(call);
    let mut made: Vec<(String, Vec<String>)> = Vec::new();
    let groups = st.groups();
    for (keys, into) in &groups {
        let mut parts = Vec::new();
        for k in keys {
            match made.iter().find(|(m, _)| m == k) {
                Some((_, p)) => parts.extend(p.iter().cloned()),
                None => parts.push(k.clone()),
            }
        }
        made.retain(|(m, _)| m != into);
        made.push((into.clone(), parts));
    }
    let n = batch(call)?;
    for (into, parts) in made
        .iter()
        .filter(|(m, _)| !super::super::stage::concat_role::private(m))
    {
        let descs: Vec<&TensorDesc> = parts
            .iter()
            .map(|p| input(call, p))
            .collect::<Result<_>>()?;
        let (first, wide) = (descs[0], widest(call, &descs)?);
        let mut shape = first.shape.clone();
        if shape.len() < 2
            || descs
                .iter()
                .any(|d| d.shape.len() != shape.len() || d.shape[2..] != shape[2..])
        {
            let got: Vec<&Vec<usize>> = descs.iter().map(|d| &d.shape).collect();
            return Err(Error::Runtime(format!(
                "ConcatRole {into:?}: torch.cat needs parts that match except in dimension 0, got \
                 {got:?} (batch {n} first)"
            )));
        }
        shape[1] = descs.iter().map(|d| d.shape[1]).sum();
        let o = b.output(into, shape, wide);
        // The host's joined key is a new image built from its first part's.
        b.plan.like.push(super::like(into, &parts[0], ""));
        let mut at = 0;
        for (p, d) in parts.iter().zip(&descs) {
            b.place(p, o, at)?;
            at += d.shape[1];
        }
    }
    for (keys, _) in &groups {
        for k in keys
            .iter()
            .filter(|k| super::super::stage::concat_role::private(k))
        {
            b.drop_key(k);
        }
    }
    Ok(b.finish())
}

/// `torch.cat`'s float promotion of `parts` (one dtype when they all agree).
fn widest(call: &Call, parts: &[&TensorDesc]) -> Result<DType> {
    let d0 = parts[0].dtype;
    if parts.iter().all(|p| p.dtype == d0) {
        return Ok(d0);
    }
    let rank = |d: DType| {
        [DType::F16, DType::F32, DType::F64]
            .iter()
            .position(|&x| x == d)
    };
    match parts
        .iter()
        .map(|p| rank(p.dtype))
        .collect::<Option<Vec<_>>>()
    {
        Some(r) => Ok([DType::F16, DType::F32, DType::F64][*r.iter().max().unwrap_or(&0)]),
        None => Err(Error::Type(format!(
            "{}: torch.cat promotes float16/32/64 parts only, got {:?}",
            call.name,
            parts.iter().map(|p| p.dtype.name()).collect::<Vec<_>>()
        ))),
    }
}
