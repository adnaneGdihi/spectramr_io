//! Reading a repetition group a source served under a private prefix (`sample::repetition`): the
//! stack and its shape, the served order, the stamps; shared by the M4Raw head stages. A stamp of a
//! group whose stack is absent raises, so a group is either whole or not there.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::Args;
use super::super::super::sample::repetition::{
    CONTEXT, FILES, INPUT, LOO, ORDER, PAIR, SHIFTS, TARGET, WINDOW, key,
};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::concat_role::private;

/// Every suffix a group's keys can carry.
pub const SUFFIXES: [&str; 9] = [
    ORDER, PAIR, LOO, CONTEXT, SHIFTS, FILES, WINDOW, INPUT, TARGET,
];

/// The groups of `groups` that are present; none present raises: every item of the member these
/// stages serve carries one, so an item without is a source that forgot to serve it.
pub fn served<'g>(s: &Subject<'_>, stage: &str, groups: &'g [String]) -> Result<Vec<&'g str>> {
    let mut out = Vec::new();
    for p in groups {
        if present(s, stage, p)? {
            out.push(p.as_str());
        }
    }
    if out.is_empty() {
        return Err(Error::Value(format!(
            "{stage}: none of the groups {groups:?} was served"
        )));
    }
    Ok(out)
}

/// The `groups` option: private prefixes, at least one, none twice.
pub fn prefixes(a: &Args<'_>, stage: &str) -> std::result::Result<Vec<String>, Refusal> {
    let groups: Vec<String> = a.texts("groups")?.into_iter().map(str::to_owned).collect();
    let refused = |t: String| Refusal::owner(Class::Value, t);
    if groups.is_empty() {
        return Err(refused(format!("{stage} needs at least one group")));
    }
    for (i, g) in groups.iter().enumerate() {
        if !private(g) {
            return Err(refused(format!(
                "{stage} group {g:?} must be a private prefix (a leading underscore)"
            )));
        }
        if groups[..i].contains(g) {
            return Err(refused(format!("{stage} names group {g:?} twice")));
        }
    }
    Ok(groups)
}

/// Whether group `p` is present: its stack is. A stamp of an absent group raises.
pub fn present(s: &Subject<'_>, stage: &str, p: &str) -> Result<bool> {
    if s.contains(p) {
        return Ok(true);
    }
    match SUFFIXES.iter().map(|x| key(p, x)).find(|k| s.contains(k)) {
        Some(k) => Err(Error::Value(format!(
            "{stage}: {k:?} was served without its group {p:?}"
        ))),
        None => Ok(false),
    }
}

/// The group's context for error texts.
pub fn context(s: &Subject<'_>, p: &str) -> Result<String> {
    match s.get(&key(p, CONTEXT)) {
        Some(Entry::Meta(Meta::Str(c))) => Ok(c.clone()),
        _ => Err(Error::Value(format!("{:?} must be text", key(p, CONTEXT)))),
    }
}

/// The served order: a permutation of the `N` load positions, the input first.
pub fn order(s: &Subject<'_>, stage: &str, p: &str) -> Result<Vec<usize>> {
    order_of(stage, p, s.get(&key(p, ORDER)))
}

/// The order a served `p_order` entry states, as [`order`] (`None`: not served).
pub fn order_of(stage: &str, p: &str, got: Option<&Entry<'_>>) -> Result<Vec<usize>> {
    let k = key(p, ORDER);
    let bad = || Error::Value(format!("{stage}: {k:?} must be a permutation of 0..N"));
    let Some(Entry::Meta(Meta::List(v))) = got else {
        return Err(bad());
    };
    let o: Vec<usize> = v
        .iter()
        .map(|m| match m {
            Meta::Int(i) => usize::try_from(*i).ok(),
            _ => None,
        })
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    let mut seen = vec![false; o.len()];
    for &i in &o {
        if i >= o.len() || std::mem::replace(&mut seen[i], true) {
            return Err(bad());
        }
    }
    if o.is_empty() {
        return Err(bad());
    }
    Ok(o)
}

/// The stack's dtype and `(N S, C, H, W)`, `n` repetitions of `S` slices each: `(dtype, [S, C, H, W])`.
pub fn stack_shape(s: &Subject<'_>, stage: &str, p: &str, n: usize) -> Result<(DType, [usize; 4])> {
    let x = s.image(p)?.data();
    match (x.dtype(), x.shape()) {
        (dt @ (DType::C64 | DType::C128), &[ns, c, h, w]) if n > 0 && ns % n == 0 && ns > 0 => {
            Ok((dt, [ns / n, c, h, w]))
        }
        (dt, shape) => Err(Error::Value(format!(
            "{stage}: group {p:?} must be complex (N S, C, H, W) for {n} repetitions, got {} {shape:?}",
            dt.name()
        ))),
    }
}

/// A bool stamp, removed.
pub fn take_bool(s: &mut Subject<'_>, k: &str) -> Result<bool> {
    match s.remove(k) {
        Ok(Entry::Meta(Meta::Bool(b))) => Ok(b),
        _ => Err(Error::Value(format!("{k:?} must be a bool stamp"))),
    }
}

/// Removes `keys` when present.
pub fn drop_keys(s: &mut Subject<'_>, keys: &[String]) -> Result<()> {
    for k in keys {
        if s.contains(k) {
            s.remove(k)?;
        }
    }
    Ok(())
}
