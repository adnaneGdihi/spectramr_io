//! The coil head's `layout_key`: `rss_image` over the coils of coil-major groups, for a source
//! whose channels are `(coil, group)` complex coil images (the radial BART source after
//! `NufftAdjointRecon`, groups its echoes). The owner reduces the coil axis only,
//! `(|img|^2).sum(dim=coil).sqrt()`, and keeps the groups as channels: `(C G, H, W, D)` is the
//! coil RSS of `(C, G H, W, D)`, returned as `(G, H, W, D)`. The `[C, G]` layout is handed over in
//! metadata and removed once read, so it never reaches the item. Refused on real or k-space
//! input and on a layout that does not match the channels; absent, the head runs as before.
//! Equivalence: that of `rss_image` (the coil sum, then one `sqrt`). Peak memory: as `rss_image`.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta};
use super::super::super::sample::{Array, Subject};
use super::coil_head::{HeadMode, apply, dims};

/// `[C, G]` from `key`'s metadata, removed from the subject.
pub fn take_layout(s: &mut Subject<'_>, key: &str) -> Result<(usize, usize)> {
    let bad = |m: &dyn std::fmt::Debug| {
        Error::Value(format!(
            "CoilCombineTransform: layout {key:?} holds no [coil, group] sizes: {m:?}"
        ))
    };
    let m = match s.remove(key)? {
        Entry::Meta(m) => m,
        _ => return Err(bad(&"not metadata")),
    };
    let size = |v: &Meta| match v {
        Meta::Int(i) if *i > 0 => usize::try_from(*i).ok(),
        _ => None,
    };
    match &m {
        Meta::List(l) | Meta::Tuple(l) => match l.as_slice() {
            [c, g] => match (size(c), size(g)) {
                (Some(c), Some(g)) => Ok((c, g)),
                _ => Err(bad(&m)),
            },
            _ => Err(bad(&m)),
        },
        _ => Err(bad(&m)),
    }
}

/// `rss_image` of coil-major `(coils groups, H, W, D)` complex images per group: `(groups, H, W, D)`.
pub fn grouped(
    a: Array<'static>,
    (coils, groups): (usize, usize),
    is_kspace: bool,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    let s = dims(&a)?;
    if is_kspace || !a.dtype().is_complex() {
        return Err(Error::Value(format!(
            "CoilCombineTransform layout: groups are reduced from complex coil images, got {} {}",
            if is_kspace { "k-space" } else { "image" },
            a.dtype().name()
        )));
    }
    let rows = groups.checked_mul(s[1]);
    if coils.checked_mul(groups) != Some(s[0]) || rows.is_none() {
        return Err(Error::Value(format!(
            "CoilCombineTransform layout [{coils}, {groups}] does not match {} channels",
            s[0]
        )));
    }
    let view = a.reshaped(&[coils, rows.unwrap_or(0), s[2], s[3]])?;
    apply(view, HeadMode::RssImage, false, plan)?.reshaped(&[groups, s[1], s[2], s[3]])
}

#[cfg(test)]
#[path = "tests_coil_head_groups.rs"]
mod tests;
