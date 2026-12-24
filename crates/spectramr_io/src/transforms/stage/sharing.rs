//! Which images of a device batch one call serves together: those over one buffer, alike on every
//! item, that the stage treats alike. A per-image option gives each its own value, so equal
//! options are not enough: the values they hold for the two images must be equal too.
//! Peak memory: the image names.

use super::super::super::sample::subject::Meta;
use super::cursor::{ImageCall, Served};
use super::{ItemDesc, Options, Stage};

/// The images over one buffer with one shape, and one kind and affine per item of `rows`, per
/// buffer of two or more. `input` comes first: a stage keeps the first of a group, and a batch
/// call reads its grid off `input`. `items` list the same images in the same order.
pub fn groups(items: &[ItemDesc<'_>], rows: &[usize]) -> Vec<Vec<String>> {
    let first = &items[rows[0]].0;
    let same = |a: usize, b: usize| {
        first[a].buffer.is_some()
            && (first[a].buffer, first[a].shape) == (first[b].buffer, first[b].shape)
            && rows.iter().all(|&r| {
                let (x, y) = (&items[r].0[a], &items[r].0[b]);
                x.kind == y.kind && x.affine == y.affine
            })
    };
    let mut out = Vec::new();
    for k in 0..first.len() {
        if (0..k).any(|j| same(k, j)) {
            continue;
        }
        let twins = (k..first.len()).filter(|&j| same(k, j));
        let mut names: Vec<String> = twins.map(|j| first[j].name.to_owned()).collect();
        names.sort_by_key(|n| n != "input");
        if names.len() > 1 {
            out.push(names);
        }
    }
    out
}

/// A batch call's groups: the image `stage` keeps for each, and the others it serves.
pub fn batch(stage: &dyn Stage, item: &ItemDesc<'_>, groups: Vec<Vec<String>>) -> Vec<Served> {
    let served = groups.into_iter().filter_map(|twins| {
        let kept = stage.once(item, &twins)?;
        let rest = twins.into_iter().filter(|n| *n != kept).collect();
        Some((kept, rest))
    });
    served.collect()
}

/// `options` hold one value for the images `a` and `b`: no map tells them apart.
fn one_value(options: &Options, a: &str, b: &str) -> bool {
    let at = |v: &[(String, Meta)], k: &str| v.iter().find(|(n, _)| n == k).map(|(_, m)| m.clone());
    options.iter().all(|(_, m)| match m {
        Meta::Map(v) => at(v, a) == at(v, b),
        _ => true,
    })
}

fn alike(a: &ImageCall, b: &ImageCall, own: &Options) -> bool {
    a.seeds == b.seeds
        && a.options == b.options
        && one_value(own, &a.image, &b.image)
        && a.options.iter().all(|o| one_value(o, &a.image, &b.image))
}

/// Drops from `calls` each one an earlier call of its group serves. `own` are the stage's
/// options; `None` when they cannot be compared, and then every image keeps its call.
pub fn calls(
    calls: &mut Vec<ImageCall>,
    own: Option<&Options>,
    groups: &[Vec<String>],
) -> Vec<Served> {
    let Some(own) = own else {
        return Vec::new();
    };
    let group = |n: &str| groups.iter().position(|g| g.iter().any(|x| x == n));
    let mut kept: Vec<ImageCall> = Vec::with_capacity(calls.len());
    let mut served: Vec<Served> = Vec::new();
    for c in calls.drain(..) {
        let g = group(&c.image);
        let twin = (kept.iter())
            .find(|k| g.is_some() && group(&k.image) == g && alike(k, &c, own))
            .map(|k| k.image.clone());
        match twin {
            None => kept.push(c),
            Some(k) => match served.iter_mut().find(|s| s.0 == k) {
                Some(s) => s.1.push(c.image),
                None => served.push((k, vec![c.image])),
            },
        }
    }
    *calls = kept;
    served
}
