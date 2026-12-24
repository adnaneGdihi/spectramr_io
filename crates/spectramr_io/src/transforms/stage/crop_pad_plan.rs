//! `Crop`, `Pad` and `CropOrPad` planned for a device batch: the affines they leave and the grids
//! their device calls move. Peak memory: the image names.

use super::super::super::sample::geometry::shift;
use super::super::super::sample::subject::Meta;
use super::{Drawn, ImageDesc, ItemDesc, Published, Select};

/// The affines of the images `select` keeps, their origins moved by each of `starts` in turn.
pub(super) fn shifted(select: &Select, item: &ItemDesc<'_>, starts: &[[i64; 3]]) -> Published {
    let moved = |i: ImageDesc<'_>| {
        let affine = starts.iter().fold(*i.affine, |a, s| shift(&a, *s));
        (i.name.to_owned(), affine)
    };
    Published {
        affines: (item.selected(select, false).into_iter())
            .map(moved)
            .collect(),
        entries: Vec::new(),
    }
}

/// `Crop` and `Pad` on a device batch: one call moves the images on `input`'s grid, so images on
/// more grids get a call per grid that names its own.
pub(super) fn by_grid(select: &Select, item: &ItemDesc<'_>) -> Drawn {
    let kept = item.selected(select, false);
    if kept.is_empty() {
        return Drawn::Skip;
    }
    let input = item.image("input").map(|i| i.size());
    if kept.iter().all(|i| Some(i.size()) == input) {
        return Drawn::Whole;
    }
    let mut grids: Vec<([usize; 3], Vec<&str>)> = Vec::new();
    for i in &kept {
        match grids.iter_mut().find(|g| g.0 == i.size()) {
            Some(g) => g.1.push(i.name),
            None => grids.push((i.size(), vec![i.name])),
        }
    }
    let call = |(_, names): ([usize; 3], Vec<&str>)| {
        let own = names.iter().map(|n| Meta::Str((*n).into())).collect();
        let include = vec![("include".into(), Meta::List(own))];
        (names[0].to_owned(), include, None)
    };
    Drawn::Images(grids.into_iter().map(call).collect())
}
