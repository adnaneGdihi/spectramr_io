//! Moves of whole frames (the channel axis) as tables of source frames, the form the cine stages
//! (`temporal`) decide from their draws: the host copies bytes by them ([`Moves::apply`]) and a device
//! chain gathers by them ([`Moves::drawn`], `backend::cuda::transforms::temporal`).
//! Peak memory: one output image at a time.

use super::super::super::core::error::Result;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Drawn, ItemDesc, Published};

/// A copy of `x` whose frame `c` is source frame `table[c]`, or zero for `None`.
fn frames(x: &Array<'_>, table: &[Option<usize>]) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(x.dtype(), x.shape())?;
    let block = x.nbytes() / x.shape()[0].max(1);
    let (src, dst) = (x.bytes(), out.bytes_mut()?);
    for (c, f) in table.iter().enumerate() {
        if let Some(f) = f {
            dst[c * block..(c + 1) * block].copy_from_slice(&src[f * block..(f + 1) * block]);
        }
    }
    Ok(out)
}

fn replace(s: &mut Subject<'_>, key: &str, data: Array<'static>) -> Result<()> {
    let affine = *s.image(key)?.affine();
    let img = Image::new(data, Some(affine), Kind::Scalar, Domain::Image)?;
    s.insert(key.to_owned(), Entry::Image(img));
    Ok(())
}

/// What one call does: per moved image its source frame per output frame (`None`: zeros), and the
/// stage's stamp. Decided without a voxel, so the host and a device chain share it.
pub struct Moves {
    images: Vec<(String, Table)>,
    stamp: (&'static str, Meta),
}

/// Per output frame its source frame, `None` for zeros.
pub type Table = Vec<Option<usize>>;

impl Moves {
    /// The keyed scalar images of `item`, each moved by `table(frames)`. An image keyed twice is
    /// moved twice, by one table.
    pub fn of(
        item: &ItemDesc<'_>,
        keys: &[String],
        stamp: (&'static str, Meta),
        table: impl Fn(usize) -> Result<Table>,
    ) -> Result<Self> {
        let mut images: Vec<(String, Table)> = Vec::new();
        for key in keys {
            let Some(i) = item.image(key).filter(|i| i.kind == Kind::Scalar) else {
                continue;
            };
            let t = table(i.shape[0])?;
            match images.iter_mut().find(|(k, _)| k == key) {
                Some((_, done)) => *done = t.iter().map(|f| f.and_then(|f| done[f])).collect(),
                None => images.push((key.clone(), t)),
            }
        }
        Ok(Moves { images, stamp })
    }

    pub fn apply(self, s: &mut Subject<'_>) -> Result<()> {
        for (key, table) in self.images {
            let out = frames(s.image(&key)?.data(), &table)?;
            replace(s, &key, out)?;
        }
        s.insert(self.stamp.0.into(), Entry::Meta(self.stamp.1));
        Ok(())
    }

    /// One [`GATHER`] per image, and the stamp.
    pub fn drawn(self) -> Drawn {
        let option = |t: Table| {
            let at = |f: Option<usize>| Meta::Int(f.map_or(-1, |f| f as i64));
            vec![(
                "frames".to_owned(),
                Meta::List(t.into_iter().map(at).collect()),
            )]
        };
        let images = self.images.into_iter().map(|(k, t)| (k, option(t)));
        let twin = Drawn::Twin {
            name: GATHER.name,
            images: images.collect(),
        };
        let published = Published {
            entries: vec![(self.stamp.0.into(), self.stamp.1)],
            ..Published::default()
        };
        Drawn::Placed(Box::new(twin), published)
    }
}

/// The device call of every stage here: each output frame's source frame, `-1` for zeros.
pub const GATHER: Spec = Spec {
    name: "FrameGather",
    options: &[Opt::required("frames", Ty::Ints)],
};

/// The table of one `FrameGather` item, as [`Moves::drawn`] wrote it.
pub fn gathered(options: &[(String, Meta)]) -> Result<Table> {
    let frames = Args::new(&GATHER, options)?.ints("frames")?;
    Ok(frames.iter().map(|&f| usize::try_from(f).ok()).collect())
}

/// `torch.roll` of `n` frames by `shift`.
pub fn rolled(n: usize, shift: i64) -> Table {
    (0..n as i64)
        .map(|c| Some((c - shift).rem_euclid(n as i64) as usize))
        .collect()
}

pub fn reversed(n: usize) -> Table {
    (0..n).rev().map(Some).collect()
}

/// The frames `keep` keeps, in place.
pub fn masked(keep: &[bool]) -> Table {
    (keep.iter().enumerate())
        .map(|(c, &k)| k.then_some(c))
        .collect()
}
