//! A traced item: copies of an item's tensors taken at named points of its own item path (the
//! family's item, then after a named head stage), for the loader's snapshot records. The family
//! decides what is captured and where (`Trace::record` now, `Trace::after` a head stage); the
//! item path fires the taps (`plan::heads::item_traced`). Nothing is copied on an untraced item.
//!
//! A tap whose stage never ran raises at `finish`: a record the family promised is never dropped.
//! `Rows` turns the family's `(S, C, H, W)` k-space rows into the served `(C, H, W, S)`, so every
//! record holds the slice axis last, as the served images do. Peak memory: one copy per captured
//! tensor.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::permute::permute_bytes;
use super::super::sample::array::Array;
use super::super::sample::image::{Domain, Image, Kind};
use super::super::sample::{Entry as Slot, Meta, Subject};

/// One snapshot record: its name, `(label, tensor or None)` in order, and its parameters.
#[derive(Clone, Debug)]
pub struct Record {
    pub name: &'static str,
    pub tensors: Vec<(String, Option<Slot<'static>>)>,
    pub params: Vec<(String, Meta)>,
}

/// How a captured image is held in its record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// As the item holds it.
    Served,
    /// `(S, C, H, W)` rows moved to `(C, H, W, S)`.
    Rows,
}

struct Tap {
    after: &'static str,
    name: &'static str,
    keys: &'static [(&'static str, &'static str)],
    layout: Layout,
    params: Vec<(String, Meta)>,
}

/// The records of one item, and the taps still to fire.
#[derive(Default)]
pub struct Trace {
    records: Vec<Record>,
    taps: Vec<Tap>,
}

impl Trace {
    /// A record taken now.
    pub fn record(&mut self, r: Record) {
        self.records.push(r);
    }

    /// Record `name`: `keys` (`(label, item key)`; an absent key is recorded as None) copied after
    /// head stage `after` first runs.
    pub fn after(
        &mut self,
        after: &'static str,
        name: &'static str,
        keys: &'static [(&'static str, &'static str)],
        layout: Layout,
        params: Vec<(String, Meta)>,
    ) {
        self.taps.push(Tap {
            after,
            name,
            keys,
            layout,
            params,
        });
    }

    /// Head stage `stage` has run on `s`: the taps waiting on it are taken.
    pub fn fire(&mut self, stage: &str, s: &Subject<'_>) -> Result<()> {
        let (now, wait): (Vec<Tap>, Vec<Tap>) = std::mem::take(&mut self.taps)
            .into_iter()
            .partition(|t| t.after == stage);
        self.taps = wait;
        for t in now {
            let tensors = t
                .keys
                .iter()
                .map(|&(label, key)| Ok((label.to_owned(), copied(s.get(key), t.layout)?)))
                .collect::<Result<_>>()?;
            self.records.push(Record {
                name: t.name,
                tensors,
                params: t.params,
            });
        }
        Ok(())
    }

    /// Head stage `stage` runs elsewhere: whoever runs it takes the records that wait on it.
    pub fn leave(&mut self, stage: &str) {
        self.taps.retain(|t| t.after != stage);
    }

    /// The records in the order they were taken; a tap that never fired raises.
    pub fn finish(self) -> Result<Vec<Record>> {
        if let Some(t) = self.taps.first() {
            return Err(Error::Runtime(format!(
                "snapshot record {:?} waits on head stage {:?}, which the item path did not run",
                t.name, t.after
            )));
        }
        Ok(self.records)
    }
}

fn copied(e: Option<&Slot<'_>>, layout: Layout) -> Result<Option<Slot<'static>>> {
    Ok(match e {
        None => None,
        Some(Slot::Image(img)) if layout == Layout::Rows => Some(image(rows_last(img.data())?)?),
        Some(Slot::Image(img)) => Some(image(img.data().clone().into_owned())?),
        Some(Slot::Array { data, bool }) => Some(Slot::Array {
            data: data.clone().into_owned(),
            bool: *bool,
        }),
        Some(Slot::Meta(m)) => Some(Slot::Meta(m.clone())),
    })
}

/// `a` as an image slot.
pub fn image(a: Array<'static>) -> Result<Slot<'static>> {
    Ok(Slot::Image(Image::new(
        a,
        None,
        Kind::Scalar,
        Domain::Image,
    )?))
}

/// `(S, C, H, W)` -> `(C, H, W, S)`, contiguous.
pub fn rows_last(a: &Array<'_>) -> Result<Array<'static>> {
    let &[s, c, h, w] = a.shape() else {
        return Err(Error::Value(format!(
            "a snapshot record of k-space rows is (S, C, H, W), got {:?}",
            a.shape()
        )));
    };
    let mut out = Array::zeros_of(a.dtype(), &[c, h, w, s])?;
    permute_bytes(
        a.bytes(),
        a.itemsize(),
        a.shape(),
        &[1, 2, 3, 0],
        out.bytes_mut()?,
        1,
    )?;
    Ok(out)
}

/// The `n` equal blocks of `a` along its first axis.
pub fn blocks(a: &Array<'_>, n: usize) -> Result<Vec<Array<'static>>> {
    let shape = a.shape();
    if n == 0 || shape.is_empty() || !shape[0].is_multiple_of(n) {
        return Err(Error::Value(format!(
            "{n} blocks do not divide an array of shape {shape:?}"
        )));
    }
    let mut block = shape.to_vec();
    block[0] /= n;
    let step = a.nbytes() / n;
    a.bytes()
        .chunks_exact(step)
        .map(|b| Ok(Array::view_bytes(a.dtype(), &block, b)?.into_owned()))
        .collect()
}
