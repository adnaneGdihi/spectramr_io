//! `ContrastViews`: `ContrastiveViews` of `M4RawTripletDataset` (`m4raw_triplet_dataset.py:227`)
//! as a stage. The pair of channels `(a, b)` is the private int stamp `pair`, which the family
//! draws (the draw needs the item's scope) and the stage removes; the views are channels `a` and
//! `b` of `key` `(N, H, W, 1)`, served as tensors `(1, H, W)` under `into`, as the owner's
//! `x[a, ..., 0].unsqueeze(0).clone()`. With no pair stamp (views off) the item passes.
//!
//! Refused at build: a public `pair` name, an `into` that is not two keys. Raised: a pair that is
//! not two channel indices of `key`, a `key` not `(N, H, W, 1)`.
//!
//! Equivalence: bitwise (a byte copy). Peak memory: the two views.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::Array;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::concat_role::private;
use super::{Stage, StageCtx, StageSpec};

pub struct ContrastViews {
    key: String,
    pair: String,
    into: [String; 2],
}

impl StageSpec for ContrastViews {
    const SPEC: Spec = Spec {
        name: "ContrastViews",
        options: &[
            Opt::required("key", Ty::Text),
            Opt::required("pair", Ty::Text),
            Opt::required("into", Ty::Texts),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let pair = a.text("pair")?.to_owned();
        if !private(&pair) {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "ContrastViews pair {pair:?} must be a private stamp (a leading underscore)"
                ),
            ));
        }
        let into: [String; 2] = a
            .texts("into")?
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| a.wrong_value("into"))?;
        Ok(ContrastViews {
            key: a.text("key")?.to_owned(),
            pair,
            into,
        })
    }
}

impl ContrastViews {
    /// `(key, pair, into)` (the device description's reading).
    pub fn parts(&self) -> (&str, &str, &[String; 2]) {
        (&self.key, &self.pair, &self.into)
    }
}

fn channel(m: &Meta, n: usize) -> Option<usize> {
    match m {
        Meta::Int(c) => usize::try_from(*c).ok().filter(|c| *c < n),
        _ => None,
    }
}

impl Stage for ContrastViews {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.pair) {
            return Ok(());
        }
        let pair = s.remove(&self.pair)?;
        let x = s.image(&self.key)?.data();
        let [n, h, w, 1] = <[usize; 4]>::try_from(x.shape()).unwrap_or([0, 0, 0, 0]) else {
            return Err(Error::Value(format!(
                "ContrastViews: {:?} is {:?}, not (N, H, W, 1)",
                self.key,
                x.shape()
            )));
        };
        let picked = match &pair {
            Entry::Meta(Meta::List(v)) if v.len() == 2 => channel(&v[0], n).zip(channel(&v[1], n)),
            _ => None,
        };
        let Some((a, b)) = picked else {
            return Err(Error::Index(format!(
                "ContrastViews: {:?} is not two channels of {:?}'s {n}",
                self.pair, self.key
            )));
        };
        let size = x.nbytes() / n;
        let views = [a, b].map(|c| -> Result<Array<'static>> {
            let mut v = Array::zeros_of(x.dtype(), &[1, h, w])?;
            v.bytes_mut()?
                .copy_from_slice(&x.bytes()[c * size..(c + 1) * size]);
            Ok(v)
        });
        for (name, v) in self.into.iter().zip(views) {
            s.insert_array(name, v?, false);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_contrast_views.rs"]
mod tests;
