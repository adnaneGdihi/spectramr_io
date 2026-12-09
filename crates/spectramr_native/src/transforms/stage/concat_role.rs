//! `ConcatRole`: a role image made of other images, `torch.cat` of their data on axis 0 with
//! torch's checks and float promotion (`sample::concat`), served as a new scalar image with the
//! identity affine. The head of `quantitative`, whose `target` is its maps concatenated.
//! Equivalence: bitwise (casts that widen exactly, and a byte concatenation). Peak memory: the
//! widened parts and the output.

use super::super::super::core::error::Result;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::concat::cat;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::{Stage, StageCtx, StageSpec};

pub struct ConcatRole {
    keys: Vec<String>,
    into: String,
}

impl StageSpec for ConcatRole {
    const SPEC: Spec = Spec {
        name: "ConcatRole",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("into", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let keys: Vec<String> = a.texts("keys")?.into_iter().map(str::to_owned).collect();
        if keys.is_empty() {
            return Err(a.wrong_value("keys"));
        }
        Ok(ConcatRole {
            keys,
            into: a.text("into")?.to_owned(),
        })
    }
}

impl Stage for ConcatRole {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let parts = self
            .keys
            .iter()
            .map(|k| s.image(k).map(Image::data))
            .collect::<Result<Vec<_>>>()?;
        let joined = cat(&parts)?;
        let image = Image::new(joined, None, Kind::Scalar, Domain::Image)?;
        s.insert(self.into.clone(), Entry::Image(image));
        Ok(())
    }
}
