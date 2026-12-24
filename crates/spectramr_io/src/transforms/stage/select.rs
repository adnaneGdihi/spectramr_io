//! `include` / `exclude`: the images a selecting stage works on. Peak memory: the names.

use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Ty};
use super::super::super::sample::subject::Subject;

/// The options every selecting stage reads besides its own.
pub const SELECT_OPTIONS: [Opt; 2] = [
    Opt::required("include", Ty::Maybe(&Ty::Texts)),
    Opt::required("exclude", Ty::Maybe(&Ty::Texts)),
];

/// `include` and `exclude` of a stage's options.
pub fn select_of(a: &Args<'_>) -> std::result::Result<Select, Refusal> {
    let own = |l: Option<Vec<&str>>| l.map(|v| v.into_iter().map(str::to_owned).collect());
    Ok(Select {
        include: own(a.maybe_texts("include")?),
        exclude: own(a.maybe_texts("exclude")?),
    })
}

/// `include`/`exclude` of a transform, as `SubjectCore.get_images` filters by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Select {
    pub include: Option<Vec<String>>,
    pub exclude: Option<Vec<String>>,
}

impl Select {
    /// The selected image names in insertion order; `intensity_only` keeps scalar images.
    pub fn names(&self, s: &Subject<'_>, intensity_only: bool) -> Vec<String> {
        s.images(intensity_only)
            .into_iter()
            .filter(|(n, _)| self.has(n))
            .map(|(n, _)| n.to_owned())
            .collect()
    }

    /// Whether image `name` is selected: in `include` when given, and not in `exclude`.
    pub fn has(&self, name: &str) -> bool {
        let lists = |l: &Option<Vec<String>>| l.as_ref().map(|v| v.iter().any(|x| x == name));
        lists(&self.include) != Some(false) && lists(&self.exclude) != Some(true)
    }
}
