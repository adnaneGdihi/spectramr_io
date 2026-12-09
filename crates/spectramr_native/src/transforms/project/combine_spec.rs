//! `CoilCombine` built from the options its shell derives (`_plane_options`): the public
//! constructor options plus the two rules the shell resolves, `real_input` and `pairing`. The
//! derived two are not user knobs, so the row lists only the public ones in `plane_table()`.
//! Peak memory: the key list.

use super::super::super::coils::kspace::Pairing;
use super::super::super::core::names::named;
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::stage::StageSpec;
use super::combine::{CoilCombine, Method, RealInput};

impl StageSpec for CoilCombine {
    const SPEC: Spec = Spec {
        name: "CoilCombineTransform",
        options: &[
            Opt::required("method", Ty::Text),
            Opt::required("keys", Ty::Texts),
            Opt::required("sensitivity_key", Ty::Text),
            Opt::required("channel_groups", Ty::Int),
            Opt::required("real_input", Ty::Text),
            Opt::required("pairing", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> Result<Self, Refusal> {
        let method = match a.text("method")? {
            "rss" => Method::Rss,
            "rss_image" => Method::RssImage,
            "rss_per_channel" => Method::RssPerChannel,
            "sense" => Method::Sense,
            other => {
                return Err(Refusal::owner(
                    Class::Value,
                    format!("Unknown method: {other}"),
                ));
            }
        };
        let name = a.text("real_input")?;
        let real_input = named(&RealInput::NAMES, name).ok_or_else(|| {
            let valid: Vec<&str> = RealInput::NAMES.iter().map(|(n, _)| *n).collect();
            Refusal::owner(
                Class::Value,
                format!("_real_input {name:?} is not one of {valid:?}"),
            )
        })?;
        Ok(CoilCombine {
            method,
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            sensitivity_key: a.text("sensitivity_key")?.to_owned(),
            groups: usize::try_from(a.int("channel_groups")?)
                .map_err(|_| a.wrong_value("channel_groups"))?,
            real_input,
            pairing: Pairing::parse(a.text("pairing")?)
                .map_err(|e| Refusal::owner(Class::Value, e.to_string()))?,
        })
    }
}
