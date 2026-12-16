//! The constructor checks of the coil and bias-field project stages (see `checks`), with the
//! owners' texts; each prints the value as the caller gave it.
//! Peak memory: the message string.

use super::super::super::coils::compress::Solver;
use super::super::super::coils::dropout::{keep_error, keep_ok};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::sample::args::{Args, Opt, Spec};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::checks::{OptionCheck, int, num, owned, read, repr, rule, text, value};
use super::slice_profile::Profile;

fn items<'m>(k: &str, v: &'m Meta) -> Result<&'m [Meta], Refusal> {
    match v {
        Meta::List(l) | Meta::Tuple(l) => Ok(l),
        m => Err(Refusal::owner(
            Class::Type,
            format!("{k} must be iterable, got {}", repr(m)),
        )),
    }
}

fn is_text(v: &Meta, one_of: &[&str]) -> bool {
    matches!(v, Meta::Str(s) if one_of.contains(&s.as_str()))
}

rule!(
    CoilSubsetCheck,
    "CoilSubset",
    [read("keep"), read("reference")],
    |a| {
        let keep = a.value("keep")?;
        let list = items("keep", keep)?;
        let indices = list
            .iter()
            .map(|i| int("keep", i))
            .collect::<Result<Vec<_>, _>>()?;
        if !keep_ok(&indices) {
            return Err(owned(keep_error(&repr(&Meta::List(list.to_vec())))));
        }
        let reference = a.value("reference")?;
        if !is_text(reference, &["full", "subset"]) {
            return Err(value(format!(
                "coil_subset reference must be one of ['full', 'subset'], got {}.",
                repr(reference)
            )));
        }
        Ok(())
    }
);

rule!(
    SliceProfileTransformCheck,
    "SliceProfileTransform",
    [
        read("profile"),
        read("slice_thickness_mm"),
        read("kernel_length"),
        Opt::any("decimate"),
        Opt::any("z_axis"),
        Opt::any("keys")
    ],
    |a| {
        let (p, t, k) = (
            a.value("profile")?,
            a.value("slice_thickness_mm")?,
            a.value("kernel_length")?,
        );
        if !is_text(p, &Profile::NAMES) {
            return Err(value(format!(
                "profile must be one of {}, got {}",
                pyrepr::list(&Profile::NAMES),
                repr(p)
            )));
        }
        if num("slice_thickness_mm", t)? <= 0.0 {
            return Err(value(format!(
                "slice_thickness_mm must be > 0, got {}",
                text(t)
            )));
        }
        let kx = num("kernel_length", k)?;
        if kx < 3.0 {
            return Err(value(format!(
                "kernel_length must be >= 3, got {}",
                text(k)
            )));
        }
        if !is_text(p, &["shinnar_le_roux"]) && kx.rem_euclid(2.0) == 0.0 {
            let n = int("kernel_length", k)?;
            return Err(value(format!(
                "kernel_length must be odd, got {n}; use {} or {}",
                n - 1,
                n + 1
            )));
        }
        Ok(())
    }
);

fn homomorphic(a: &Args<'_>) -> Result<(), Refusal> {
    let (sm, k) = (a.value("smoothness")?, a.value("kernel_size")?);
    if num("smoothness", sm)? <= 0.0 {
        return Err(value(format!(
            "smoothness must be positive, got {}",
            text(sm)
        )));
    }
    if num("kernel_size", k)?.rem_euclid(2.0) == 0.0 {
        return Err(value(format!("kernel_size must be odd, got {}", text(k))));
    }
    Ok(())
}

rule!(
    HomomorphicBiasFieldDecompositionCheck,
    "HomomorphicBiasFieldDecomposition",
    [read("smoothness"), read("kernel_size")],
    |a| { homomorphic(a) }
);

rule!(
    HomomorphicBiasFieldCorrectionCheck,
    "HomomorphicBiasFieldCorrection",
    [
        read("smoothness"),
        read("kernel_size"),
        read("foreground_fraction")
    ],
    |a| {
        let f = a.value("foreground_fraction")?;
        let x = num("foreground_fraction", f)?;
        if !(x > 0.0 && x < 1.0) {
            return Err(value(format!(
                "foreground_fraction must lie in (0, 1), got {}",
                text(f)
            )));
        }
        homomorphic(a)
    }
);

rule!(
    CoilWhiteningCheck,
    "CoilWhitening",
    [read("source"), read("dataset_type"), read("m4raw")],
    |a| {
        let source = a.value("source")?;
        if !is_text(source, &["committed", "scan"]) {
            return Err(value(format!(
                "coil_whitening source must be one of ['committed', 'scan'], got {}.",
                repr(source)
            )));
        }
        let (dataset, m4raw) = (a.value("dataset_type")?, a.value("m4raw")?);
        if is_text(source, &["committed"]) && !items("m4raw", m4raw)?.contains(dataset) {
            return Err(value(format!(
                "data.coils.whitening.source: committed whitens with the M4Raw noise covariance; \
                 data.dataset_type is {}, not one of {}. Use source: scan with a noise_covariance \
                 store.",
                repr(dataset),
                repr(m4raw)
            )));
        }
        Ok(())
    }
);

rule!(
    CoilCombineTransformCheck,
    "CoilCombineTransform",
    [
        read("method"),
        Opt::any("keys"),
        Opt::any("sensitivity_key"),
        read("channel_groups")
    ],
    |a| {
        let (groups, method) = (a.value("channel_groups")?, a.value("method")?);
        let g = num("channel_groups", groups)?;
        if g < 1.0 {
            return Err(value(format!(
                "channel_groups must be >= 1, got {}.",
                text(groups)
            )));
        }
        if g > 1.0 && !is_text(method, &["rss_image"]) {
            return Err(value(format!(
                "channel_groups={} is implemented for method='rss_image' only, got method={}.",
                text(groups),
                repr(method)
            )));
        }
        Ok(())
    }
);

rule!(
    ScoutAcquisitionTransformCheck,
    "ScoutAcquisitionTransform",
    [read("scout_resolution"), read("domain"), Opt::any("keys")],
    |a| {
        let domain = a.value("domain")?;
        if !is_text(domain, &["kspace", "image"]) {
            return Err(value(format!(
                "domain must be 'kspace' or 'image'; got {}",
                repr(domain)
            )));
        }
        let res = a.value("scout_resolution")?;
        if items("scout_resolution", res)?
            .iter()
            .any(|v| num("scout_resolution", v).map_or(true, |x| x <= 0.0))
        {
            return Err(value(format!(
                "scout_resolution components must be > 0; got {}",
                text(res)
            )));
        }
        Ok(())
    }
);

rule!(
    SVDCoilCompressionOnInputCheck,
    "SVDCoilCompressionOnInput",
    [
        read("num_virtual_coils"),
        read("calibration_lines"),
        read("basis_solver")
    ],
    |a| {
        let solver = a.value("basis_solver")?;
        if !is_text(solver, &Solver::NAMES) {
            return Err(value(format!(
                "basis_solver must be one of {}, got {}.",
                Solver::names(),
                repr(solver)
            )));
        }
        let k = a.value("num_virtual_coils")?;
        if int("num_virtual_coils", k)? < 1 {
            return Err(value(format!(
                "num_virtual_coils must be >= 1, got {}.",
                repr(k)
            )));
        }
        let lines = a.value("calibration_lines")?;
        if !matches!(lines, Meta::None) && int("calibration_lines", lines)? < 1 {
            return Err(value(format!(
                "calibration_lines must be >= 1 or None, got {}.",
                repr(lines)
            )));
        }
        Ok(())
    }
);
