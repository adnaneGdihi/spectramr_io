//! `ImageNormalizationTransform` on the device: a z-score under `zero_std: "refuse"` reports a
//! constant item in its status, where the host raises; every other option set checks no data.
//! The output's dtype follows the options (`ImageNormalization::output_dtype`): a complex image
//! under z-score or min-max comes back real.

use super::{Call, Plan};
use crate::core::error::Result;
use crate::transforms::project::normalize::{ImageNormalization, constant_image};

pub use super::znorm::{CONSTANT, REASONS};

pub fn describe(call: &Call) -> Result<Plan> {
    let mut plan = super::single(call)?;
    let dtype = super::input(call, call.image)?.dtype;
    for item in call.items {
        let stage = super::build::<ImageNormalization>(item.clone())?;
        plan.status |= stage.refuses_constant();
        plan.outputs[0].dtype = stage.output_dtype(dtype)?;
    }
    Ok(plan)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    match code {
        CONSTANT => format!("{}: {}", m.file_id, constant_image(m.image)),
        c => format!("{}: ImageNormalizationTransform status {c}", m.file_id),
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::core::dtype::DType;
    use super::super::super::super::core::meta::Meta;
    use super::super::{describe, tests};

    #[test]
    fn the_output_dtype_follows_the_options() {
        let text = |v: &str| Meta::Str(v.into());
        let of = |strategy: &str, clamp: bool, dtype: DType| {
            let item = [
                ("strategy", text(strategy)),
                ("eps", Meta::Float(1e-8)),
                ("out_range", Meta::List(vec![Meta::Int(0), Meta::Int(1)])),
                ("percentile", Meta::Float(0.9)),
                ("clamp", Meta::Bool(clamp)),
                ("min_scale", Meta::Float(1e-6)),
                ("source", text("test")),
                ("zero_std", text("refuse")),
                ("magnitude", text("abs")),
            ];
            let item = item.map(|(k, v)| (k.to_string(), v)).to_vec();
            let x = [("input".to_string(), tests::t(&[1, 2, 4, 3], dtype))];
            describe(&tests::call(
                "ImageNormalizationTransform",
                &x,
                &[item],
                &[],
            ))
            .map(|p| (p.unwrap().outputs[0].dtype, dtype))
        };
        for (strategy, out) in [
            ("none", DType::C64),
            ("percentile", DType::C64),
            ("zscore", DType::F32),
            ("minmax", DType::F32),
        ] {
            assert_eq!(
                of(strategy, false, DType::C64).unwrap().0,
                out,
                "{strategy}"
            );
            assert_eq!(of(strategy, false, DType::F32).unwrap().0, DType::F32);
        }
        assert!(of("percentile", true, DType::F32).is_ok());
        let e = of("percentile", true, DType::C64).unwrap_err().to_string();
        assert!(
            e.contains("clamp is not supported for complex types"),
            "{e}"
        );
    }
}
