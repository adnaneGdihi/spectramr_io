//! `KeptMeasurementCheck` (`project::kept`): the host-held checks (presence, the log-scaled flag,
//! the coil and grid shapes, the calibration tag) run here on each item's description in the
//! host's order; the one tensor check, that the mask acquired the whole calibration window,
//! runs on the device and comes back as a status code. Nothing is written.

use super::super::super::core::dtype::DType::{C64, C128, F32, F64, I16, I32, I64, U8, U16};
use super::super::super::core::error::{Error, Result};
use super::super::project::coils::MAPS;
use super::super::project::kept;
use super::{Call, Plan, batch, has, input, meta};

const Y: &str = "measured_kspace";
const GRID: &str = "measurement_grid";
/// A failing item's code; its aux slots hold the window's line count and the kept percent.
pub const SHORT: i32 = 1;

pub fn describe(call: &Call) -> Result<Plan> {
    let b = batch(call)?;
    let mut tables = Vec::with_capacity(8 * b);
    let mut grid = None;
    for k in 0..b {
        let absent: Vec<&str> = [Y, "mask", MAPS]
            .into_iter()
            .filter(|n| !has(call, n))
            .collect();
        kept::lacks(absent, meta(call, k, GRID).is_some() || has(call, GRID))?;
        let flag = meta(call, k, "kspace_log_scaled");
        if flag.is_none() && has(call, "kspace_log_scaled") {
            return Err(Error::Unsupported(
                "KeptMeasurementCheck reads kspace_log_scaled as a host flag, not a tensor".into(),
            ));
        }
        if kept::meta_truthy(flag, "kspace_log_scaled")? {
            return Err(kept::log_scaled());
        }
        let (y, mask, maps) = (input(call, Y)?, input(call, "mask")?, input(call, MAPS)?);
        let g = kept::meta_grid(meta(call, k, GRID))?;
        kept::on_grid(
            (&y.shape[1..], y.dtype),
            &mask.shape[1..],
            (&maps.shape[1..], maps.dtype),
            &g,
        )?;
        let acs = kept::calibration_acs(&kept::calibration_tag(meta(
            call,
            k,
            "coil_maps_calibration",
        ))?)?;
        let legal = [F32, F64, U8, I16, U16, I32, I64, C64, C128].contains(&mask.dtype);
        if acs > 0 && !legal {
            return Err(Error::Type(format!(
                "data.coils.keep_measurement: a {} mask",
                mask.dtype.name()
            )));
        }
        if acs > 0 && mask.shape.len() != 5 {
            return Err(Error::Unsupported(format!(
                "KeptMeasurementCheck reads a (B, C, H, W, D) mask, not {:?}",
                mask.shape
            )));
        }
        grid = Some(g);
        tables.extend_from_slice(&acs.max(0).to_le_bytes());
    }
    let g = grid.ok_or_else(|| Error::Value("KeptMeasurementCheck: no items".into()))?;
    Ok(Plan {
        reads: vec!["mask".into()],
        tables,
        status: true,
        params: vec![g[0] as f64, g[1] as f64],
        ..Plan::default()
    })
}

pub const REASONS: super::Reasons = &[(
    SHORT,
    SHORT,
    "the centred calibration window keeps less of the mask than the host requires",
)];

/// The host's text from the item's aux slots `[acs, percent]`.
pub fn message(_code: i32, m: &super::MsgCtx) -> String {
    let (aux, file_id) = (m.aux, m.file_id);
    let e = kept::short(aux[0] as i64, (aux[1] as i64).to_string());
    format!("{file_id}: {e}")
}
