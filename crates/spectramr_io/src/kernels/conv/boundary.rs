//! scipy.ndimage boundary modes and `NI_ExtendLine`'s index pattern for each (`ni_support.c`).

use super::super::super::core::error::{Error, Result};
use super::super::math::gather::FILL;
use super::super::math::pad::{PadMode, source_index};

/// scipy's boundary modes (`grid-wrap`/`grid-constant` are the same loops as `wrap`/`constant`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExtendMode {
    Reflect,
    Mirror,
    Nearest,
    Wrap,
    Constant(f64),
}

/// A scipy mode name; an unknown name raises.
pub fn mode_of(name: &str, cval: f64) -> Result<ExtendMode> {
    Ok(match name {
        "reflect" | "grid-mirror" => ExtendMode::Reflect,
        "mirror" => ExtendMode::Mirror,
        "nearest" => ExtendMode::Nearest,
        "wrap" | "grid-wrap" => ExtendMode::Wrap,
        "constant" | "grid-constant" => ExtendMode::Constant(cval),
        _ => {
            return Err(Error::Value(format!(
                "mode {name:?} is not one of ['reflect', 'mirror', 'nearest', 'wrap', 'constant']"
            )));
        }
    })
}

/// Source index of each extended position (`None` = the constant): scipy's `NI_ExtendLine` is
/// numpy's padding rule under a name map (`reflect` = numpy `symmetric`, `mirror` = numpy
/// `reflect`, `nearest` = numpy `edge`), pinned by `kernels/tests_boundary.rs`.
pub fn extension(n: usize, before: usize, after: usize, mode: ExtendMode) -> Vec<Option<usize>> {
    let numpy = match mode {
        ExtendMode::Reflect => PadMode::Symmetric,
        ExtendMode::Mirror => PadMode::Reflect,
        ExtendMode::Nearest => PadMode::Edge,
        ExtendMode::Wrap => PadMode::Wrap,
        ExtendMode::Constant(_) => PadMode::Constant,
    };
    (0..(before + n + after) as isize)
        .map(|i| {
            let j = i - before as isize;
            let v = if n == 0 {
                FILL
            } else {
                source_index(j, n, numpy)
            };
            (v != FILL).then_some(v as usize)
        })
        .collect()
}
