//! scipy.ndimage boundary modes and `NI_ExtendLine`'s index pattern for each (`ni_support.c`).

/// scipy's boundary modes (`grid-wrap`/`grid-constant` are the same loops as `wrap`/`constant`).
use super::super::super::core::error::{Error, Result};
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

/// Source index of each extended position (`None` = the constant), from `NI_ExtendLine`'s loops.
pub fn extension(n: usize, before: usize, after: usize, mode: ExtendMode) -> Vec<Option<usize>> {
    let total = before + n + after;
    let mut b: Vec<Option<usize>> = vec![None; total];
    for i in 0..n {
        b[before + i] = Some(i);
    }
    let (first, last) = (before as isize, (before + n) as isize);
    let mode = if n == 1 && mode == ExtendMode::Mirror {
        ExtendMode::Nearest
    } else {
        mode
    };
    let (mut sb, mut sa) = (before, after);
    let copy =
        |b: &mut Vec<Option<usize>>, dst: isize, src: isize| b[dst as usize] = b[src as usize];
    match mode {
        ExtendMode::Constant(_) => {}
        ExtendMode::Nearest => {
            for d in 0..first {
                copy(&mut b, d, first);
            }
            for d in last..total as isize {
                copy(&mut b, d, last - 1);
            }
        }
        ExtendMode::Wrap => {
            let (mut s, mut d) = (last - 1, first - 1);
            while sb > 0 {
                copy(&mut b, d, s);
                d -= 1;
                s -= 1;
                sb -= 1;
            }
            let (mut s, mut d) = (first, last);
            while sa > 0 {
                copy(&mut b, d, s);
                d += 1;
                s += 1;
                sa -= 1;
            }
        }
        ExtendMode::Reflect | ExtendMode::Mirror => {
            let k = if mode == ExtendMode::Reflect { 0 } else { 1 };
            let (mut s, mut d) = (first + k, first - 1);
            while sb > 0 && s < last {
                copy(&mut b, d, s);
                d -= 1;
                s += 1;
                sb -= 1;
            }
            let mut s = last - 1 - k;
            while sb > 0 {
                copy(&mut b, d, s);
                d -= 1;
                s -= 1;
                sb -= 1;
            }
            let (mut s, mut d) = (last - 1 - k, last);
            while sa > 0 && s >= first {
                copy(&mut b, d, s);
                d += 1;
                s -= 1;
                sa -= 1;
            }
            let mut s = first + k;
            while sa > 0 {
                copy(&mut b, d, s);
                d += 1;
                s += 1;
                sa -= 1;
            }
        }
    }
    b
}
