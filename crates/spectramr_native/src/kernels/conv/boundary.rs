//! scipy.ndimage boundary modes and `NI_ExtendLine`'s index pattern for each (`ni_support.c`).

/// scipy's boundary modes (`grid-wrap`/`grid-constant` are the same loops as `wrap`/`constant`).
use super::super::super::core::error::{Error, Result};
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Reflect,
    Mirror,
    Nearest,
    Wrap,
    Constant(f64),
}

/// A scipy mode name; an unknown name raises.
pub fn mode_of(name: &str, cval: f64) -> Result<Mode> {
    Ok(match name {
        "reflect" | "grid-mirror" => Mode::Reflect,
        "mirror" => Mode::Mirror,
        "nearest" => Mode::Nearest,
        "wrap" | "grid-wrap" => Mode::Wrap,
        "constant" | "grid-constant" => Mode::Constant(cval),
        _ => {
            return Err(Error::Value(format!(
                "mode {name:?} is not one of ['reflect', 'mirror', 'nearest', 'wrap', 'constant']"
            )));
        }
    })
}

/// Source index of each extended position (`None` = the constant), from `NI_ExtendLine`'s loops.
pub fn extension(n: usize, before: usize, after: usize, mode: Mode) -> Vec<Option<usize>> {
    let total = before + n + after;
    let mut b: Vec<Option<usize>> = vec![None; total];
    for i in 0..n {
        b[before + i] = Some(i);
    }
    let (first, last) = (before as isize, (before + n) as isize);
    let mode = if n == 1 && mode == Mode::Mirror {
        Mode::Nearest
    } else {
        mode
    };
    let (mut sb, mut sa) = (before, after);
    let copy =
        |b: &mut Vec<Option<usize>>, dst: isize, src: isize| b[dst as usize] = b[src as usize];
    match mode {
        Mode::Constant(_) => {}
        Mode::Nearest => {
            for d in 0..first {
                copy(&mut b, d, first);
            }
            for d in last..total as isize {
                copy(&mut b, d, last - 1);
            }
        }
        Mode::Wrap => {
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
        Mode::Reflect | Mode::Mirror => {
            let k = if mode == Mode::Reflect { 0 } else { 1 };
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
