//! Each kernel's parameter widths, read once per loaded function, so a launch whose arguments do
//! not match is refused before the driver reads past them. The driver's `cuFuncGetParamInfo`
//! (12.4+) is the source; an older driver falls back to the kernel's signature in its source.

use crate::core::error::{Error, Result};
use cudarc::driver::sys;
use std::sync::atomic::{AtomicU8, Ordering};

/// Where the widths came from: 0 not yet read, 1 the driver, 2 the signature in the source.
static SOURCE: AtomicU8 = AtomicU8::new(0);

/// Which source gave the parameter widths, for the provenance record.
pub fn source() -> &'static str {
    match SOURCE.load(Ordering::Relaxed) {
        1 => "cuFuncGetParamInfo",
        2 => "kernel signature (driver older than 12.4)",
        3 => "module table (HIP)",
        _ => "not read yet",
    }
}

fn driver_has_param_info() -> bool {
    let mut v = 0;
    // SAFETY: writes one int.
    let ok = unsafe { sys::cuDriverGetVersion(&mut v) } == sys::CUresult::CUDA_SUCCESS;
    ok && v >= 12040
}

/// The widths of `n` kernels from a HIP module's table (`rtc::source`): rows of 64 bytes, each a
/// count and that many widths.
#[cfg(feature = "hip")]
pub(crate) fn from_table(table: &[u8], n: usize) -> Vec<Vec<usize>> {
    SOURCE.store(3, Ordering::Relaxed);
    let row = |r: &[u8; 64]| r[1..=usize::from(r[0])].iter().map(|&w| w.into()).collect();
    table.as_chunks::<64>().0.iter().take(n).map(row).collect()
}

/// The byte width of each parameter of `name` (`f` its loaded function, `src` its module source).
pub(super) fn widths(f: sys::CUfunction, name: &str, src: &str) -> Result<Vec<usize>> {
    if driver_has_param_info() {
        let mut out = Vec::new();
        loop {
            let (mut off, mut size) = (0usize, 0usize);
            // SAFETY: `f` is a loaded function; the call writes two integers.
            let r = unsafe { sys::cuFuncGetParamInfo(f, out.len(), &mut off, &mut size) };
            match r {
                sys::CUresult::CUDA_SUCCESS => out.push(size),
                sys::CUresult::CUDA_ERROR_INVALID_VALUE => break,
                e => {
                    return Err(Error::Runtime(format!(
                        "CUDA: cuFuncGetParamInfo {name}: {e:?}"
                    )));
                }
            }
        }
        SOURCE.store(1, Ordering::Relaxed);
        return Ok(out);
    }
    SOURCE.store(2, Ordering::Relaxed);
    parse(name, src)
}

/// The widths from `extern "C" __global__ void name(...)` in `src`.
pub(super) fn parse(name: &str, src: &str) -> Result<Vec<usize>> {
    let missing = || Error::Runtime(format!("CUDA: no signature of kernel {name} in its source"));
    let at = src
        .match_indices("__global__")
        .map(|(i, _)| &src[i..])
        .find(|s| {
            let head = s.split('(').next().unwrap_or("");
            head.split_whitespace().last() == Some(name)
        })
        .ok_or_else(missing)?;
    let open = at.find('(').ok_or_else(missing)?;
    let close = at.find(')').ok_or_else(missing)?;
    let list = at[open + 1..close].trim();
    if list.is_empty() || list == "void" {
        return Ok(vec![]);
    }
    list.split(',').map(|p| width(name, p.trim())).collect()
}

fn width(name: &str, param: &str) -> Result<usize> {
    if param.contains('*') {
        return Ok(8);
    }
    let words: Vec<&str> = param
        .split_whitespace()
        .filter(|w| !matches!(*w, "const" | "volatile" | "__restrict__"))
        .collect();
    let ty = words[..words.len().saturating_sub(1)].join(" ");
    match ty.as_str() {
        "u64" | "i64" | "double" | "size_t" | "long long" | "unsigned long long" | "float2" => {
            Ok(8)
        }
        "u32" | "i32" | "int" | "unsigned" | "unsigned int" | "float" => Ok(4),
        "double2" => Ok(16),
        _ => Err(Error::Runtime(format!(
            "CUDA: kernel {name}: no width known for parameter `{param}`"
        ))),
    }
}

/// `given` (each argument's width) against `want`, naming the kernel on a mismatch.
pub(super) fn check(name: &str, want: &[usize], given: &[usize]) -> Result<()> {
    if want.len() != given.len() {
        return Err(Error::Value(format!(
            "kernel {name} takes {} arguments, the launch passes {}",
            want.len(),
            given.len()
        )));
    }
    match want.iter().zip(given).position(|(w, g)| w != g) {
        Some(i) => Err(Error::Value(format!(
            "kernel {name}: argument {i} is {} bytes, the kernel declares {}",
            given[i], want[i]
        ))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = "extern \"C\" __global__ void k(const float2* x, u32 n, u64 m, float a) {}\n\
                       extern \"C\" __global__ void kk(void) {}";

    #[test]
    fn signatures_parse_to_widths() {
        assert_eq!(parse("k", SRC).unwrap(), vec![8, 4, 8, 4]);
        assert_eq!(parse("kk", SRC).unwrap(), Vec::<usize>::new());
        assert!(parse("absent", SRC).is_err());
    }

    #[test]
    fn a_wrong_count_raises() {
        let e = check("k", &[8, 4, 8, 4], &[8, 4, 8])
            .unwrap_err()
            .to_string();
        assert!(e.contains("takes 4 arguments, the launch passes 3"), "{e}");
    }

    #[test]
    fn a_u32_where_a_pointer_is_declared_raises() {
        let e = check("k", &[8, 4, 8, 4], &[4, 4, 8, 4])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("argument 0 is 4 bytes, the kernel declares 8"),
            "{e}"
        );
    }
}
