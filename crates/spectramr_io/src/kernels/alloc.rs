//! Allocations an option sizes: the size arithmetic checked and the reservation fallible, so an
//! option asking for more memory than the process can have raises `MemoryError` naming the op,
//! the option and the bytes, where an infallible `vec![..; n]` would abort the process.
//! [`try_vec`] for a buffer the op owns; [`reserve`] ahead of one another owner builds.
//!
//! A request past the machine's RAM plus swap raises before it is reserved: under Linux
//! overcommit a terabyte reservation can succeed and the process is killed when it is touched.
//! Below that, a reservation that succeeds is no promise the pages exist (the OOM killer can
//! still end the process); this stops the aborts, not every out-of-memory.

use super::super::core::error::{Error, Result};

/// The error for `n` elements of `size` bytes that `op`'s `option` asked for.
fn oom(op: &str, option: &str, n: usize, size: usize) -> Error {
    let bytes = n.checked_mul(size).map_or_else(
        || format!("{n} x {size}, more than usize::MAX,"),
        |b| b.to_string(),
    );
    Error::Memory(format!(
        "{op}: {option} asks for {bytes} bytes, which cannot be allocated"
    ))
}

/// RAM plus swap of this machine, read once (`sysinfo`); `usize::MAX` when it cannot be read.
fn machine_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        // SAFETY: an all-zero `sysinfo` is a valid value, and `sysinfo` writes only the struct
        // it is given.
        let (rc, s) = unsafe {
            let mut s: libc::sysinfo = std::mem::zeroed();
            (libc::sysinfo(&mut s), s)
        };
        if rc != 0 {
            return usize::MAX;
        }
        let unit = u128::from(s.mem_unit.max(1));
        let total = (u128::from(s.totalram) + u128::from(s.totalswap)) * unit;
        usize::try_from(total).unwrap_or(usize::MAX)
    })
}

/// `n` elements of `size` bytes, or `MemoryError` when the product overflows `isize` or exceeds
/// the machine's RAM plus swap.
pub fn bytes(n: usize, size: usize, op: &str, option: &str) -> Result<usize> {
    n.checked_mul(size)
        .filter(|&b| b <= isize::MAX as usize && b <= machine_bytes())
        .ok_or_else(|| oom(op, option, n, size))
}

/// The product of `dims`, or `MemoryError` when it overflows.
pub fn elems(dims: &[usize], op: &str, option: &str) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Memory(format!("{op}: {option} sizes {dims:?}, past usize::MAX")))
}

/// `n` copies of `fill`, reserved with `try_reserve_exact`.
pub fn try_vec<T: Clone>(n: usize, fill: T, op: &str, option: &str) -> Result<Vec<T>> {
    bytes(n, size_of::<T>(), op, option)?;
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| oom(op, option, n, size_of::<T>()))?;
    v.resize(n, fill);
    Ok(v)
}

/// Whether `n` elements of `size` bytes can be reserved now, for a buffer a callee allocates
/// infallibly; the reservation is released at once.
pub fn reserve(n: usize, size: usize, op: &str, option: &str) -> Result<()> {
    let b = bytes(n, size, op, option)?;
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(b).map_err(|_| oom(op, option, n, size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_impossible_size_is_a_memory_error_naming_the_op_option_and_bytes() {
        for e in [
            try_vec(1usize << 40, 0f32, "op_a", "n_x").unwrap_err(),
            reserve(1usize << 40, 8, "op_a", "n_x").unwrap_err(),
            bytes(usize::MAX, 2, "op_a", "n_x").unwrap_err(),
            elems(&[1 << 40, 1 << 40], "op_a", "n_x").unwrap_err(),
        ] {
            let Error::Memory(m) = e else { panic!("{e}") };
            assert!(m.starts_with("op_a: n_x "), "{m}");
        }
        let Error::Memory(m) = try_vec(1usize << 40, 0f32, "op", "n").unwrap_err() else {
            unreachable!()
        };
        assert!(m.contains(&(4u64 << 40).to_string()), "{m}");
    }

    /// Each allocation an option sizes in the degrade ops, and the helper call that owns it; a
    /// site rewritten back to an infallible `vec!` or `with_capacity` loses its call and turns red.
    const OPTION_SIZED: [(&str, &str); 7] = [
        ("degrade/sar.rs", "try_vec(etl, 0f32"),
        ("degrade/geowarp.rs", "reserve(modes, 3 * size_of::<f32>()"),
        ("degrade/offres_blur.rs", "reserve_trajectory(sps, spokes)?"),
        (
            "degrade/sense.rs",
            "alloc::elems(&[coils, d, h, w], name, \"n_coils\")",
        ),
        ("degrade/cs.rs", "alloc::try_vec(hp, false"),
        ("backend/cuda/degrade/sense.rs", "fits(ws.ordinal, maps, GF"),
        (
            "backend/cuda/degrade/mod.rs",
            "dev::fits(ws.ordinal, lay.bytes",
        ),
    ];

    /// The sites of `OPTION_SIZED` whose source lacks the owning call.
    fn unowned(read: impl Fn(&str) -> String) -> Vec<&'static str> {
        OPTION_SIZED
            .iter()
            .filter(|(f, call)| !read(f).contains(call))
            .map(|(f, _)| *f)
            .collect()
    }

    #[test]
    fn every_option_sized_allocation_goes_through_the_helper() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let read = |f: &str| std::fs::read_to_string(root.join(f)).unwrap_or_default();
        assert_eq!(unowned(read), Vec::<&str>::new());
        let planted = |f: &str| {
            let s = read(f);
            if f == "degrade/sar.rs" {
                s.replace("try_vec(etl, 0f32", "vec![0f32; etl")
            } else {
                s
            }
        };
        assert_eq!(unowned(planted), vec!["degrade/sar.rs"]);
    }

    #[test]
    fn a_trajectory_past_memory_is_a_memory_error() {
        let e = crate::degrade::offres::reserve_trajectory(1 << 20, 1 << 20).unwrap_err();
        assert!(matches!(e, Error::Memory(ref m) if m.contains("samples_per_spoke x n_spokes")));
    }

    #[test]
    fn a_possible_size_is_filled() {
        assert_eq!(try_vec(3, 7u8, "op", "n").unwrap(), vec![7, 7, 7]);
        assert_eq!(elems(&[2, 3, 4], "op", "n").unwrap(), 24);
        reserve(1024, 8, "op", "n").unwrap();
    }
}
