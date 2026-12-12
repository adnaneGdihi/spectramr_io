//! The `ec-cusolver` measurement build of ESPIRiT's calibration: with `SPECTRAMR_EC_CUSOLVER`
//! set (`syevd64`, `syevd32`, `syevj64`, `syevj32`), ec_calib is replaced by ec_cs_load, one
//! cuSOLVER eigensolve per mat on the caller's stream, and ec_cs_proj. The packed matrices live
//! in the calibration's complex scratch and the eigenvalues in its real scratch; the per-mat
//! `info` words and the solver work area follow the stage's own regions. With
//! `SPECTRAMR_EC_EIG_DUMP=<path>` either path appends each mat's kept eigenvalues to `<path>`
//! (a host sync: never timed).

use super::super::aligned;
use super::Coils;
use crate::backend::cuda::runtime::cusolver::{self, Heev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use std::io::Write;

/// `EC_CALIB_THREADS` of espirit.cu.
const CALIB_THREADS: u32 = 512;

/// The solver `SPECTRAMR_EC_CUSOLVER` names, if any.
pub(super) fn variant() -> Result<Option<Heev>> {
    match std::env::var("SPECTRAMR_EC_CUSOLVER") {
        Ok(s) if !s.is_empty() => Heev::parse(&s).map(Some),
        _ => Ok(None),
    }
}

/// The work-area bound reserved per call: eight complex128 `n x n` matrices (heevd asked for 5.5 at n = 200); a solver asking for
/// more raises with its figure.
fn work_bound(u: usize) -> usize {
    aligned(8 * u * u * 16)
}

/// Bytes after the stage's regions: `info` per mat, then the work area.
pub(super) fn extra_bytes(mats: usize, u: usize) -> usize {
    aligned(mats * 4) + work_bound(u)
}

pub(super) struct Calib {
    pub kind: Heev,
    pub mats: usize,
    pub c: usize,
    pub k: usize,
    pub d: usize,
    pub rel: f64,
}

/// `[gram, r, zs, rs, status, keep, extra]` device pointers.
pub(super) fn calib(co: &Coils, ordinal: i32, cb: &Calib, p: [u64; 7]) -> Result<()> {
    let [gram, r, zs, rs, status, keep, extra] = p;
    let u = cb.k * cb.k * cb.c;
    let (nn, f32) = ((u * u) as u64, u32::from(cb.kind.f32()));
    let (ea, ew) = cb.kind.elem();
    let info = extra;
    let work = extra + aligned(cb.mats * 4) as u64;
    let need = cusolver::work_bytes(&co.l, ordinal, cb.kind, u, zs, rs)?;
    if need > work_bound(u) {
        return Err(Error::Unsupported(format!(
            "cuSOLVER {:?} wants {need} work bytes at n={u}; {} reserved",
            cb.kind,
            work_bound(u)
        )));
    }
    let mut a = [
        Arg::P(gram),
        Arg::P(zs),
        Arg::U(f32),
        Arg::U(u as u32),
        Arg::U(cb.d as u32),
        Arg::P(status),
        Arg::L(nn),
    ];
    co.l.run("ec_cs_load", (cb.mats as u32, 1), 256, &mut a)?;
    let t0 = std::time::Instant::now();
    for m in 0..cb.mats as u64 {
        let am = zs + m * nn * ea as u64;
        let wm = rs + m * (u * ew) as u64;
        cusolver::heev(
            &co.l,
            ordinal,
            cb.kind,
            u,
            am,
            wm,
            (work, need),
            info + 4 * m,
        )?;
    }
    // Host time to enqueue every solve: far below the GPU time if no call waits on the stream.
    if std::env::var_os("SPECTRAMR_EC_CS_HOSTTIME").is_some() {
        eprintln!(
            "ec-cusolver enqueue {:?}: {} mats, {:.3} ms",
            cb.kind,
            cb.mats,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
    let mut a = [
        Arg::P(gram),
        Arg::P(r),
        Arg::P(zs),
        Arg::P(rs),
        Arg::U(f32),
        Arg::U(cb.c as u32),
        Arg::U(cb.k as u32),
        Arg::D(cb.rel),
        Arg::U(cb.d as u32),
        Arg::P(status),
        Arg::P(keep),
        Arg::P(info),
        Arg::L(nn),
        Arg::L(u as u64),
    ];
    co.l.run("ec_cs_proj", (cb.mats as u32, 1), CALIB_THREADS, &mut a)
}

/// Append each mat's kept eigenvalues, largest first, to `SPECTRAMR_EC_EIG_DUMP` as
/// `<path> <C> <mat> <keep> <lam>...` (`path` = `inverse` or the solver).
#[allow(clippy::too_many_arguments)]
pub(super) fn dump(
    co: &Coils,
    kind: Option<Heev>,
    mats: usize,
    c: usize,
    u: usize,
    rs: u64,
    keep: u64,
    stride: usize,
) -> Result<()> {
    let Ok(path) = std::env::var("SPECTRAMR_EC_EIG_DUMP") else {
        return Ok(());
    };
    let mut keeps = vec![0i32; mats];
    co.l.download(keep, &mut keeps)?;
    let mut out = String::new();
    for (m, &kp) in keeps.iter().enumerate() {
        let kp = kp.max(0) as usize;
        let lams: Vec<f64> = match kind {
            None => {
                let mut v = vec![0f64; kp];
                co.l.download(rs + ((m * stride + u * u + 3 * u) * 8) as u64, &mut v)?;
                v
            }
            Some(h) if h.f32() => {
                let mut v = vec![0f32; u];
                co.l.download(rs + (m * u * 4) as u64, &mut v)?;
                v.iter().rev().take(kp).map(|&x| f64::from(x)).collect()
            }
            Some(_) => {
                let mut v = vec![0f64; u];
                co.l.download(rs + (m * u * 8) as u64, &mut v)?;
                v.iter().rev().take(kp).copied().collect()
            }
        };
        let tag = kind.map_or("inverse".to_string(), |h| format!("{h:?}"));
        let vals: Vec<String> = lams.iter().map(|x| format!("{x:e}")).collect();
        out.push_str(&format!("{tag} {c} {m} {kp} {}\n", vals.join(" ")));
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| Error::Runtime(format!("SPECTRAMR_EC_EIG_DUMP {path}: {e}")))?;
    f.write_all(out.as_bytes())
        .map_err(|e| Error::Runtime(format!("SPECTRAMR_EC_EIG_DUMP {path}: {e}")))
}
