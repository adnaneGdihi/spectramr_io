//! Which ISMRMRD acquisitions are imaging (flags are 1-based: `1 << (flag - 1)`, verified against
//! upstream ismrmrd.h and ismrmrd-python 1.15 `constants.py` / `flags.py`), the per-row checks
//! of a kept acquisition, and the rectangularity rule for stacking them.

use super::error::{Error, Result};
use super::ismrmrd_head::Acq;

/// Non-imaging categories a caller may `include`, and their 1-based flag numbers.
pub const CATEGORIES: [(&str, u32); 10] = [
    ("noise", 19),
    ("calibration", 20),
    ("navigation", 23),
    ("phasecorr", 24),
    ("hpfeedback", 26),
    ("dummyscan", 27),
    ("rtfeedback", 28),
    ("surfacecoilcorrection", 29),
    ("phase_stabilization_reference", 30),
    ("phase_stabilization", 31),
];
const CAL_AND_IMAGING: u32 = 21;
pub(super) const REVERSE: u32 = 22;
const COMPRESSION: [u32; 4] = [53, 54, 55, 56];

pub(super) const fn bit(flag: u32) -> u64 {
    1u64 << (flag - 1)
}

/// The exclusion mask left after `include`: unknown names raise.
pub fn exclusion(include: &[String]) -> Result<u64> {
    let mut mask = CATEGORIES.iter().fold(0, |m, (_, f)| m | bit(*f));
    for name in include {
        let (_, f) = CATEGORIES.iter().find(|(n, _)| n == name).ok_or_else(|| {
            let names: Vec<_> = CATEGORIES.iter().map(|(n, _)| *n).collect();
            Error::Value(format!(
                "unknown ISMRMRD include {name:?}; known: {names:?}"
            ))
        })?;
        mask &= !bit(*f);
    }
    Ok(mask)
}

pub fn is_kept(flags: u64, excluded: u64) -> bool {
    let mut hit = flags & excluded;
    if flags & bit(CAL_AND_IMAGING) != 0 {
        hit &= !bit(20);
    }
    hit == 0
}

fn compression(flags: u64) -> Option<u32> {
    COMPRESSION.into_iter().find(|&f| flags & bit(f) != 0)
}

/// A readout whose samples are not in k-space order as stored.
pub fn is_reversed_or_compressed(flags: u64) -> bool {
    flags & bit(REVERSE) != 0 || compression(flags).is_some()
}

/// An all-zero channel mask means "channels `0..active`": ismrmrd-python's
/// `Acquisition.from_array` and several converters never set the mask, and the reference
/// library reads such files.
pub fn fill_unset_mask(a: &mut Acq) {
    if a.mask.iter().all(|&w| w == 0) {
        for c in 0..usize::from(a.active).min(64 * a.mask.len()) {
            a.mask[c / 64] |= 1 << (c % 64);
        }
    }
}

pub fn check(a: &Acq, path: &str) -> Result<()> {
    let row = a.row;
    let err = |m: String| Err(Error::Value(format!("{path}: acquisition {row}: {m}")));
    if let Some(f) = compression(a.flags) {
        return Err(Error::Unsupported(format!(
            "acquisition {row} carries ACQ_COMPRESSION flag {f}"
        )));
    }
    let pop: u32 = a.mask.iter().map(|w| w.count_ones()).sum();
    if a.active == 0 || pop != u32::from(a.active) {
        return err(format!(
            "active_channels {} but the channel mask sets {pop} channels",
            a.active
        ));
    }
    if u32::from(a.pre) + u32::from(a.post) > u32::from(a.ns) {
        return err(format!(
            "discard {}+{} exceeds {} samples",
            a.pre, a.post, a.ns
        ));
    }
    let data = 2 * u64::from(a.ns) * u64::from(a.active);
    let traj = u64::from(a.ns) * u64::from(a.td);
    if u64::from(a.data.count) != data || u64::from(a.traj.count) != traj {
        return err(format!(
            "stored data/traj lengths {}/{} differ from the header's {data}/{traj}",
            a.data.count, a.traj.count
        ));
    }
    Ok(())
}

pub fn ragged(kept: &[Acq]) -> Result<(usize, usize, usize, u16)> {
    let key = |a: &Acq| (a.mask, a.ns - a.pre - a.post, a.td, a.esr);
    let first = key(&kept[0]);
    if let Some(a) = kept.iter().find(|a| key(a) != first) {
        return Err(Error::Unsupported(format!(
            "ragged ismrmrd acquisitions: row {} has (channels, samples after discard, traj dims, \
             encoding) = ({}, {}, {}, {}) against ({}, {}, {}, {}) of row {}",
            a.row,
            a.active,
            key(a).1,
            a.td,
            a.esr,
            kept[0].active,
            first.1,
            first.2,
            first.3,
            kept[0].row
        )));
    }
    Ok((
        usize::from(kept[0].active),
        usize::from(first.1),
        usize::from(first.2),
        first.3,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_is_imaging_only_with_flag_21() {
        let ex = exclusion(&[]).unwrap();
        assert!(is_kept(0, ex));
        assert!(is_kept(bit(REVERSE), ex));
        assert!(!is_kept(bit(20), ex));
        assert!(is_kept(bit(20) | bit(CAL_AND_IMAGING), ex));
        assert!(!is_kept(bit(20) | bit(CAL_AND_IMAGING) | bit(19), ex));
        for (_, f) in CATEGORIES {
            assert!(!is_kept(bit(f), ex), "flag {f}");
        }
        assert_eq!(bit(1), 1);
        assert_eq!(bit(64), 1 << 63);
    }

    #[test]
    fn include_keeps_a_category_and_unknown_names_raise() {
        let ex = exclusion(&["noise".into()]).unwrap();
        assert!(is_kept(bit(19), ex));
        assert!(!is_kept(bit(20), ex));
        assert!(exclusion(&["imaging".into()]).is_err());
    }
}
