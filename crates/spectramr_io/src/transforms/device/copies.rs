//! Strided copies between batch tensors, the shared form of every Subject stage that only
//! re-indexes, relabels, concatenates or widens (`heads`): a copy reads input `src` at
//! `so + sum c_a ss_a (+ tab[c_0])` and writes output `dst` at `dof + sum c_a ds_a` over the
//! box `n`, in units of one element (a complex value is two real units). `tab`, when set, is an
//! offset into the plan's `int64` table holding one extra source offset per coordinate of
//! axis 0 (a per-item pick, such as a drawn channel). A cast converts each unit exactly as the
//! host's `as`/`cast_real` (round to nearest even); a raw copy moves bytes.
//!
//! The copies travel in `Plan::params` (`encode`/`decode`), so a backend needs no other format.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};

/// How one unit is moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A byte copy of units of this many bytes (1, 2, 4, 8 or 16).
    Raw(usize),
    /// A real conversion between two of float16, float32 and float64 (to float16 as `F16::from_f32`,
    /// a float64 through float32 as torch casts).
    Cast(DType, DType),
}

impl Kind {
    fn code(self) -> f64 {
        match self {
            Kind::Raw(n) => n as f64,
            Kind::Cast(DType::F16, DType::F32) => 101.0,
            Kind::Cast(DType::F16, DType::F64) => 102.0,
            Kind::Cast(DType::F32, DType::F64) => 103.0,
            Kind::Cast(DType::F64, DType::F32) => 104.0,
            Kind::Cast(DType::F32, DType::F16) => 105.0,
            Kind::Cast(DType::F64, DType::F16) => 106.0,
            Kind::Cast(..) => -1.0,
        }
    }

    fn of(code: f64) -> Result<Self> {
        Ok(match code as i64 {
            n @ (1 | 2 | 4 | 8 | 16) => Kind::Raw(n as usize),
            101 => Kind::Cast(DType::F16, DType::F32),
            102 => Kind::Cast(DType::F16, DType::F64),
            103 => Kind::Cast(DType::F32, DType::F64),
            104 => Kind::Cast(DType::F64, DType::F32),
            105 => Kind::Cast(DType::F32, DType::F16),
            106 => Kind::Cast(DType::F64, DType::F16),
            c => return Err(Error::Value(format!("copy kind code {c}"))),
        })
    }

    /// The kernel tag the backend launches.
    pub fn tag(self) -> &'static str {
        match self {
            Kind::Raw(1) => "b1",
            Kind::Raw(2) => "b2",
            Kind::Raw(4) => "b4",
            Kind::Raw(8) => "b8",
            Kind::Raw(_) => "b16",
            Kind::Cast(DType::F16, DType::F32) => "h_f",
            Kind::Cast(DType::F16, DType::F64) => "h_d",
            Kind::Cast(DType::F32, DType::F64) => "f_d",
            Kind::Cast(DType::F32, DType::F16) => "f_h",
            Kind::Cast(DType::F64, DType::F16) => "d_h",
            Kind::Cast(..) => "d_f",
        }
    }
}

/// One strided copy; see the module doc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copy {
    pub src: usize,
    pub dst: usize,
    pub kind: Kind,
    pub n: Vec<usize>,
    pub ss: Vec<i64>,
    pub ds: Vec<i64>,
    pub so: i64,
    pub dof: i64,
    pub tab: Option<usize>,
}

/// The kind and the units-per-element factor of moving `from` into `to` (torch's exact widening
/// and the plan's float casts; complex moves as its two real parts).
pub fn kind(from: DType, to: DType) -> Result<(Kind, usize)> {
    use DType::*;
    let real = |d: DType| match d {
        C64 => Some(F32),
        C128 => Some(F64),
        _ => None,
    };
    if from == to {
        return Ok(match real(from) {
            Some(r) => (Kind::Raw(r.size()), 2),
            None => (Kind::Raw(from.size()), 1),
        });
    }
    let (f, t, k) = match (real(from), real(to)) {
        (Some(a), Some(b)) => (a, b, 2),
        (Some(a), None) if matches!(to, F32 | F64) => (a, to, 2),
        (None, None) => (from, to, 1),
        _ => (from, from, 0),
    };
    match (f, t) {
        (F16, F32) | (F16, F64) | (F32, F64) | (F64, F32) | (F32, F16) | (F64, F16) if k > 0 => {
            Ok((Kind::Cast(f, t), k))
        }
        (a, b) if a == b && k == 2 => Ok((Kind::Raw(a.size()), 2)),
        _ => Err(Error::Unsupported(format!(
            "a device copy of {} into {}",
            from.name(),
            to.name()
        ))),
    }
}

/// Row-major strides of `shape`, in elements.
pub fn strides(shape: &[usize]) -> Vec<i64> {
    let mut s = vec![1i64; shape.len()];
    for a in (0..shape.len().saturating_sub(1)).rev() {
        s[a] = s[a + 1] * shape[a + 1] as i64;
    }
    s
}

/// The copies as `params`: a count, then per copy `src, dst, kind, rank, so, dof, tab, n.., ss..,
/// ds..` (`tab = -1` for none).
pub fn encode(copies: &[Copy]) -> Vec<f64> {
    let mut p = vec![copies.len() as f64];
    for c in copies {
        let tab = c.tab.map_or(-1.0, |t| t as f64);
        p.extend([c.src as f64, c.dst as f64, c.kind.code(), c.n.len() as f64]);
        p.extend([c.so as f64, c.dof as f64, tab]);
        p.extend(c.n.iter().map(|&v| v as f64));
        p.extend(c.ss.iter().map(|&v| v as f64));
        p.extend(c.ds.iter().map(|&v| v as f64));
    }
    p
}

/// The copies `encode` wrote at the start of `p`, and the rest of `p`.
pub fn decode(p: &[f64]) -> Result<(Vec<Copy>, &[f64])> {
    let bad = || Error::Value("a malformed copy list".into());
    let count = *p.first().ok_or_else(bad)? as usize;
    let mut at = 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let head = p.get(at..at + 7).ok_or_else(bad)?;
        let r = head[3] as usize;
        let body = p.get(at + 7..at + 7 + 3 * r).ok_or_else(bad)?;
        out.push(Copy {
            src: head[0] as usize,
            dst: head[1] as usize,
            kind: Kind::of(head[2])?,
            so: head[4] as i64,
            dof: head[5] as i64,
            tab: (head[6] >= 0.0).then_some(head[6] as usize),
            n: body[..r].iter().map(|&v| v as usize).collect(),
            ss: body[r..2 * r].iter().map(|&v| v as i64).collect(),
            ds: body[2 * r..].iter().map(|&v| v as i64).collect(),
        });
        at += 7 + 3 * r;
    }
    Ok((out, &p[at..]))
}

/// The copy of `c` in canonical form: size-1 axes gone, axes ordered by destination stride,
/// adjacent axes merged where both sides are contiguous across them, padded at the front to
/// exactly 6 axes. A tabled copy keeps axis 0 (the item axis) unmerged and first.
pub fn canonical(c: &Copy) -> Result<([u32; 6], [i64; 6], [i64; 6])> {
    let mut ax: Vec<(usize, i64, i64, bool)> = (0..c.n.len())
        .filter(|&a| c.n[a] != 1 || (a == 0 && c.tab.is_some()))
        .map(|a| (c.n[a], c.ss[a], c.ds[a], a == 0 && c.tab.is_some()))
        .collect();
    ax.sort_by_key(|&(_, _, d, item)| (!item, std::cmp::Reverse(d)));
    let mut m: Vec<(usize, i64, i64, bool)> = Vec::new();
    for a in ax {
        match m.last_mut() {
            Some(l) if !l.3 && !a.3 && l.1 == a.1 * a.0 as i64 && l.2 == a.2 * a.0 as i64 => {
                *l = (l.0 * a.0, a.1, a.2, false);
            }
            _ => m.push(a),
        }
    }
    if m.len() > 6 {
        return Err(Error::Unsupported(format!(
            "a device copy over {} independent axes (6 at most)",
            m.len()
        )));
    }
    let (mut n, mut ss, mut ds) = ([1u32; 6], [0i64; 6], [0i64; 6]);
    // The kernel indexes the table by slot 0, so a tabled copy pads after its item axis.
    let item = usize::from(c.tab.is_some());
    let off = 6 - m.len();
    for (i, (len, s, d, _)) in m.into_iter().enumerate() {
        let at = if i < item { i } else { off + i };
        n[at] = u32::try_from(len)
            .map_err(|_| Error::Unsupported(format!("a copy axis of {len} units")))?;
        (ss[at], ds[at]) = (s, d);
    }
    Ok((n, ss, ds))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_canonicalises() {
        let c = Copy {
            src: 1,
            dst: 0,
            kind: Kind::Raw(4),
            n: vec![2, 1, 3, 4],
            ss: strides(&[2, 1, 3, 4]),
            ds: strides(&[2, 1, 3, 4]),
            so: 5,
            dof: 0,
            tab: None,
        };
        let enc = encode(std::slice::from_ref(&c));
        let (d, rest) = decode(&enc).unwrap();
        assert_eq!((d, rest.len()), (vec![c.clone()], 0));
        let (n, ss, ds) = canonical(&c).unwrap();
        assert_eq!((n, ss[5], ds[5]), ([1, 1, 1, 1, 1, 24], 1, 1));
    }

    #[test]
    fn a_tabled_copy_keeps_its_item_axis_in_slot_zero() {
        let c = Copy {
            src: 1,
            dst: 0,
            kind: Kind::Raw(4),
            n: vec![2, 6, 5],
            ss: vec![0, 5, 1],
            ds: vec![30, 5, 1],
            so: 0,
            dof: 0,
            tab: Some(0),
        };
        let (n, ss, ds) = canonical(&c).unwrap();
        assert_eq!(
            (n, ss, ds),
            ([2, 1, 1, 1, 1, 30], [0, 0, 0, 0, 0, 1], [30, 0, 0, 0, 0, 1])
        );
    }

    #[test]
    fn kinds_follow_widening() {
        assert_eq!(
            kind(DType::C64, DType::C128).unwrap(),
            (Kind::Cast(DType::F32, DType::F64), 2)
        );
        assert_eq!(kind(DType::C64, DType::F32).unwrap(), (Kind::Raw(4), 2));
        assert!(kind(DType::I32, DType::F32).is_err());
    }
}
