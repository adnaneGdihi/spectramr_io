//! The aliased voxel sets of SENSE on a `(D, H)` plane (`degradations/catalogue/sense_core.py::
//! alias_plan`; a slice is `D = 1`, `R_z = 1`). The plane is padded to multiples of `(R_z, R_y)`,
//! and with `D' = D_p / R_z`, `H' = H_p / R_y` set `(z0, y0)` holds the rows
//! `(z0 + q D', (y0 + p H' - q H' shift / R_z) mod H_p)`, `p < R_y`, `q < R_z`, in the order `j =
//! p R_z + q` (the CAIPI shift moves the partners of a slice along H). The sets partition the
//! padded plane, so [`scatter`] of one value per member is a bijection onto it. [`gather`] reads a
//! set's members from a row-major `(D H, W)` plane, a row past the plane as the map edge
//! ([`Pad::Replicate`], the coil maps) or as zero ([`Pad::Zero`], the image).

use super::super::core::error::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct AliasPlan {
    plane: [usize; 2],
    rate: [usize; 2],
    sets: [usize; 2],
    /// `H' shift / R_z mod H_p`, the rows slice partner `q` moves by per step.
    skew: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    Replicate,
    Zero,
}

/// One member's row of the unpadded plane: the nearest row, and whether it is the member itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub at: usize,
    pub inside: bool,
}

impl AliasPlan {
    /// The sets of a slice of `h` rows at `R_y = r`.
    pub fn new(h: usize, r: usize) -> Result<Self> {
        if h == 0 || r == 0 {
            return Err(Error::Value(format!(
                "alias sets need H >= 1 and R >= 1, got H = {h}, R = {r}"
            )));
        }
        Self::caipi([1, h], [1, r], 0)
    }

    /// The sets of a `(D, H)` plane at `(R_z, R_y)` with CAIPI shift `shift`.
    pub fn caipi(plane: [usize; 2], rate: [usize; 2], shift: u64) -> Result<Self> {
        if plane.contains(&0) || rate.contains(&0) {
            return Err(Error::Value(format!(
                "alias sets need D, H and the rates >= 1, got (D, H) = {plane:?}, \
                 (R_z, R_y) = {rate:?}"
            )));
        }
        let sets = [0, 1].map(|k| plane[k].div_ceil(rate[k]));
        let (hr, rz) = (sets[1] as u128, rate[0] as u128);
        let turn = hr * u128::from(shift);
        if !turn.is_multiple_of(rz) {
            return Err(Error::Value(format!(
                "CAIPI shift {shift} needs (H / R_y) * shift divisible by R_z; got H/R_y = {hr}, \
                 R_z = {rz}"
            )));
        }
        Ok(Self {
            plane,
            rate,
            sets,
            skew: (turn / rz % (hr * rate[1] as u128)) as usize,
        })
    }

    /// Number of sets, `D' H'`.
    pub fn sets(&self) -> usize {
        self.sets[0] * self.sets[1]
    }

    /// Members per set, `R_y R_z`.
    pub fn size(&self) -> usize {
        self.rate[0] * self.rate[1]
    }

    /// Rows of the unpadded plane, `D H`.
    pub fn rows(&self) -> usize {
        self.plane[0] * self.plane[1]
    }

    /// Member `j` of `set` as `(z, y)` on the padded plane.
    fn place(&self, set: usize, j: usize) -> (usize, usize) {
        let ([dr, hr], [rz, ry]) = (self.sets, self.rate);
        let (z0, y0, p, q) = (set / hr, set % hr, j / rz, j % rz);
        let hp = hr * ry;
        let back = (q as u128 * self.skew as u128 % hp as u128) as usize;
        (z0 + q * dr, (y0 + p * hr + hp - back) % hp)
    }

    /// The padded flat row of member `j` of `set`.
    pub fn member(&self, set: usize, j: usize) -> usize {
        let (z, y) = self.place(set, j);
        z * self.sets[1] * self.rate[1] + y
    }

    /// The rows of `set`'s members, in order.
    pub fn members(&self, set: usize) -> impl Iterator<Item = Row> + '_ {
        let [d, h] = self.plane;
        (0..self.size()).map(move |j| {
            let (z, y) = self.place(set, j);
            Row {
                at: z.min(d - 1) * h + y.min(h - 1),
                inside: z < d && y < h,
            }
        })
    }
}

/// Column `x` of the members at `rows` of `plane` into `out`.
pub fn gather<T: Copy + Default>(
    plane: &[T],
    w: usize,
    rows: &[Row],
    x: usize,
    pad: Pad,
    out: &mut [T],
) {
    for (r, o) in rows.iter().zip(out) {
        *o = if r.inside || pad == Pad::Replicate {
            plane[r.at * w + x]
        } else {
            T::default()
        };
    }
}

/// `vals[j]` to the member at `rows[j]` of column `x`; a member past the plane is dropped.
pub fn scatter<T: Copy>(plane: &mut [T], w: usize, rows: &[Row], x: usize, vals: &[T]) {
    for (r, v) in rows.iter().zip(vals) {
        if r.inside {
            plane[r.at * w + x] = *v;
        }
    }
}
