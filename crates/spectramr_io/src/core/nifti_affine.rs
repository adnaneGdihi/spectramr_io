//! nibabel's slope/intercept rules, zooms and `get_best_affine` for a parsed NIfTI header. The
//! affine is the sform when its code is set, else the qform (`fillpositive` + `quat2mat` in
//! nibabel's operation order, so bit-identical), else the Analyze base affine (x flipped, origin
//! at the volume centre).

use super::nifti::{Header, Result, fmt_err};
use super::nifti_x87::F80;

impl Header {
    /// nibabel's effective `(slope, inter)`: a zero or non-finite slope means unscaled, and a
    /// valid slope with a non-finite intercept is an error (`HeaderDataError` in nibabel).
    pub fn scaling(&self) -> Result<Option<(f64, f64)>> {
        let (s, i) = (self.scl_slope, self.scl_inter);
        if s == 0.0 || !s.is_finite() {
            return Ok(None);
        }
        if !i.is_finite() {
            return fmt_err(format!("valid scl_slope {s} but invalid scl_inter {i}"));
        }
        Ok(if s == 1.0 && i == 0.0 {
            None
        } else {
            Some((s, i))
        })
    }

    pub fn spacing(&self) -> Vec<f64> {
        self.pixdim[1..=self.dims.len()].to_vec()
    }

    /// `get_best_affine`: sform when its code is set, else qform, else the base affine.
    pub fn affine(&self) -> Result<[[f64; 4]; 4]> {
        let mut a = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0; 4],
            [0.0; 4],
            [0.0, 0.0, 0.0, 1.0],
        ];
        if self.sform_code != 0 {
            a[..3].copy_from_slice(&self.srow);
        } else if self.qform_code != 0 {
            let r = quat_to_rotation(self.quatern, self.version)?;
            let mut vox = [self.pixdim[1], self.pixdim[2], self.pixdim[3]];
            vox[2] *= self.pixdim[0];
            for i in 0..3 {
                for j in 0..3 {
                    // nibabel forms `dot(R, diag(vox))`, whose sum starts at +0: `-0 + 0 = +0`.
                    let scaled = r[i][j].mul(F80::from_f64(vox[j]));
                    a[i][j] = scaled.add(F80::from_f64(0.0)).to_f64();
                }
                a[i][3] = self.qoffset[i];
            }
        } else {
            // shape_zoom_affine(shape[:3], zooms[:3], x_flip=True), padded with 1 below 3-D.
            for i in 0..3 {
                let (n, z) = match self.dims.get(i) {
                    Some(&n) => (n as f64, self.pixdim[i + 1]),
                    None => (1.0, 1.0),
                };
                let z = if i == 0 { -z } else { z };
                a[i][i] = z;
                a[i][3] = -((n - 1.0) / 2.0) * z;
            }
        }
        Ok(a)
    }
}

/// nibabel's `fillpositive` then `quat2mat`, in np.longdouble and in nibabel's operation order.
pub fn quat_to_rotation(bcd: [f64; 3], version: u8) -> Result<[[F80; 3]; 3]> {
    let thresh = 3.0
        * if version == 1 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
    let [x, y, z] = bcd.map(F80::from_f64);
    let (zero, one) = (F80::from_f64(0.0), F80::from_f64(1.0));
    let w2 = one.sub(zero.add(x.mul(x)).add(y.mul(y)).add(z.mul(z)));
    let w2_64 = w2.to_f64();
    let w = if w2_64.abs() < thresh {
        zero
    } else if w2_64 < 0.0 {
        return fmt_err(format!(
            "qform quaternion has |(b,c,d)| > 1 (w2 = {w2_64:e})"
        ));
    } else {
        w2.sqrt()
    };
    let nq = w.mul(w).add(x.mul(x)).add(y.mul(y)).add(z.mul(z));
    if nq.to_f64() < f64::EPSILON {
        return Ok([[one, zero, zero], [zero, one, zero], [zero, zero, one]]);
    }
    let s = F80::from_f64(2.0).div(nq);
    let (xs, ys, zs) = (x.mul(s), y.mul(s), z.mul(s));
    let (wx, wy, wz) = (w.mul(xs), w.mul(ys), w.mul(zs));
    let (xx, xy, xz) = (x.mul(xs), x.mul(ys), x.mul(zs));
    let (yy, yz, zz) = (y.mul(ys), y.mul(zs), z.mul(zs));
    Ok([
        [one.sub(yy.add(zz)), xy.sub(wz), xz.add(wy)],
        [xy.add(wz), one.sub(xx.add(zz)), yz.sub(wx)],
        [xz.sub(wy), yz.add(wx), one.sub(xx.add(yy))],
    ])
}
