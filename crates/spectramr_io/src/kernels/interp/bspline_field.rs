//! `RandomElasticDeformation`'s cubic B-spline transform (`itk::BSplineTransform<double, 3, 3>`).
//!
//! [`control_grid`] ports `BSplineTransformInitializer::InitializeTransform` (whose corner points,
//! edge vectors and normalised axes SimpleITK holds in float32; norms are float64) and
//! `BSplineTransform::SetFixedParametersFromTransformDomainInformation`: the domain spans the image
//! corners widened by 1/8 voxel, its origin is the corner nearest the bounding-box minimum, its
//! axes are the image axes most aligned with x, y, z, and the control grid has `mesh + 3` points
//! starting one grid spacing before the domain origin.
//! [`Field::map`] ports `TransformPoint`: the point's continuous index in the control grid, the
//! valid-region test (index in `[1, n - 2)`, an index within 4 ulps of `n - 2` moved to 6 ulps
//! below it), the order-3 weights from `BSplineKernelFunction`, the 64-term weighted sum of the
//! coefficients, then `+ point`. Outside the valid region the point maps to itself. The sum is
//! taken separably (axis 0, then 1, then 2) instead of ITK's 64 products, so it differs from ITK
//! by rounding only; the axis-0/1 partial sums of every axis-2 control index are kept per thread
//! for the last `(ci0, ci1)`, which a scanline along axis 2 repeats, so a voxel there costs 4
//! terms instead of 64. Coefficients are `elastic.py`'s `control_points` array `(nx, ny, nz, 3)`,
//! C-contiguous, physical (LPS) displacements: SimpleITK's `flatten(order="F")` parameters.

use super::super::super::core::error::{Error, Result};
use super::grid::{Grid, Maps, itk_floor};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// A B-spline transform: control grid geometry and its coefficients.
pub struct Field<'a> {
    maps: Maps,
    coef: &'a [f64],
    /// Distinguishes this field's cached partial sums from any other field's.
    id: u64,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// One thread's partial sums: `(field id, ci0 bits, ci1 bits)` and, per axis-2 control index,
/// the axis-0/1 weighted sum of the three coefficient components; and `(field id, ci0 bits)` with,
/// per `(axis-1, axis-2)` control index, the axis-0 sum alone. Both fill on first use (`None` until
/// then), so a voxel that shares neither costs what the direct sum does. The axis-0 level serves
/// a 2-D image, whose scanline along axis 2 is one voxel long but whose rows keep `ci0`.
struct Partial {
    key: Option<(u64, u64, u64)>,
    sums: Vec<Option<[f64; 3]>>,
    key0: Option<(u64, u64)>,
    gen0: u32,
    sums0: Vec<(u32, [f64; 3])>,
}

thread_local! {
    static PARTIAL: RefCell<Partial> = const {
        RefCell::new(Partial { key: None, sums: Vec::new(), key0: None, gen0: 0, sums0: Vec::new() })
    };
}

impl<'a> Field<'a> {
    pub fn new(grid: &Grid, coef: &'a [f64]) -> Result<Self> {
        let n = grid
            .len()
            .ok_or_else(|| Error::Value("control grid size overflows".into()))?;
        if grid.size.iter().any(|&s| s < 4) {
            return Err(Error::Value(format!(
                "control grid {:?} needs at least 4 points per axis",
                grid.size
            )));
        }
        if coef.len() != n * 3 {
            return Err(Error::Value(format!(
                "{} coefficients for a {:?} grid of 3-vectors",
                coef.len(),
                grid.size
            )));
        }
        Ok(Field {
            maps: grid.maps()?,
            coef,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// The transformed point (`BSplineTransform::TransformPoint`).
    #[inline]
    pub fn map(&self, p: [f64; 3]) -> [f64; 3] {
        let mut ci = self.maps.cindex(p);
        if !inside_valid_region(&mut ci, self.maps.size) {
            return p;
        }
        let mut w1 = [[0f64; 4]; 3];
        let mut start = [0usize; 3];
        for j in 0..3 {
            let s = itk_floor(ci[j] + 0.5 - 1.5);
            start[j] = s as usize;
            let mut x = ci[j] - s as f64;
            for w in w1[j].iter_mut() {
                *w = kernel3(x);
                x -= 1.0;
            }
        }
        let [_, ny, nz] = self.maps.size;
        let key = (self.id, ci[0].to_bits(), ci[1].to_bits());
        let key0 = (self.id, ci[0].to_bits());
        let out = PARTIAL.with(|cell| {
            let mut guard = cell.borrow_mut();
            let part = &mut *guard;
            if part.key != Some(key) {
                part.sums.clear();
                part.sums.resize(nz, None);
                part.key = Some(key);
            }
            // A new key0 bumps the generation instead of clearing, so a field whose ci0 changes
            // every voxel pays O(1) per voxel, not a pass over the axis-1/2 control indices.
            if part.key0 != Some(key0) || part.sums0.len() != ny * nz {
                part.gen0 = part.gen0.wrapping_add(1);
                if part.gen0 == 0 || part.sums0.len() != ny * nz {
                    part.sums0.clear();
                    part.sums0.resize(ny * nz, (0, [0.0; 3]));
                    part.gen0 = 1;
                }
                part.key0 = Some(key0);
            }
            let (sums, sums0, gen0) = (&mut part.sums, &mut part.sums0, part.gen0);
            let mut out = [0f64; 3];
            for (c, &wc) in w1[2].iter().enumerate() {
                let z = start[2] + c;
                let pc = *sums[z].get_or_insert_with(|| {
                    let mut pc = [0f64; 3];
                    for (b, &wb) in w1[1].iter().enumerate() {
                        let y = start[1] + b;
                        let slot = &mut sums0[y * nz + z];
                        if slot.0 != gen0 {
                            let mut pb = [0f64; 3];
                            for (a, &wa) in w1[0].iter().enumerate() {
                                let at = (((start[0] + a) * ny + y) * nz + z) * 3;
                                for (v, &k) in pb.iter_mut().zip(&self.coef[at..at + 3]) {
                                    *v += wa * k;
                                }
                            }
                            *slot = (gen0, pb);
                        }
                        let pb = slot.1;
                        for (p, v) in pc.iter_mut().zip(pb) {
                            *p += wb * v;
                        }
                    }
                    pc
                });
                for (o, v) in out.iter_mut().zip(pc) {
                    *o += wc * v;
                }
            }
            out
        });
        [out[0] + p[0], out[1] + p[1], out[2] + p[2]]
    }
}

/// `BSplineKernelFunction<3>::FastEvaluate`.
#[inline]
fn kernel3(u: f64) -> f64 {
    let a = u.abs();
    let s = u * u;
    if a < 1.0 {
        (4.0 - 6.0 * s + 3.0 * s * a) / 6.0
    } else if a < 2.0 {
        (8.0 - 12.0 * a + 6.0 * s - s * a) / 6.0
    } else {
        0.0
    }
}

/// `InsideValidRegion` for order 3, including its nudge of an index at the upper limit.
#[inline]
fn inside_valid_region(ci: &mut [f64; 3], size: [usize; 3]) -> bool {
    for j in 0..3 {
        let max = size[j] as f64 - 0.5 * 2.0 - 1.0;
        if almost_equal(ci[j], max) {
            ci[j] = add_ulp(max, -6);
        } else if ci[j] >= max || ci[j] < 1.0 || ci[j].is_nan() {
            return false;
        }
    }
    true
}

/// ITK's signed-magnitude ulp coordinate of a double.
fn ulp_coord(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    if b < 0 { i64::MIN.wrapping_sub(b) } else { b }
}

/// `Math::FloatAlmostEqual(x, y, 4, 0.1 * eps)`.
fn almost_equal(x: f64, y: f64) -> bool {
    if (x - y).abs() <= 0.1 * f64::EPSILON {
        return true;
    }
    if x.is_sign_negative() != y.is_sign_negative() || x.is_nan() || y.is_nan() {
        return false;
    }
    (ulp_coord(x) - ulp_coord(y)).abs() <= 4
}

/// `Math::FloatAddULP(x, n)`: the integer representation moved by `n`.
fn add_ulp(x: f64, n: i64) -> f64 {
    f64::from_bits((x.to_bits() as i64 + n) as u64)
}

fn norm(v: [f64; 3]) -> f64 {
    let mut s = 0.0;
    for x in v {
        s += x * x;
    }
    s.sqrt()
}

/// The control grid `BSplineTransformInitializer(image, mesh)` builds (spline order 3).
pub fn control_grid(image: &Grid, mesh: [usize; 3]) -> Result<Grid> {
    if mesh.contains(&0) {
        return Err(Error::Value(format!("mesh size {mesh:?} must be positive")));
    }
    let maps = image.maps()?;
    let eps = 0.125;
    let mut corners = [[0f64; 3]; 8];
    for (d, corner) in corners.iter_mut().enumerate() {
        let mut idx = [0f64; 3];
        for (i, v) in idx.iter_mut().enumerate() {
            *v = -0.5 - eps + ((d >> i) & 1) as f64 * (image.size[i] as f64 + 2.0 * eps);
        }
        for (r, cr) in corner.iter_mut().enumerate() {
            let mut s = 0.0;
            for c in 0..3 {
                s += maps.to_point[r][c] * idx[c];
            }
            // SimpleITK's initializer keeps the corners in a float32 point set.
            *cr = ((s + maps.origin[r]) as f32) as f64;
        }
    }
    let mut lo = corners[0];
    for c in &corners[1..] {
        for i in 0..3 {
            lo[i] = lo[i].min(c[i]);
        }
    }
    let mut origin_id = 0;
    let mut best = f64::MAX;
    for (d, c) in corners.iter().enumerate() {
        let mut s = 0.0;
        for i in 0..3 {
            s += (c[i] - lo[i]) * (c[i] - lo[i]);
        }
        if s < best {
            best = s;
            origin_id = d;
        }
    }
    let origin = corners[origin_id];
    let vec_to =
        |id: usize| [0, 1, 2].map(|i| ((corners[id][i] as f32) - (origin[i] as f32)) as f64);
    let mut chosen = [usize::MAX; 3];
    for d in 0..3 {
        let mut min_angle = f64::MAX;
        for i in 0..3 {
            let opp = (1 << i) ^ origin_id;
            let v = vec_to(opp);
            let n = norm(v);
            let cos = (v[d] / n) / norm([0, 1, 2].map(|k| v[k] / n));
            let theta = if cos >= 1.0 {
                0.0
            } else if cos <= -1.0 {
                std::f64::consts::PI
            } else {
                cos.acos()
            };
            if theta < min_angle && !chosen[..d].contains(&opp) {
                chosen[d] = opp;
                min_angle = theta;
            }
        }
    }
    let mut direction = [[0f64; 3]; 3];
    let mut phys = [0f64; 3];
    for d in 0..3 {
        if chosen[d] == usize::MAX {
            return Err(Error::Value(
                "degenerate image geometry for the B-spline domain".into(),
            ));
        }
        let v = vec_to(chosen[d]);
        phys[d] = norm(v);
        for i in 0..3 {
            direction[i][d] = ((v[i] / phys[d]) as f32) as f64;
        }
    }
    let spacing = [0, 1, 2].map(|i| phys[i] / mesh[i] as f64);
    let local = [0, 1, 2].map(|i| -0.5 * spacing[i] * 2.0);
    let mut grid_origin = [0f64; 3];
    for (r, g) in grid_origin.iter_mut().enumerate() {
        let mut s = 0.0;
        for c in 0..3 {
            s += direction[r][c] * local[c];
        }
        *g = s + origin[r];
    }
    Ok(Grid {
        size: mesh.map(|m| m + 3),
        origin: grid_origin,
        spacing,
        direction,
    })
}

#[cfg(test)]
#[path = "tests_bspline_field.rs"]
mod tests_bspline_field;
