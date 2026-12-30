//! The slice grid and its CPU sampling. Acquired pixel `i` is centred at `(i - N/2) d`; the
//! object grid has `oversample` cells per pixel on each axis, cell `j` centred at
//! `(j + 0.5) d/os - (N/2 + 0.5) d`.

use super::Request;
use super::reach::Lines;
use super::shape::Scene;
use super::tissue::N_TISSUE;
use super::values::COLS;
use crate::core::error::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// Object cells `(y, x)`.
    pub cells: (usize, usize),
    /// Cell size in mm `(y, x)`.
    pub step: (f64, f64),
    /// Position of the low edge of cell 0, mm `(y, x)`.
    pub origin: (f64, f64),
    /// Change of the origin and of the step along x from one row to the next, mm; those above are of row 0.
    pub slope: (f64, f64),
    pub z: f64,
}

impl Grid {
    pub fn new(req: &Request, z: f64) -> Self {
        let (ny, nx) = req.matrix;
        let (dy, dx) = (req.fov.0 / ny as f64, req.fov.1 / nx as f64);
        let os = req.oversample;
        Grid {
            cells: (ny * os, nx * os),
            step: (dy / os as f64, dx / os as f64),
            origin: (-((ny / 2) as f64 + 0.5) * dy, -((nx / 2) as f64 + 0.5) * dx),
            slope: (0.0, 0.0),
            z,
        }
    }

    /// The centre of cell `(row, col)` as `(x, y, z)`.
    pub fn centre(&self, row: usize, col: usize) -> [f64; 3] {
        let at = row as f64;
        [
            self.origin.1
                + at * self.slope.0
                + (col as f64 + 0.5) * (self.step.1 + at * self.slope.1),
            self.origin.0 + (row as f64 + 0.5) * self.step.0,
            self.z,
        ]
    }

    pub fn len(&self) -> usize {
        self.cells.0 * self.cells.1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The height of the slice `req` asks for, mm.
/// `far` lets `slice_index` go as far as a volume, for a structure that lies outside the usual five slices.
pub fn slice_z(req: &Request, slice_mm: f64, limit: f64, far: bool) -> Result<f64> {
    if let Some(z) = req.z_mm {
        if !(z.is_finite() && z.abs() <= limit) || req.slice_index != 0 {
            return Err(Error::Value(format!(
                "patient_twin: a volume reaches {limit} mm from the reference slice, got {z} mm"
            )));
        }
        return Ok(z);
    }
    let most = if far { (limit / slice_mm) as i32 } else { 2 };
    if !(-most..=most).contains(&req.slice_index) {
        return Err(Error::Value(format!(
            "patient_twin: slice_index must be in -{most}..={most}, got {}",
            req.slice_index
        )));
    }
    Ok(f64::from(req.slice_index) * slice_mm)
}

/// The maps of one slice: `t1, t2, pd, adc, ppm, lesion` in `maps` (six planes) and `labels`.
pub fn render(
    scene: &Scene,
    table: &[f32],
    grid: &Grid,
    maps: &mut [f32],
    labels: &mut [u8],
) -> Result<()> {
    let n = grid.len();
    if maps.len() != 6 * n || labels.len() != n {
        return Err(Error::Value(format!(
            "patient_twin: maps must hold 6 x {n} values and labels {n}, got {} and {}",
            maps.len(),
            labels.len()
        )));
    }
    let mut lines = Lines::new(scene, grid.z);
    let mut line = scene;
    for (i, label) in labels.iter_mut().enumerate() {
        let (at, across) = (i / grid.cells.1, i % grid.cells.1);
        if across == 0 {
            line = lines.at(grid.centre(at, 0)[1]);
        }
        let (tissue, state) = line.eval(grid.centre(at, across));
        let row = &table[(usize::from(state) * N_TISSUE + usize::from(tissue)) * COLS..][..COLS];
        for (plane, col) in [0, 1, 2, 3, 4, 6].into_iter().enumerate() {
            maps[plane * n + i] = row[col];
        }
        *label = row[5] as u8;
    }
    Ok(())
}
