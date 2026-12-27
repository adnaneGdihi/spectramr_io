//! What one mask's GRAPPA kernels need, and their application to the unsampled points.

use super::calib::{Calib, Ops, Systems, Uploaded, upload};
use super::geometry::{Geometry, Pattern};
use super::grappa::offsets;
use super::noise::systems;
use crate::core::error::Result;
use std::ops::Range;
use std::sync::Arc;

/// Patterns with fewer points than this are applied in one batched pass instead of one dense
/// product each.
const DENSE: usize = 128;

/// What one mask's fit and apply need.
pub(super) struct Fit {
    pub mask: usize,
    pub calib: Calib,
    geo: Arc<Geometry>,
    /// The patterns with sources, the dense ones first.
    order: Vec<usize>,
    pub sys: Systems,
}

/// One dense pattern: its taps and points, and where its weights begin.
struct Dense<I> {
    taps: (I, usize),
    points: (I, usize),
    at: usize,
}

/// The index arrays of a [`Fit`].
pub(super) struct Uploads<I> {
    pub ids: Uploaded<I>,
    dense: Vec<Dense<I>>,
    offsets: I,
    /// The points of the small patterns and their systems.
    rest: Option<(I, I, usize)>,
}

impl Fit {
    pub fn of(mask: usize, calib: Calib, geo: Arc<Geometry>) -> Self {
        let size = |k: &usize| geo.patterns[*k].points.len();
        let used = |k: &usize| !geo.patterns[*k].taps.is_empty();
        let mut order: Vec<usize> = (0..geo.patterns.len()).filter(used).collect();
        order.sort_by_key(|k| size(k) < DENSE);
        let found: Vec<&Pattern> = order.iter().map(|&k| &geo.patterns[k]).collect();
        let sys = systems(&calib, &found);
        Fit {
            mask,
            calib,
            geo,
            order,
            sys,
        }
    }

    fn patterns(&self) -> impl Iterator<Item = &Pattern> {
        self.order.iter().map(|&k| &self.geo.patterns[k])
    }

    fn dense(&self) -> usize {
        self.patterns()
            .take_while(|p| p.points.len() >= DENSE)
            .count()
    }

    /// The source values and results of the largest dense pattern.
    pub fn values(&self) -> usize {
        let sizes = self.patterns().take(self.dense());
        let each = sizes.map(|p| (p.taps.len() + 1) * self.calib.coils * p.points.len());
        each.max().unwrap_or(0)
    }

    pub fn upload<S: Ops>(&self, s: &S, w: usize) -> Result<Uploads<S::Indices>> {
        let ids = upload(s, &self.sys)?;
        let tap = offsets(self.calib.window, w);
        let (all, many) = (s.indices(&tap)?, self.dense());
        let flat = |p: &Pattern| p.points.iter().map(|&q| q as u32).collect::<Vec<u32>>();
        let mut dense = Vec::with_capacity(many);
        for (k, pattern) in self.patterns().take(many).enumerate() {
            let own: Vec<u32> = pattern.taps.iter().map(|&t| tap[t]).collect();
            dense.push(Dense {
                taps: (s.indices(&own)?, own.len()),
                points: (s.indices(&flat(pattern))?, pattern.points.len()),
                at: self.sys.start[k] as usize * self.sys.nt,
            });
        }
        let (mut points, mut which) = (Vec::new(), Vec::new());
        for (k, pattern) in self.patterns().enumerate().skip(many) {
            points.extend(flat(pattern));
            which.extend(std::iter::repeat_n(k as u32, pattern.points.len()));
        }
        let rest = match points.len() {
            0 => None,
            n => Some((s.indices(&points)?, s.indices(&which)?, n)),
        };
        Ok(Uploads {
            ids,
            dense,
            offsets: all,
            rest,
        })
    }

    /// Fills the unsampled points of `x` from `y`.
    pub fn apply<S: Ops>(
        &self,
        s: &S,
        up: &Uploads<S::Indices>,
        items: Range<usize>,
        (y, weights): (&S::Vector, &S::Vector),
        values: &mut S::Vector,
        (hw, x): (usize, &mut S::Vector),
    ) -> Result<()> {
        let coils = self.calib.coils;
        for d in &up.dense {
            s.interpolate(
                (coils, hw, coils),
                (&d.taps.0, d.taps.1),
                (&d.points.0, d.points.1),
                (&d.points.0, hw),
                (weights, d.at),
                items.clone(),
                y,
                values,
                x,
            )?;
        }
        if let Some((points, which, count)) = &up.rest {
            s.interpolate_points(
                (coils, hw),
                (&self.sys, &up.ids),
                &up.offsets,
                (points, which, *count),
                items,
                y,
                weights,
                x,
            )?;
        }
        Ok(())
    }
}
