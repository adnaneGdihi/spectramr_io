//! The variants of `grappa`: a high-pass filter around it, repeated fits on the filled k-space
//! (`grappa_refit.rs`) and a polynomial kernel (`grappa_poly.rs`). At their defaults none runs.

use super::Ops;
use super::raster::Raster;
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::check::Shape;
use crate::solvers::methods::Inputs;
use crate::solvers::params::{Default, Must, ParamSpec, Params, int, value};
use crate::solvers::space::{Lead, num};

pub(super) const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "kernel",
        ty: Ty::Text,
        default: Default::Text("linear"),
        must: Must::OneOf(&["linear", "polynomial"]),
        doc: "polynomial: nonlinear GRAPPA (Chang et al., Magn Reson Med 68:730, 2012). The \
              sources are joined by 1, the square of each and its products with the next and the \
              next but one sample along the line, each kind scaled to the energy of the samples.",
    },
    int(
        "refits",
        0,
        0.0,
        "Iterative GRAPPA (Zhao and Hu, Magn Reson Med 59:903, 2008): fits the kernels again at \
         most this many times, on every measured sample and its filled neighbours. An item stops \
         when its damped change of k-space is below 5e-4 and is converged when the undamped one, \
         its residual, is too.",
    ),
    value(
        "refit_shrink",
        Default::Number(0.5),
        "The change of a refit is damped to at most this many times that of the one before; at \
         most 1.",
    ),
    ParamSpec {
        name: "high_pass",
        ty: Ty::Maybe(&Ty::Number),
        default: Default::None,
        must: Must::Above(0.0),
        doc: "High-pass GRAPPA (Huang et al., Magn Reson Med 59:642, 2008): the cutoff c, in \
              lines from the centre, of the filter the lines are weighted with before the fit and \
              divided by after it. None: no filter.",
    },
    value(
        "high_pass_width",
        Default::Number(2.0),
        "The width w of the edge of that filter, in lines.",
    ),
];

/// Whether the call uses a variant, for which the g-factor of the plain weights says nothing.
pub(super) fn varied(p: &Params) -> Result<bool> {
    Ok(polynomial(p)? || p.count("refits")? > 0 || p.maybe("high_pass")?.is_some())
}

pub(super) fn polynomial(p: &Params) -> Result<bool> {
    Ok(p.text("kernel")? == "polynomial")
}

pub(super) fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let no = |why: &str| Err(Error::Value(format!("grappa: {why}")));
    if p.number("refit_shrink")? > 1.0 {
        return no("refit_shrink must be at most 1");
    }
    if polynomial(p)? && p.count("refits")? > 0 {
        return no("refits take the linear kernel only");
    }
    if varied(p)? && s.array("calibration").is_some() {
        return no(
            "the array calibration goes with the plain kernel only, without refits, high_pass or \
             kernel=\"polynomial\"",
        );
    }
    if let (Some(c), w) = (p.maybe("high_pass")?, p.number("high_pass_width")?)
        && c / w > 40.0
    {
        return no(
            "high_pass over high_pass_width must be at most 40: the filter's centre is then \
             too small to divide by",
        );
    }
    Ok(())
}

/// `1 - 1/(1 + e^((k - c)/w)) + 1/(1 + e^((k + c)/w))` at `k` lines from the centre.
pub(super) fn high_pass(k: f64, c: f64, w: f64) -> f64 {
    let step = |x: f64| 1.0 / (1.0 + (x / w).exp());
    // 1 - step(k - c), without the cancellation.
    step(c - k) + step(k + c)
}

/// The filter of every mask and what puts the measured samples back.
pub(super) struct HighPass<S: Ops> {
    forward: S::Weights,
    back: S::Weights,
    lead: Lead,
}

impl<S: Ops> HighPass<S> {
    pub fn new(s: &S, i: &Inputs<S>, c: f64, width: f64) -> Result<Self> {
        let plane = (i.coils.grid.h, i.coils.grid.w);
        let hw = i.coils.grid.plane();
        let (mut forward, mut back) = (vec![], vec![]);
        for mask in i.geometry.chunks(hw).take(i.mask.1.items) {
            let r = Raster::of("grappa: high_pass", mask, plane)?;
            for (e, m) in mask.iter().enumerate() {
                let line = if r.line_step == 1 {
                    e % plane.1
                } else {
                    e / plane.1
                };
                let f = high_pass(line.abs_diff(r.lines / 2) as f64, c, width);
                forward.push(f as f32);
                back.push(if *m == 0.0 { (1.0 / f) as f32 } else { 0.0 });
            }
        }
        Ok(HighPass {
            forward: s.weights(&forward)?,
            back: s.weights(&back)?,
            lead: Lead {
                items: i.mask.1.items,
                frames: 1,
            },
        })
    }

    /// The weighted data.
    pub fn data(&self, s: &S, i: &Inputs<S>) -> Result<S::Vector> {
        let mut y = s.vector(i.coils.data())?;
        s.copy(i.y.kspace()?, &mut y)?;
        s.weigh(&i.coils, (&self.forward, self.lead), &mut y)?;
        Ok(y)
    }

    /// Undoes the filter on the filled points of `x` and copies the measured ones from the data.
    pub fn undo(&self, s: &S, i: &Inputs<S>, x: &mut S::Vector) -> Result<()> {
        s.weigh(&i.coils, (&self.back, self.lead), x)?;
        let mut y = s.vector(i.coils.data())?;
        s.copy(i.y.kspace()?, &mut y)?;
        s.weigh(&i.coils, (&i.mask.0, i.mask.1), &mut y)?;
        s.axpby(num(1.0), &y, num(1.0), x)
    }
}

#[cfg(test)]
mod tests {
    use super::high_pass;

    /// The published form, which cancels near the centre.
    #[test]
    fn the_filter_is_the_published_one() {
        for k in 0..40 {
            let (k, c, w) = (f64::from(k), 13.0, 2.0);
            let l = 1.0 / (1.0 + ((k - c) / w).exp()) - 1.0 / (1.0 + ((k + c) / w).exp());
            assert!((high_pass(k, c, w) - (1.0 - l)).abs() < 1e-12);
        }
        assert!(high_pass(0.0, 13.0, 2.0) < 0.01 && high_pass(40.0, 13.0, 2.0) > 0.999);
    }
}
