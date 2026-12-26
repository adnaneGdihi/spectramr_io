//! Event design on the writer's rasters (times in microseconds): trapezoids and the windowed sinc.

/// Gradient raster, us; also the block raster.
pub(super) const RASTER_US: i64 = 10;
pub(super) const RF_US: i64 = 3000;
/// Time-bandwidth product of the sinc pulses.
pub(super) const TBW: f64 = 4.0;

pub(super) fn up(us: f64) -> i64 {
    // A hair of slack so that an exact multiple is not pushed one raster up by rounding.
    (us / RASTER_US as f64 - 1e-9).ceil() as i64 * RASTER_US
}

/// Hz/m, and Hz/m/s.
#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub grad: f64,
    pub slew: f64,
}

impl Limits {
    pub fn rise_us(&self, amp: f64) -> i64 {
        up(amp.abs() / self.slew * 1e6).max(RASTER_US)
    }
}

/// A symmetric trapezoid: ramps `rise` us, flat top `flat` us, amplitude Hz/m.
#[derive(Clone, Copy, Debug)]
pub(super) struct Trap {
    pub amp: f64,
    pub rise: i64,
    pub flat: i64,
}

impl Trap {
    pub fn dur(&self) -> i64 {
        2 * self.rise + self.flat
    }

    /// This shape with another area (cycles/m).
    pub fn with_area(&self, area: f64) -> Trap {
        Trap {
            amp: area / ((self.rise + self.flat) as f64 * 1e-6),
            ..*self
        }
    }

    /// The shortest trapezoid of `area` cycles/m within `l`.
    pub fn of_area(area: f64, l: Limits) -> Trap {
        let a = area.abs();
        let full = l.rise_us(l.grad);
        let (rise, flat) = if a <= l.grad * l.grad / l.slew {
            (up((a / l.slew).sqrt() * 1e6).max(RASTER_US), 0)
        } else {
            (full, up(a / l.grad * 1e6 - full as f64).max(0))
        };
        Trap {
            amp: 0.0,
            rise,
            flat,
        }
        .with_area(area)
    }
}

/// Signed samples of a Hamming-windowed sinc at the centres of a 1 us RF raster, and their
/// integral in seconds.
pub(super) fn sinc() -> (Vec<f64>, f64) {
    let s: Vec<f64> = (0..RF_US)
        .map(|i| {
            let x = (i as f64 + 0.5 - 0.5 * RF_US as f64) / RF_US as f64;
            let a = std::f64::consts::PI * TBW * x;
            (a.sin() / a) * (0.54 + 0.46 * (std::f64::consts::TAU * x).cos())
        })
        .collect();
    let integral = s.iter().sum::<f64>() * 1e-6;
    (s, integral)
}
