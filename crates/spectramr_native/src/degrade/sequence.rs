//! Sequence-timing line filters on 2-D slices (family vii): one real weight per phase-encode line
//! between `fft2c` and `ifft2c` ([`through_kspace`], [`Per::Line`]), the lines ranked by
//! [`line_rank`] (`order`: `linear`, the 2-D default, or `centric`; `None` is the default).
//!
//! - D57 `tse_t2_blur` (`catalogue/sequence_tse.py`): line of rank `r` at echo `e = r n // H`,
//!   `n = min(etl, H)`, `TE = (e + 1) esp_ms`; weight `f32(exp(-(TE - TE_c) / T2))`,
//!   `T2 = etl esp_ms / (max_train_over_t2 θ)`, `TE_c` the centre line's, all in float64.
//! - D58 `t1_shot_blur` (`catalogue/sequence_t1.py`): pulse `p = f32(r) f32(N / H)`,
//!   `N = θ max_train_over_t1 t1_ms / tr_ro_ms`; `M_p = M_ss + (M_0 - M_ss) exp(p ln(E1 cos α))`
//!   in float64; weight `f32(1 + (M_p - M_c) / M_ss)`.
//!
//! Options are checked before the θ = 0 shortcut, as the owners' (θ = 0 returns `x`); a weight of
//! one everywhere still runs the FFT pair, as the owners'. No draws. Equivalence: the weights in
//! float64 (libm `exp` here, SLEEF in torch) rounded to float32, then the FFT pair, `FFT_RTOL`.
//! Peak memory: in place, plus `H` float32 weights and the FFT's per-thread tiles. SIMD: the dense
//! loop is the shared per-line multiply (`kspace::through_kspace`); the weights are `H` scalars.

use super::super::core::error::{Error, Result};
use super::kspace::{Mul, Per, through_kspace};
use super::timing::line_rank;
use super::{Applied, C32, Ctx, Opt};

/// `check_positive(name, v)`: a number above zero (inf passes, NaN does not).
fn positive_number(ctx: &Ctx, name: &str, default: f64) -> Result<f64> {
    let v = match ctx.opt_raw(name) {
        None => return Ok(default),
        Some(Opt::Num(v)) => *v,
        Some(Opt::Int(v)) => *v as f64,
        Some(_) => f64::NAN,
    };
    if v > 0.0 {
        return Ok(v);
    }
    let shown = ctx.opt_raw(name).map_or(String::new(), Opt::py_repr);
    Err(Error::Value(format!(
        "{name} must be a positive number, got {shown}"
    )))
}

/// The line ranks of `ordered_line_times` for the `order` option.
fn ranks(ctx: &Ctx) -> Result<Vec<usize>> {
    let centric = match ctx.opt_raw("order") {
        None | Some(Opt::Null) => false,
        Some(Opt::Str(s)) if s == "linear" => false,
        Some(Opt::Str(s)) if s == "centric" => true,
        Some(v) => {
            return Err(Error::Value(format!(
                "order must be one of ['centric', 'linear'], got {}",
                v.py_repr()
            )));
        }
    };
    Ok(line_rank(ctx.shape[2], centric))
}

pub(super) fn tse_t2_blur(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let etl = match ctx.opt_int("etl", 16) {
        Ok(n) if n >= 2 && !ctx.is_bool("etl") => n as f64,
        bad => {
            let shown = match bad {
                Ok(_) if ctx.is_bool("etl") => {
                    ctx.opt_raw("etl").map_or_else(String::new, Opt::py_repr)
                }
                bad => bad.map_or_else(Opt::py_repr, |n| n.to_string()),
            };
            return Err(Error::Value(format!(
                "etl must be an integer >= 2 (one echo has no train to decay in), got {shown}"
            )));
        }
    };
    let esp = positive_number(ctx, "esp_ms", 10.0)?;
    let max = ctx.opt("max_train_over_t2", 2.0)?;
    let rank = ranks(ctx)?;
    if ctx.theta == 0.0 {
        return Ok(Applied::Identity);
    }
    let den = max * ctx.theta;
    if den == 0.0 {
        return Err(Error::Value(
            "tse_t2_blur: max_train_over_t2 * theta is 0, a float division by zero (the owner \
             raises ZeroDivisionError)"
                .into(),
        ));
    }
    let h = ctx.shape[2];
    let shots = (etl as usize).min(h);
    let t2 = etl * esp / den;
    let te = |r: usize| ((r * shots / h) as f64 + 1.0) * esp;
    let centre = te(rank[h / 2]);
    let w: Vec<f32> = rank
        .iter()
        .map(|&r| (-(te(r) - centre) / t2).exp() as f32)
        .collect();
    through_kspace(ctx, buf, Mul::Real(&w), Per::Line)
}

pub(super) fn t1_shot_blur(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    match ctx.opt_raw("profile_ti_fa_ignored") {
        None | Some(Opt::Null | Opt::Str(_)) => {}
        Some(v) => {
            return Err(Error::Value(format!(
                "profile_ti_fa_ignored must be a sequence name, got {}",
                v.py_repr()
            )));
        }
    }
    let t1 = positive_number(ctx, "t1_ms", 1000.0)?;
    let ti = positive_number(ctx, "ti_ms", 900.0)?;
    let tr = positive_number(ctx, "tr_ro_ms", 7.0)?;
    let fa = positive_number(ctx, "fa_deg", 5.0)?;
    if fa >= 90.0 {
        return Err(Error::Value(format!(
            "fa_deg must be in (0, 90) degrees, got {}",
            Opt::Num(fa).py_repr()
        )));
    }
    let max = ctx.opt("max_train_over_t1", 1.0)?;
    let rank = ranks(ctx)?;
    if ctx.theta == 0.0 {
        return Ok(Applied::Identity);
    }
    let h = ctx.shape[2];
    let (e1, cos_a) = ((-tr / t1).exp(), fa.to_radians().cos());
    let m_ss = (1.0 - e1) / (1.0 - e1 * cos_a);
    let m_0 = 1.0 - 2.0 * (-ti / t1).exp();
    if e1 * cos_a <= 0.0 {
        // exp(-tr_ro_ms / t1_ms) underflowed: the owner's math.log raises.
        return Err(Error::Value("math domain error".into()));
    }
    let (log_ratio, step) = (
        (e1 * cos_a).ln(),
        (ctx.theta * max * t1 / tr / h as f64) as f32,
    );
    let m = |r: usize| m_ss + (m_0 - m_ss) * (((r as f32 * step) as f64) * log_ratio).exp();
    let centre = m(rank[h / 2]);
    let w: Vec<f32> = rank
        .iter()
        .map(|&r| (1.0 + (m(r) - centre) / m_ss) as f32)
        .collect();
    through_kspace(ctx, buf, Mul::Real(&w), Per::Line)
}
