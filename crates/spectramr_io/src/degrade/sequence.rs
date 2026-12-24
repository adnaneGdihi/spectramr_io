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
use super::super::core::meta::Meta;
use super::kplan::{Domain, Factors, KPlan};
use super::kspace::Per;
use super::op_read::retired_repr;
use super::timing::line_rank;
use super::{Applied, C32, Ctx};

super::op::opts!(Complex TseT2Blur = "tse_t2_blur" by tse_t2_blur {
    etl: Option<Meta> = opt_raw(),
    esp_ms: Option<Meta> = opt_raw(),
    order: Option<Meta> = opt_raw(),
    max_train_over_t2: f64 = opt(2.0),
});
super::op::opts!(Complex T1ShotBlur = "t1_shot_blur" by t1_shot_blur {
    t1_ms: Option<Meta> = opt_raw(),
    ti_ms: Option<Meta> = opt_raw(),
    fa_deg: Option<Meta> = opt_raw(),
    tr_ro_ms: Option<Meta> = opt_raw(),
    order: Option<Meta> = opt_raw(),
    profile_ti_fa_ignored: Option<Meta> = opt_raw(),
    max_train_over_t1: f64 = opt(1.0),
});

/// `check_positive(name, v)`: a number above zero (inf passes, NaN does not).
fn positive_number(name: &str, raw: &Option<Meta>, default: f64) -> Result<f64> {
    let v = match raw {
        None => return Ok(default),
        Some(Meta::Float(v)) => *v,
        Some(Meta::Int(v)) => *v as f64,
        Some(_) => f64::NAN,
    };
    if v > 0.0 {
        return Ok(v);
    }
    let shown = raw.as_ref().map_or(String::new(), retired_repr);
    Err(Error::Value(format!(
        "{name} must be a positive number, got {shown}"
    )))
}

/// The `order` option: `Some(centric)`, or `None` to keep the geometry's line order.
pub(super) fn order_option(order: &Option<Meta>) -> Result<Option<bool>> {
    match order {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Str(s)) if s == "linear" => Ok(Some(false)),
        Some(Meta::Str(s)) if s == "centric" => Ok(Some(true)),
        Some(v) => Err(Error::Value(format!(
            "order must be one of ['centric', 'linear'], got {}",
            retired_repr(v)
        ))),
    }
}

/// The acquisition's lines as the weights see them: each line's rank in time (row-major `[D, H]`,
/// `D = 1` on a slice) and the inner-loop length.
pub(super) struct Lines {
    pub rank: Vec<usize>,
    pub inner: usize,
    /// The index of the k-space centre line, `(D / 2) H + H / 2`.
    pub centre: usize,
}

fn slice_lines(ctx: &Ctx, centric: Option<bool>) -> Lines {
    let h = ctx.shape[2];
    Lines {
        rank: line_rank(h, centric.unwrap_or(false)),
        inner: h,
        centre: h / 2,
    }
}

/// `TseT2Blur`'s checked `(etl, esp_ms, order)`.
pub(super) fn tse_options(o: &TseT2Blur) -> Result<(f64, f64, Option<bool>)> {
    // A bool is refused as the owner's `isinstance(etl, bool)`; its repr is the value's.
    let etl = match &o.etl {
        None => 16.0,
        Some(Meta::Int(n)) if *n >= 2 => *n as f64,
        Some(v) => {
            return Err(Error::Value(format!(
                "etl must be an integer >= 2 (one echo has no train to decay in), got {}",
                retired_repr(v)
            )));
        }
    };
    let esp = positive_number("esp_ms", &o.esp_ms, 10.0)?;
    Ok((etl, esp, order_option(&o.order)?))
}

/// The line weights of `tse_t2_blur` at `theta > 0`.
pub(super) fn tse_weights(
    theta: f64,
    (etl, esp): (f64, f64),
    max: f64,
    lines: &Lines,
) -> Result<Vec<f32>> {
    let den = max * theta;
    if den == 0.0 {
        return Err(Error::Value(
            "tse_t2_blur: max_train_over_t2 * theta is 0, a float division by zero (the owner \
             raises ZeroDivisionError)"
                .into(),
        ));
    }
    let n = lines.rank.len();
    let shots = (etl as usize).min(n);
    let t2 = etl * esp / den;
    let te = |r: usize| ((r * shots / n) as f64 + 1.0) * esp;
    let centre = te(lines.rank[lines.centre]);
    Ok(lines
        .rank
        .iter()
        .map(|&r| (-(te(r) - centre) / t2).exp() as f32)
        .collect())
}

/// `T1ShotBlur`'s checked timing and order.
pub(super) struct T1Options {
    t1: f64,
    ti: f64,
    tr: f64,
    fa: f64,
    pub order: Option<bool>,
}

pub(super) fn t1_options(o: &T1ShotBlur) -> Result<T1Options> {
    match &o.profile_ti_fa_ignored {
        None | Some(Meta::None | Meta::Str(_)) => {}
        Some(v) => {
            return Err(Error::Value(format!(
                "profile_ti_fa_ignored must be a sequence name, got {}",
                retired_repr(v)
            )));
        }
    }
    let t1 = positive_number("t1_ms", &o.t1_ms, 1000.0)?;
    let ti = positive_number("ti_ms", &o.ti_ms, 900.0)?;
    let tr = positive_number("tr_ro_ms", &o.tr_ro_ms, 7.0)?;
    let fa = positive_number("fa_deg", &o.fa_deg, 5.0)?;
    if fa >= 90.0 {
        return Err(Error::Value(format!(
            "fa_deg must be in (0, 90) degrees, got {}",
            retired_repr(&Meta::Float(fa))
        )));
    }
    let order = order_option(&o.order)?;
    Ok(T1Options {
        t1,
        ti,
        tr,
        fa,
        order,
    })
}

/// The line weights of `t1_shot_blur` at `theta > 0`: pulse `(rank mod inner) N / inner`.
pub(super) fn t1_weights(theta: f64, o: &T1Options, max: f64, lines: &Lines) -> Result<Vec<f32>> {
    let &T1Options { t1, ti, tr, fa, .. } = o;
    let (e1, cos_a) = ((-tr / t1).exp(), fa.to_radians().cos());
    let m_ss = (1.0 - e1) / (1.0 - e1 * cos_a);
    let m_0 = 1.0 - 2.0 * (-ti / t1).exp();
    if e1 * cos_a <= 0.0 {
        // exp(-tr_ro_ms / t1_ms) underflowed: the owner's math.log raises.
        return Err(Error::Value("math domain error".into()));
    }
    let inner = lines.inner;
    let (log_ratio, step) = (
        (e1 * cos_a).ln(),
        (theta * max * t1 / tr / inner as f64) as f32,
    );
    let m =
        |r: usize| m_ss + (m_0 - m_ss) * ((((r % inner) as f32 * step) as f64) * log_ratio).exp();
    let centre = m(lines.rank[lines.centre]);
    Ok(lines
        .rank
        .iter()
        .map(|&r| (1.0 + (m(r) - centre) / m_ss) as f32)
        .collect())
}

super::op::host!(super::kplan::run;
    tse_t2_blur(TseT2Blur) = tse_t2_blur_plan,
    t1_shot_blur(T1ShotBlur) = t1_shot_blur_plan,
);

pub(crate) fn tse_t2_blur_plan(o: &TseT2Blur, ctx: &Ctx) -> Result<KPlan<'static>> {
    let (etl, esp, order) = tse_options(o)?;
    if ctx.theta == 0.0 {
        return Ok(KPlan::Skip(Applied::Identity));
    }
    let lines = slice_lines(ctx, order);
    let w = tse_weights(ctx.theta, (etl, esp), o.max_train_over_t2, &lines)?;
    Ok(KPlan::Mul(Factors::Real(w), Per::Line, Domain::Always))
}

pub(crate) fn t1_shot_blur_plan(o: &T1ShotBlur, ctx: &Ctx) -> Result<KPlan<'static>> {
    let opts = t1_options(o)?;
    if ctx.theta == 0.0 {
        return Ok(KPlan::Skip(Applied::Identity));
    }
    let lines = slice_lines(ctx, opts.order);
    let w = t1_weights(ctx.theta, &opts, o.max_train_over_t1, &lines)?;
    Ok(KPlan::Mul(Factors::Real(w), Per::Line, Domain::Always))
}
