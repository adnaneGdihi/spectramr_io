//! The per-set SENSE solve launch (`sn_gfactor`, `sn_unfold`): the fixed-size kernels hold each
//! thread's arrays in registers and local memory up to [`MAX_C`] coils and `R` = [`MAX_R`]; past
//! either the `_g` twins run the same body on arrays in the workspace, in chunks of sets bounded by
//! [`CAP`]. Both run the host's arithmetic in its order, so either path matches it bitwise.

use crate::backend::cuda::degrade::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::coils::alias::AliasPlan;
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::sense::rate;

const MAX_C: usize = 32;
const MAX_R: usize = 8;
/// Workspace bytes for the arrays of one chunk of sets on the general path.
const CAP: usize = 256 << 20;
const DC: usize = 16;

/// Which solve: the g-factor (`2CR + 4R^2` values per set) or the residual unfold
/// (`3CR + 2C + 4R^2 + 3R`).
#[derive(Clone, Copy)]
pub(super) enum Solve {
    Gfactor,
    Unfold,
}

impl Solve {
    fn kernel(self, general: bool) -> &'static str {
        match (self, general) {
            (Solve::Gfactor, false) => "sn_gfactor",
            (Solve::Gfactor, true) => "sn_gfactor_g",
            (Solve::Unfold, false) => "sn_unfold",
            (Solve::Unfold, true) => "sn_unfold_g",
        }
    }

    fn per_set(self, c: usize, r: usize) -> usize {
        DC * match self {
            Solve::Gfactor => 2 * c * r + 4 * r * r,
            Solve::Unfold => 3 * c * r + 2 * c + 4 * r * r + 3 * r,
        }
    }
}

fn general(c: usize, r: usize) -> bool {
    c > MAX_C || r > MAX_R
}

/// Sets per launch on the general path.
fn chunk(solve: Solve, c: usize, r: usize, total: usize) -> usize {
    total.min((CAP / solve.per_set(c, r)).max(1))
}

/// Workspace bytes for the solve's arrays over `c` coils (0 on the fixed path). An `acceleration` the checks will
/// refuse sizes nothing: the call raises before it launches.
pub(super) fn scratch(
    solve: Solve,
    call: &Call,
    c: usize,
    given: &Option<Meta>,
    name: &str,
) -> usize {
    let [b, _, h, w] = call.shape;
    let Ok(r) = rate(given, name) else { return 0 };
    let Ok(plan) = AliasPlan::new(h, r) else {
        return 0;
    };
    if !general(c, plan.size()) {
        return 0;
    }
    let r = plan.size();
    chunk(solve, c, r, b * plan.sets() * w) * solve.per_set(c, r)
}

/// One solve over `total` sets with `args` (the fixed kernel's), `scr` the [`scratch`] bytes.
pub(super) fn solve(
    dev: &Dev,
    solve: Solve,
    (c, r, total): (usize, usize, usize),
    scr: u64,
    args: &[Arg],
) -> Result<()> {
    if !general(c, r) {
        return dev.run(solve.kernel(false), total, &mut args.to_vec());
    }
    let n = chunk(solve, c, r, total);
    let mut a = args.to_vec();
    a.extend([Arg::P(scr), Arg::L(0), Arg::L(0)]);
    let k = a.len();
    for t0 in (0..total).step_by(n) {
        let tn = n.min(total - t0);
        a[k - 2] = Arg::L(t0 as u64);
        a[k - 1] = Arg::L(tn as u64);
        dev.run(solve.kernel(true), tn, &mut a)?;
    }
    Ok(())
}
