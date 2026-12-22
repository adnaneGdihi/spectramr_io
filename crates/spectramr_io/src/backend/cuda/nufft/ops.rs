//! The device plan in one caller buffer and the gridding stages; all only enqueue.

use crate::backend::cuda::nufft::{Arg, Launch};
use crate::backend::cuda::runtime::common::u;
use crate::core::error::{Error, Result};
use crate::kernels::nufft::plan::Geometry;
use crate::kernels::nufft::window::bessel_i0;

use crate::backend::cuda::runtime::common::{BLOCK, grid_1d, grid_1to1};
const SCAN_B: usize = 1024;

/// Byte offsets of the plan's arrays in one buffer, each 256-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub base: usize,
    pub w0: usize,
    pub w1: usize,
    pub apod0: usize,
    pub apod1: usize,
    pub start: usize,
    pub fill: usize,
    pub order: usize,
    pub sums: usize,
    pub flag: usize,
    pub bytes: usize,
}

impl Layout {
    pub fn new(geo: &Geometry, m: usize) -> Result<Self> {
        let j = geo.window.width;
        let cells = geo.grid_len();
        if m > u32::MAX as usize || cells >= u32::MAX as usize {
            return Err(Error::Value(format!(
                "NUFFT: grid {:?} or {m} samples overflows the 32-bit cell index",
                geo.grid
            )));
        }
        let mut at = 0usize;
        let mut take = |bytes: usize| {
            let o = at;
            at += bytes.div_ceil(256) * 256;
            o
        };
        Ok(Layout {
            base: take(8 * m),
            w0: take(4 * m * j),
            w1: take(4 * m * j),
            apod0: take(4 * geo.image.0),
            apod1: take(4 * geo.image.1),
            start: take(4 * (cells + 1)),
            fill: take(4 * cells),
            order: take(4 * m),
            sums: take(4 * scan_words(cells)),
            flag: take(4),
            bytes: at,
        })
    }
}

/// The block totals [`scan`] writes over `n` elements, every level down to the single block.
fn scan_words(mut n: usize) -> usize {
    let mut total = 0;
    loop {
        let nb = n.div_ceil(SCAN_B).max(1);
        total += nb;
        if nb == 1 {
            return total;
        }
        n = nb;
    }
}

/// The exclusive scan of `n` counts at `data` in place, using `sums` for the block totals of
/// every level below it (a block scan, the totals' scan by recursion, then the add).
fn scan(l: &Launch, data: u64, n: usize, sums: u64) -> Result<()> {
    let nb = n.div_ceil(SCAN_B).max(1);
    let mut a = [Arg::P(data), u(n), Arg::P(sums)];
    l.run("nufft_scan_block", (nb as u32, 1), SCAN_B as u32, &mut a)?;
    if nb > 1 {
        scan(l, sums, nb, sums + 4 * nb as u64)?;
        l.run(
            "nufft_scan_add",
            (nb as u32, 1),
            SCAN_B as u32,
            &mut [Arg::P(data), u(n), Arg::P(sums)],
        )?;
    }
    Ok(())
}

/// Build the plan of the device trajectory `traj` (`(2, M)` float32) into `plan`.
pub fn build_plan(l: &Launch, geo: &Geometry, traj: u64, m: usize, plan: u64) -> Result<Layout> {
    let lay = Layout::new(geo, m)?;
    let (n0, n1) = geo.image;
    let (k0, k1) = geo.grid;
    let j = geo.window.width;
    let cells = geo.grid_len();
    let alpha = geo.window.alpha;
    let inv_i0 = 1.0 / bessel_i0(alpha);
    let bound = crate::kernels::nufft::plan::edge_bound();
    let p = |o: usize| Arg::P(plan + o as u64);
    l.zero(plan + lay.start as u64, lay.order - lay.start)?;
    l.zero(plan + lay.flag as u64, 4)?;
    let mut a = vec![
        Arg::P(traj),
        u(m),
        u(k0),
        u(k1),
        u(j),
        Arg::D(alpha),
        Arg::D(inv_i0),
    ];
    a.extend([
        Arg::D(bound),
        p(lay.base),
        p(lay.w0),
        p(lay.w1),
        p(lay.start),
        p(lay.flag),
    ]);
    l.run("nufft_taps", grid_1d(m), BLOCK, &mut a)?;
    let mut a = vec![
        u(n0),
        u(n1),
        u(k0),
        u(k1),
        u(j),
        Arg::D(alpha),
        Arg::D(inv_i0),
        p(lay.apod0),
        p(lay.apod1),
    ];
    l.run("nufft_apod", grid_1d(n0 + n1), BLOCK, &mut a)?;
    scan(l, plan + lay.start as u64, cells, plan + lay.sums as u64)?;
    // nb = 0: only the sentinel start[cells] = m.
    let mut a = [p(lay.sums), u(0), p(lay.start), u(cells), u(m)];
    l.run("nufft_scan_sums", (1, 1), SCAN_B as u32, &mut a)?;
    let mut a = [
        p(lay.base),
        u(m),
        u(k1),
        p(lay.start),
        p(lay.fill),
        p(lay.order),
    ];
    l.run("nufft_place", grid_1d(m), BLOCK, &mut a)?;
    l.run(
        "nufft_sort",
        grid_1d(cells),
        BLOCK,
        &mut [p(lay.start), u(cells), p(lay.order)],
    )?;
    Ok(lay)
}

/// [`build_plan`], then a wait for its out-of-range flag: refuses a sample outside `[-pi, pi]` or
/// non-finite, as the host plan does.
pub fn build_checked_plan(
    l: &Launch,
    geo: &Geometry,
    traj: u64,
    m: usize,
    plan: u64,
) -> Result<Layout> {
    let lay = build_plan(l, geo, traj, m, plan)?;
    let bad = l.read::<u32>(plan + lay.flag as u64, 1)?[0];
    if bad > 0 {
        return Err(Error::Value(format!(
            "NUFFT trajectory: {bad} samples are non-finite or outside [-pi, pi]"
        )));
    }
    Ok(lay)
}

/// The view of a built plan the stages read.
pub struct Planned<'a> {
    pub geo: &'a Geometry,
    pub m: usize,
    pub plan: u64,
    pub lay: Layout,
}

impl Planned<'_> {
    fn p(&self, o: usize) -> Arg {
        Arg::P(self.plan + o as u64)
    }

    fn p_addr(&self, o: usize) -> u64 {
        self.plan + o as u64
    }

    /// The sorted (deterministic) scatter with per-sample window weights `(w0, w1)` of the
    /// caller's in place of the plan's: `(M, J)` float32 device arrays.
    pub fn spread_sorted_with(
        &self,
        l: &Launch,
        y: u64,
        weights: u64,
        (w0, w1): (u64, u64),
        grid: u64,
        items: usize,
    ) -> Result<()> {
        let (k0, k1) = self.geo.grid;
        let mut a = [
            Arg::P(y),
            Arg::P(weights),
            u(self.m),
            u(k0),
            u(k1),
            u(self.geo.window.width),
            self.p(self.lay.base),
            Arg::P(w0),
            Arg::P(w1),
            self.p(self.lay.start),
            self.p(self.lay.order),
            Arg::P(grid),
        ];
        l.run(
            "nufft_spread_sorted",
            (grid_1to1(k0 * k1), items as u32),
            BLOCK,
            &mut a,
        )
    }

    fn dims(&self) -> [Arg; 4] {
        let (n0, n1) = self.geo.image;
        let (k0, k1) = self.geo.grid;
        [u(n0), u(n1), u(k0), u(k1)]
    }

    /// Images `(B, N0, N1)` apodised and centred on the grids `(B, K0, K1)`.
    pub fn pad(&self, l: &Launch, x: u64, grid: u64, items: usize) -> Result<()> {
        let mut a = vec![Arg::P(x)];
        a.extend(self.dims());
        a.extend([self.p(self.lay.apod0), self.p(self.lay.apod1), Arg::P(grid)]);
        l.run(
            "nufft_pad",
            (grid_1to1(self.geo.grid_len()), items as u32),
            BLOCK,
            &mut a,
        )
    }

    /// Grids to images `(B, N0, N1)`: the crop and the apodisation.
    pub fn crop(&self, l: &Launch, grid: u64, x: u64, items: usize) -> Result<()> {
        let mut a = vec![Arg::P(grid)];
        a.extend(self.dims());
        a.extend([self.p(self.lay.apod0), self.p(self.lay.apod1), Arg::P(x)]);
        l.run(
            "nufft_crop",
            (grid_1to1(self.geo.image_len()), items as u32),
            BLOCK,
            &mut a,
        )
    }

    /// Samples `(B, M)` from the transformed grids.
    pub fn interp(&self, l: &Launch, grid: u64, out: u64, items: usize) -> Result<()> {
        let (k0, k1) = self.geo.grid;
        let mut a = [
            Arg::P(grid),
            u(self.m),
            u(k0),
            u(k1),
            u(self.geo.window.width),
            self.p(self.lay.base),
            self.p(self.lay.w0),
            self.p(self.lay.w1),
            Arg::P(out),
        ];
        l.run(
            "nufft_interp",
            (grid_1to1(self.m), items as u32),
            BLOCK,
            &mut a,
        )
    }

    /// Samples `(B, M)` (times `weights`, 0 for none) spread onto the grids, sorted or atomic.
    pub fn spread(
        &self,
        l: &Launch,
        y: u64,
        weights: u64,
        grid: u64,
        items: usize,
        sorted: bool,
    ) -> Result<()> {
        let (k0, k1) = self.geo.grid;
        let j = u(self.geo.window.width);
        if sorted {
            return self.spread_sorted_with(
                l,
                y,
                weights,
                (self.p_addr(self.lay.w0), self.p_addr(self.lay.w1)),
                grid,
                items,
            );
        }
        l.zero(grid, 8 * items * k0 * k1)?;
        let mut a = [
            Arg::P(y),
            Arg::P(weights),
            u(self.m),
            u(k0),
            u(k1),
            j,
            self.p(self.lay.base),
            self.p(self.lay.w0),
            self.p(self.lay.w1),
            Arg::P(grid),
        ];
        l.run(
            "nufft_spread_atomic",
            (grid_1to1(self.m), items as u32),
            BLOCK,
            &mut a,
        )
    }
}
