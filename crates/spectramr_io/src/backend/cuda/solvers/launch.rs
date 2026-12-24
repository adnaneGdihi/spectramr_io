//! The launches of [`CudaSpace`]: a kernel over the items, a chunked reduction and a DFT. Each
//! returns at once while the space is measuring.

use super::{Arg, CudaSpace, DevScalars, DevVector, Launch, MODULE, Module, coef, u};
use crate::backend::cuda::runtime::common::{BLOCK, aligned};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coef, Space};

/// Values one block reduces (`SV_CHUNK` in `common.cuh`).
const CHUNK: usize = 4096;
/// The driver's limit of a grid's y dimension; the kernels stride past it.
const MAX_Y: usize = 65535;

impl CudaSpace {
    /// Enqueues `name` over `rows` runs of `n` elements; nothing while measuring.
    pub(super) fn run(&self, name: &str, shape: (usize, usize), args: &mut [Arg]) -> Result<()> {
        self.run_in(&MODULE, name, shape, args)
    }

    /// [`CudaSpace::run`] for a kernel of `module`, a lane's own.
    pub(super) fn run_in(
        &self,
        module: &'static Module,
        name: &str,
        (n, rows): (usize, usize),
        args: &mut [Arg],
    ) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        if n == 0 || rows == 0 {
            return Ok(());
        }
        let x = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{name}: {n} elements exceed one launch")))?;
        let blocks = (x, rows.min(MAX_Y) as u32);
        if std::ptr::eq(module, &MODULE) {
            return l.run(name, blocks, BLOCK, args);
        }
        Launch::new(module, self.ordinal, l.stream())?.run(name, blocks, BLOCK, args)
    }

    /// The reduction `name(args.., out)` over `n` elements per item, then its tree, into `out`.
    pub(super) fn reduce(
        &self,
        name: &str,
        n: usize,
        peak: bool,
        args: &[Arg],
        out: &DevScalars,
    ) -> Result<()> {
        self.reduce_in(&MODULE, name, n, peak, args, out)
    }

    /// [`CudaSpace::reduce`] with a first kernel of `module`, a lane's own.
    pub(super) fn reduce_in(
        &self,
        module: &'static Module,
        name: &str,
        n: usize,
        peak: bool,
        args: &[Arg],
        out: &DevScalars,
    ) -> Result<()> {
        let items = (self.items, self.items);
        self.reduce_groups((module, name), n, items, args, peak, out)
    }

    /// The same tree over `groups` sums, whose first kernel strides `first` blocks in y and
    /// writes all of them.
    pub(super) fn reduce_groups(
        &self,
        (module, name): (&'static Module, &str),
        n: usize,
        (first, groups): (usize, usize),
        args: &[Arg],
        peak: bool,
        out: &DevScalars,
    ) -> Result<()> {
        let mut left = n.div_ceil(CHUNK).max(1);
        let mut levels = vec![left];
        while left > 1 {
            left = left.div_ceil(CHUNK);
            levels.push(left);
        }
        // The last level is `out` itself.
        let tree: usize = levels[..levels.len() - 1]
            .iter()
            .map(|&v| aligned(8 * v * groups))
            .sum();
        let mut used = self.used.get();
        used.tree = used.tree.max(tree);
        self.used.set(used);
        if self.l.is_none() {
            return Ok(());
        }
        if tree > self.need.tree {
            return Err(Error::Runtime(
                "a reduction outgrew its measured tree".into(),
            ));
        }
        let mut at = self.base + (self.need.buffers + self.need.fft) as u64;
        let mut src = 0;
        for (k, &v) in levels.iter().enumerate() {
            let dst = if k + 1 == levels.len() { out.ptr } else { at };
            let mut a: Vec<Arg> = if k == 0 {
                args.to_vec()
            } else {
                let below = levels[k - 1] as u64;
                vec![Arg::P(src), Arg::U(peak.into()), Arg::L(below), u(groups)]
            };
            a.push(Arg::P(dst));
            // One block per chunk.
            let (m, name) = if k == 0 {
                (module, name)
            } else {
                (&MODULE, "sv_fold")
            };
            let y = if k == 0 { first } else { groups };
            self.run_in(m, name, (v * BLOCK as usize, y), &mut a)?;
            src = dst;
            at += aligned(8 * v * groups) as u64;
        }
        Ok(())
    }

    /// The rounds of `forest.cuh` on `(n, forest, best, next)` with the kernels `fo_start` and
    /// `fo_flat` of `module`; `round` runs its `best` and `hook` of one graph.
    pub(super) fn forest_rounds(
        &self,
        module: &'static Module,
        (n, forest, best, next): (usize, &DevVector, &mut DevVector, &mut DevVector),
        round: impl Fn(&DevVector, &DevVector) -> Result<()>,
    ) -> Result<()> {
        let (len, items, shape) = (Arg::L(n as u64), u(self.items), (n, self.items));
        self.run_in(
            module,
            "fo_start",
            shape,
            &mut [Arg::P(forest.ptr), len, items],
        )?;
        // Each round at least halves the trees that still join another.
        for _ in 0..n.next_power_of_two().trailing_zeros() {
            self.zero(best)?;
            round(best, next)?;
            let mut a = [Arg::P(next.ptr), Arg::P(forest.ptr), len, items];
            self.run_in(module, "fo_flat", shape, &mut a)?;
        }
        Ok(())
    }

    /// Room for the cuFFT work of `batch` grids of `dims`.
    pub(super) fn fft_room(&self, dims: &[usize], batch: usize) -> Result<()> {
        self.library_room(plan::work_bytes_at(
            self.ordinal,
            dims,
            batch,
            Precision::C64,
        )?)
    }

    /// The unnormalised DFT of `planes` planes in place.
    pub(super) fn dft(
        &self,
        (h, w): (usize, usize),
        planes: usize,
        x: u64,
        inverse: bool,
    ) -> Result<()> {
        // Planes of one row are lines: a 1-D plan.
        let dims: &[usize] = if h == 1 { &[w] } else { &[h, w] };
        let Some(l) = &self.l else {
            return self.fft_room(dims, planes);
        };
        let (io, work) = ((x, x), self.library_work());
        plan::fftn(l, self.ordinal, dims, planes, io, work, inverse)
    }

    /// `y = a x + b z` of `n` elements per item; `y` may be `z`.
    pub(super) fn sum(
        &self,
        a: Coef<DevScalars>,
        x: u64,
        b: Coef<DevScalars>,
        z: u64,
        y: u64,
        n: usize,
    ) -> Result<()> {
        let ([sa, ka], [sb, kb]) = (coef(a), coef(b));
        let (x, z, y) = (Arg::P(x), Arg::P(z), Arg::P(y));
        let mut a = [sa, ka, x, sb, kb, z, y, Arg::L(n as u64), u(self.items)];
        self.run("sv_axpby", (n, self.items), &mut a)
    }

    /// Room for `bytes` of cuFFT or cuBLAS work: calls on one stream share the area. A running space
    /// raises past what it measured.
    pub(super) fn library_room(&self, bytes: usize) -> Result<()> {
        let mut used = self.used.get();
        used.fft = used.fft.max(aligned(bytes));
        self.used.set(used);
        if self.l.is_some() && used.fft > self.need.fft {
            return Err(Error::Runtime(
                "a library call outgrew its measured work".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn library_work(&self) -> (u64, usize) {
        (self.base + self.need.buffers as u64, self.need.fft)
    }
}
