//! The launch records of `KSpaceNormalizationTransform` (`kspace_norm`): one [`Job`] per scale
//! and one [`Norm`] per normalized image, carried in `Plan::params` as plain numbers.

/// One scale: `slot` 0 writes `kspace_scale`, 1 the `kspace_source` scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Job {
    pub read: usize,
    pub slot: usize,
    pub image: bool,
    /// 0 float32, 1 float64, 2 complex64, 3 complex128.
    pub dt: usize,
    /// Patch magnitude: 0 complex, 1 stacked pairs, 2 `|x|`.
    pub mode: usize,
    /// Input elements per item (complex values for a complex dtype).
    pub n: usize,
    /// Patch: magnitude `(a, d1, d2, r)` cut to `[s1, s1 + c1) x [s2, s2 + c2)`; pairs `post`.
    pub a: usize,
    pub d1: usize,
    pub d2: usize,
    pub r: usize,
    pub s1: usize,
    pub s2: usize,
    pub c1: usize,
    pub c2: usize,
    pub post: usize,
    /// Image: `(c, h, w, s)` complex channels and the kept rows `[k0, k1)` and columns `[k2, k3)`.
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub s: usize,
    pub k: [usize; 4],
    pub step: usize,
    pub m: usize,
    pub lo: usize,
    pub hi: usize,
    pub wt: f32,
}

/// One normalized image: `log` the rescale, over `(pre, 2, post)` pairs for a real image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Norm {
    pub read: usize,
    pub out: usize,
    pub dt: usize,
    pub log: bool,
    pub pre: usize,
    pub post: usize,
    pub n: usize,
    pub slot: usize,
}

impl Job {
    pub const LEN: usize = 28;
    pub(super) fn put(&self, v: &mut Vec<f64>) {
        let [k0, k1, k2, k3] = self.k;
        let u = [
            self.read,
            self.slot,
            self.image as usize,
            self.dt,
            self.mode,
            self.n,
            self.a,
            self.d1,
            self.d2,
            self.r,
            self.s1,
            self.s2,
            self.c1,
            self.c2,
            self.post,
            self.c,
            self.h,
            self.w,
            self.s,
            k0,
            k1,
            k2,
            k3,
            self.step,
            self.m,
            self.lo,
            self.hi,
        ];
        v.extend(u.iter().map(|&x| x as f64));
        v.push(f64::from(self.wt));
    }
    pub fn get(p: &[f64]) -> Job {
        let u = |i: usize| p[i] as usize;
        Job {
            read: u(0),
            slot: u(1),
            image: p[2] != 0.0,
            dt: u(3),
            mode: u(4),
            n: u(5),
            a: u(6),
            d1: u(7),
            d2: u(8),
            r: u(9),
            s1: u(10),
            s2: u(11),
            c1: u(12),
            c2: u(13),
            post: u(14),
            c: u(15),
            h: u(16),
            w: u(17),
            s: u(18),
            k: [u(19), u(20), u(21), u(22)],
            step: u(23),
            m: u(24),
            lo: u(25),
            hi: u(26),
            wt: p[27] as f32,
        }
    }
}

impl Norm {
    pub const LEN: usize = 8;
    pub(super) fn put(&self, v: &mut Vec<f64>) {
        let u = [
            self.read,
            self.out,
            self.dt,
            self.log as usize,
            self.pre,
            self.post,
            self.n,
            self.slot,
        ];
        v.extend(u.iter().map(|&x| x as f64));
    }
    pub fn get(p: &[f64]) -> Norm {
        let u = |i: usize| p[i] as usize;
        Norm {
            read: u(0),
            out: u(1),
            dt: u(2),
            log: p[3] != 0.0,
            pre: u(4),
            post: u(5),
            n: u(6),
            slot: u(7),
        }
    }
}
