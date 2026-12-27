//! The entropy-coded scan of a lossless JPEG-LS image; the names follow Annex A of ITU-T T.87.

use super::error::Error;

type Res<T> = Result<T, Error>;

/// The default RESET of C.2.4.1.1, the only one decoded.
pub const RESET: i32 = 64;

pub struct Params {
    /// `2^bits - 1`, so that `& maxval` is the modulo reduction of A.4.5.
    pub maxval: i32,
    /// The gradient thresholds T1, T2, T3.
    pub t: [i32; 3],
}

/// The run-length orders J of A.2.1.
const J: [u32; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

fn ended<T>() -> Res<T> {
    Err(Error::Value(
        "JPEG-LS: the scan ends before the last sample".into(),
    ))
}

/// Bits most significant first; the bit after an `0xFF` byte is stuffed (A.1), and `0xFF` followed
/// by a byte of 0x80 or more is a marker, which ends the scan.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    acc: u64,
    have: u32,
    after_ff: bool,
}

impl Bits<'_> {
    fn fill(&mut self) {
        while self.have <= 48 {
            let Some(&b) = self.data.get(self.at) else {
                return;
            };
            if self.after_ff && b >= 0x80 {
                return;
            }
            let n = if self.after_ff { 7 } else { 8 };
            self.acc = (self.acc << n) | u64::from(b);
            self.have += n;
            self.after_ff = b == 0xFF;
            self.at += 1;
        }
    }

    fn take(&mut self, n: u32) -> Res<i32> {
        if n == 0 {
            return Ok(0);
        }
        if self.have < n {
            self.fill();
            if self.have < n {
                return ended();
            }
        }
        self.have -= n;
        Ok(((self.acc >> self.have) & ((1 << n) - 1)) as i32)
    }

    /// The zeros before the next 1, which is consumed; more than `max` is malformed.
    fn zeros(&mut self, max: i32) -> Res<i32> {
        let mut n = 0;
        loop {
            if self.have == 0 {
                self.fill();
                if self.have == 0 {
                    return ended();
                }
            }
            let z = (self.acc << (64 - self.have))
                .leading_zeros()
                .min(self.have);
            n += z as i32;
            if n > max {
                return Err(Error::Value("JPEG-LS: an overlong code".into()));
            }
            self.have -= z;
            if self.have > 0 {
                self.have -= 1;
                break;
            }
        }
        Ok(n)
    }
}

/// The state of one context: A, B, C and N of A.2.1 (for a run context, B holds Nn).
#[derive(Clone, Copy)]
struct Ctx {
    a: i32,
    b: i32,
    c: i32,
    n: i32,
}

struct Scan<'a> {
    bits: Bits<'a>,
    p: Params,
    qbpp: u32,
    limit: i32,
    ctx: Vec<Ctx>,
    run_index: usize,
}

/// `k` with `n << k >= a` (A.5.1); the bound keeps a corrupt state from shifting out of range.
fn golomb_k(n: i32, a: i32) -> u32 {
    (0..24).find(|&k| (n << k) >= a).unwrap_or(24)
}

impl Scan<'_> {
    fn quantise(&self, d: i32) -> i32 {
        let t = &self.p.t;
        let m = d.abs();
        let q =
            i32::from(m > 0) + i32::from(m >= t[0]) + i32::from(m >= t[1]) + i32::from(m >= t[2]);
        if d < 0 { -q } else { q }
    }

    /// The limited-length code LG(k, limit) of A.5.3.
    fn golomb(&mut self, k: u32, limit: i32) -> Res<i32> {
        let most = limit - self.qbpp as i32 - 1;
        let high = self.bits.zeros(most)?;
        if high < most {
            Ok((high << k) | self.bits.take(k)?)
        } else {
            Ok(self.bits.take(self.qbpp)? + 1)
        }
    }

    fn wrap(&self, v: i32) -> i32 {
        v & self.p.maxval
    }

    fn regular(&mut self, q: i32, ra: i32, rb: i32, rc: i32) -> Res<i32> {
        let sign = if q < 0 { -1 } else { 1 };
        let i = q.unsigned_abs() as usize;
        let Ctx {
            mut a,
            mut b,
            mut c,
            mut n,
        } = self.ctx[i];
        let med = if rc >= ra.max(rb) {
            ra.min(rb)
        } else if rc <= ra.min(rb) {
            ra.max(rb)
        } else {
            ra + rb - rc
        };
        let px = (med + sign * c).clamp(0, self.p.maxval);
        let k = golomb_k(n, a);
        let m = self.golomb(k, self.limit)?;
        let mut e = if m & 1 == 0 { m >> 1 } else { -((m + 1) >> 1) };
        if k == 0 && 2 * b <= -n {
            e = -e - 1;
        }
        b += e;
        a += e.abs();
        if n == RESET {
            (a, b, n) = (a >> 1, b >> 1, n >> 1);
        }
        n += 1;
        if b <= -n {
            b = (b + n).max(1 - n);
            c = (c - 1).max(-128);
        } else if b > 0 {
            b = (b - n).min(0);
            c = (c + 1).min(127);
        }
        self.ctx[i] = Ctx { a, b, c, n };
        Ok(self.wrap(px + sign * e))
    }

    /// The sample that ends a run (A.7.2).
    fn interruption(&mut self, ra: i32, rb: i32) -> Res<i32> {
        let same = i32::from(ra == rb);
        let i = 365 + same as usize;
        let Ctx {
            mut a,
            b: mut nn,
            c,
            mut n,
        } = self.ctx[i];
        let k = golomb_k(n, a + if same == 1 { n >> 1 } else { 0 });
        let limit = self.limit - J[self.run_index] as i32 - 1;
        let em = self.golomb(k, limit)?;
        let map = (em + same) & 1;
        let size = (em + same + map) >> 1;
        let e = if (map == 1) != (k == 0 && 2 * nn < n) {
            -size
        } else {
            size
        };
        if e < 0 {
            nn += 1;
        }
        a += (em + 1 - same) >> 1;
        if n == RESET {
            (a, nn, n) = (a >> 1, nn >> 1, n >> 1);
        }
        n += 1;
        self.ctx[i] = Ctx { a, b: nn, c, n };
        let sign = if same == 0 && ra > rb { -1 } else { 1 };
        Ok(self.wrap(rb + sign * e))
    }

    /// Run mode from sample `x` of `cur` (1-based); returns the next sample to decode.
    fn run(&mut self, prev: &[i32], cur: &mut [i32], mut x: usize, cols: usize) -> Res<usize> {
        let ra = cur[x - 1];
        while self.bits.take(1)? == 1 {
            let full = 1usize << J[self.run_index];
            let left = cols + 1 - x;
            let n = full.min(left);
            cur[x..x + n].fill(ra);
            x += n;
            if n == full && self.run_index < 31 {
                self.run_index += 1;
            }
            if x > cols {
                return Ok(x);
            }
        }
        let n = self.bits.take(J[self.run_index])? as usize;
        if x + n > cols {
            return Err(Error::Value(
                "JPEG-LS: a run passes the end of its line".into(),
            ));
        }
        cur[x..x + n].fill(ra);
        x += n;
        cur[x] = self.interruption(ra, prev[x])?;
        self.run_index = self.run_index.saturating_sub(1);
        Ok(x + 1)
    }
}

/// The `rows * cols` samples of a scan whose bytes begin at `data[0]`.
pub fn scan(data: &[u8], rows: usize, cols: usize, p: Params) -> Res<Vec<u16>> {
    let qbpp = 32 - p.maxval.leading_zeros();
    let bpp = qbpp.max(2) as i32;
    let start = Ctx {
        a: ((p.maxval + 33) / 64).max(2),
        b: 0,
        c: 0,
        n: 1,
    };
    let mut s = Scan {
        bits: Bits {
            data,
            at: 0,
            acc: 0,
            have: 0,
            after_ff: false,
        },
        qbpp,
        limit: 2 * (bpp + bpp.max(8)),
        ctx: vec![start; 367],
        run_index: 0,
        p,
    };
    // Samples 1..=cols; 0 is Rc and Ra of the first column, cols + 1 is Rd of the last.
    let (mut prev, mut cur) = (vec![0i32; cols + 2], vec![0i32; cols + 2]);
    let mut out = Vec::new();
    for _ in 0..rows {
        prev[cols + 1] = prev[cols];
        cur[0] = prev[1];
        let mut x = 1;
        while x <= cols {
            let (ra, rb, rc, rd) = (cur[x - 1], prev[x], prev[x - 1], prev[x + 1]);
            let (d1, d2, d3) = (rd - rb, rb - rc, rc - ra);
            if (d1, d2, d3) == (0, 0, 0) {
                x = s.run(&prev, &mut cur, x, cols)?;
                continue;
            }
            let q = 81 * s.quantise(d1) + 9 * s.quantise(d2) + s.quantise(d3);
            cur[x] = s.regular(q, ra, rb, rc)?;
            x += 1;
        }
        out.extend(cur[1..=cols].iter().map(|&v| v as u16));
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(out)
}
