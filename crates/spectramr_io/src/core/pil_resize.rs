//! Pillow's `Image.thumbnail` on 8-bit images, reproduced from its C source: BICUBIC (a = -0.5),
//! `reducing_gap=2.0`, 22-bit fixed-point coefficients, a horizontal then a vertical pass, each
//! rounded to 8 bits. Used by `write_image(thumbnail=...)`; the owner is `reporting/dashboard/shell.py`.

const PRECISION_BITS: u32 = 22;
const SUPPORT: f64 = 2.0;
const REDUCING_GAP: f64 = 2.0;

/// The `(w, h)` Pillow's `thumbnail((max_w, max_h))` resizes to, or `None` when no resize happens.
pub fn thumbnail_size(w: usize, h: usize, max_w: usize, max_h: usize) -> Option<(usize, usize)> {
    if max_w >= w && max_h >= h {
        return None;
    }
    let aspect = w as f64 / h as f64;
    let round_aspect = |x: f64, err: &dyn Fn(f64) -> f64| -> usize {
        let (lo, hi) = (x.floor(), x.ceil());
        (if err(hi) < err(lo) { hi } else { lo }).max(1.0) as usize
    };
    let (mut x, mut y) = (max_w, max_h);
    if x as f64 / y as f64 >= aspect {
        let yf = y as f64;
        x = round_aspect(yf * aspect, &|n| (aspect - n / yf).abs());
    } else {
        let xf = x as f64;
        y = round_aspect(xf / aspect, &|n| {
            if n == 0.0 {
                0.0
            } else {
                (aspect - xf / n).abs()
            }
        });
    }
    (x != w || y != h).then_some((x, y))
}

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Per output index: first input index and its fixed-point taps (`precompute_coeffs`).
fn coeffs(in_size: usize, in0: f64, in1: f64, out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = (in1 - in0) / out as f64;
    let filterscale = scale.max(1.0);
    let support = SUPPORT * filterscale;
    (0..out)
        .map(|xx| {
            let center = in0 + (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
            let ss = 1.0 / filterscale;
            let mut k: Vec<f64> = (xmin..xmax)
                .map(|x| bicubic((x as f64 - center + 0.5) * ss))
                .collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            let fixed = k
                .iter()
                .map(|&p| {
                    let s = p * (1i64 << PRECISION_BITS) as f64;
                    (if p < 0.0 { -0.5 + s } else { 0.5 + s }) as i32
                })
                .collect();
            (xmin, fixed)
        })
        .collect()
}

fn clip8(ss: i64) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// One axis; `along_x` selects columns (horizontal pass). `src` is `(h, w, c)` row-major.
fn pass(
    src: &[u8],
    (w, h, c): (usize, usize, usize),
    out: usize,
    k: &[(usize, Vec<i32>)],
    along_x: bool,
) -> Vec<u8> {
    let (ow, oh) = if along_x { (out, h) } else { (w, out) };
    let mut dst = vec![0u8; ow * oh * c];
    for oy in 0..oh {
        for ox in 0..ow {
            let (xmin, taps) = &k[if along_x { ox } else { oy }];
            for ch in 0..c {
                let mut ss: i64 = 1 << (PRECISION_BITS - 1);
                for (i, &t) in taps.iter().enumerate() {
                    let (sx, sy) = if along_x {
                        (xmin + i, oy)
                    } else {
                        (ox, xmin + i)
                    };
                    ss += i64::from(t) * i64::from(src[(sy * w + sx) * c + ch]);
                }
                dst[(oy * ow + ox) * c + ch] = clip8(ss);
            }
        }
    }
    dst
}

/// Pillow's `Image.reduce((fx, fy))`: the block mean in Pillow's fixed point, partial blocks at the edge.
fn reduce(
    src: &[u8],
    (w, h, c): (usize, usize, usize),
    (fx, fy): (usize, usize),
) -> (Vec<u8>, usize, usize) {
    let (ow, oh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut dst = vec![0u8; ow * oh * c];
    for oy in 0..oh {
        let (y0, y1) = (oy * fy, ((oy + 1) * fy).min(h));
        for ox in 0..ow {
            let (x0, x1) = (ox * fx, ((ox + 1) * fx).min(w));
            let n = ((x1 - x0) * (y1 - y0)) as u32;
            for ch in 0..c {
                let mut s = n / 2;
                for y in y0..y1 {
                    for x in x0..x1 {
                        s += u32::from(src[(y * w + x) * c + ch]);
                    }
                }
                // Pillow multiplies by a truncated 2^24/n (1031/9 gives 114, not 115).
                dst[(oy * ow + ox) * c + ch] =
                    ((u64::from(s) * ((1 << 24) / u64::from(n))) >> 24) as u8;
            }
        }
    }
    (dst, ow, oh)
}

fn premultiply(px: &mut [u8]) {
    for p in px.as_chunks_mut::<4>().0 {
        let a = u32::from(p[3]);
        for v in &mut p[..3] {
            let t = u32::from(*v) * a + 128;
            *v = (((t >> 8) + t) >> 8) as u8;
        }
    }
}

fn unpremultiply(px: &mut [u8]) {
    for p in px.as_chunks_mut::<4>().0 {
        let a = u32::from(p[3]);
        if a != 0 && a != 255 {
            for v in &mut p[..3] {
                *v = (255 * u32::from(*v) / a).min(255) as u8;
            }
        }
    }
}

/// Pillow's `thumbnail((max_w, max_h))` of `(h, w, c)` uint8 pixels (c = 1, 3 or 4; 4 is RGBA);
/// the pixels unchanged when Pillow would not resize. Returns `(pixels, w, h)`.
pub fn thumbnail(
    src: &[u8],
    (w, h, c): (usize, usize, usize),
    max: (usize, usize),
) -> (Vec<u8>, usize, usize) {
    let Some((tw, th)) = thumbnail_size(w, h, max.0, max.1) else {
        return (src.to_vec(), w, h);
    };
    let mut px = src.to_vec();
    if c == 4 {
        premultiply(&mut px);
    }
    // Pillow resizes RGBA through its premultiplied twin by a call that drops `reducing_gap`.
    let gap = |a: usize, b: usize| {
        if c == 4 {
            1
        } else {
            ((a as f64 / b as f64 / REDUCING_GAP) as usize).max(1)
        }
    };
    let (fx, fy) = (gap(w, tw), gap(h, th));
    let (mut iw, mut ih) = (w, h);
    let mut bx = (0.0, w as f64);
    let mut by = (0.0, h as f64);
    if fx > 1 || fy > 1 {
        (px, iw, ih) = reduce(&px, (w, h, c), (fx, fy));
        bx = (0.0, w as f64 / fx as f64);
        by = (0.0, h as f64 / fy as f64);
    }
    if tw != iw || bx.0 != 0.0 || bx.1 != tw as f64 {
        let first = coeffs(iw, bx.0, bx.1, tw);
        px = pass(&px, (iw, ih, c), tw, &first, true);
        iw = tw;
    }
    if th != ih || by.0 != 0.0 || by.1 != th as f64 {
        let second = coeffs(ih, by.0, by.1, th);
        px = pass(&px, (iw, ih, c), th, &second, false);
    }
    if c == 4 {
        unpremultiply(&mut px);
    }
    (px, tw, th)
}

#[cfg(test)]
#[path = "pil_resize_tests.rs"]
mod tests;
