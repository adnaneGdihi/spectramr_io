//! 2-D bilinear sampling on AVX2 + FMA, eight points at a time: `Taps2::new` and `Taps2::eval`
//! (`grid_sample_rows.rs`) with the same operations in the same order on every lane, so the output
//! is theirs bit for bit. The four taps are the elements at `i`, `i + 1`, `i + w`, `i + w + 1` of the
//! north-west index `i`. Eight points wholly inside the image load them as west-east pairs; any
//! other eight gather them, a tap outside masked out (never loaded) and reading 0. A NaN source coordinate makes all four weights NaN and a value that is NaN is written
//! canonical, which covers the scalar path's `nan` flag.

use super::Axis;
use super::rows::F32Parts;
use super::run::Bilinear;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Whether this path samples a plane of `plane` elements here: AVX2 and FMA, and int32 indices.
pub(super) fn usable(plane: usize) -> bool {
    plane <= i32::MAX as usize
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
}

/// The taps of eight points: the north-west index, whether every tap of every point is inside the
/// image, and each tap's gather mask and weight.
#[derive(Clone, Copy)]
struct Eight {
    i: __m256i,
    inner: bool,
    on: [__m256; 4],
    w: [__m256; 4],
}

impl Eight {
    #[inline(always)]
    fn index(&self) -> &[i32; 8] {
        // SAFETY: the same 32 bytes, read as lanes.
        unsafe { &*(&raw const self.i).cast() }
    }
}

/// Vectors of eight points whose taps are held at once (they stay in L1 beside the planes).
const HELD: usize = 16;

/// `run::Plan::sample` for a [`Bilinear`] plan made with `simd: usable(plane)`.
pub(super) fn sample<T: F32Parts>(
    plan: &Bilinear,
    g: &[f32],
    src: &[T],
    plane: usize,
    outs: &mut [&mut [T]],
) {
    let points = g.len() / 2;
    assert!(plan.simd && plane == plan.w * plan.ay.n && plan.ax.n == plan.w);
    assert!(src.len() >= outs.len() * plane && outs.iter().all(|o| o.len() == points));
    // SAFETY: `simd` is `usable`, so AVX2 and FMA are present and an index fits an int32; the
    // lengths were just checked.
    unsafe { run(plan, g, src, plane, outs) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run<T: F32Parts>(
    plan: &Bilinear,
    g: &[f32],
    src: &[T],
    plane: usize,
    outs: &mut [&mut [T]],
) {
    let (whole, rest) = g.as_chunks::<16>();
    let mut held = [MaybeUninit::<Eight>::uninit(); HELD];
    for (b, block) in whole.chunks(HELD).enumerate() {
        for (h, g) in held.iter_mut().zip(block) {
            h.write(taps(plan, g));
        }
        for (ch, o) in outs.iter_mut().enumerate() {
            let p = src[ch * plane..].as_ptr();
            let o = o[8 * HELD * b..][..8 * block.len()].as_chunks_mut::<8>().0;
            for (h, o) in held.iter().zip(o) {
                // SAFETY: `block` filled this entry; a live tap lies in the plane at `p`.
                unsafe { eval(h.assume_init_ref(), p, plan.w, o) };
            }
        }
    }
    if !rest.is_empty() {
        let mut last = [0f32; 16];
        last[..rest.len()].copy_from_slice(rest);
        let (t, at, m) = (taps(plan, &last), 8 * whole.len(), rest.len() / 2);
        for (ch, o) in outs.iter_mut().enumerate() {
            let mut v = [T::default(); 8];
            // SAFETY: a live tap lies in the plane at this pointer.
            unsafe { eval(&t, src[ch * plane..].as_ptr(), plan.w, &mut v) };
            o[at..].copy_from_slice(&v[..m]);
        }
    }
}

/// `Axis::source`. Adding -0 to a product in one rounding leaves the product.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn source(ax: Axis, g: __m256) -> __m256 {
    let bias = if ax.shift { -0.5 } else { -0.0 };
    let g1 = _mm256_add_ps(g, _mm256_set1_ps(1.0));
    let x = _mm256_fmadd_ps(g1, _mm256_set1_ps(ax.scale), _mm256_set1_ps(bias));
    match ax.clamp {
        // `max` returns its second operand for a NaN, as the border rule does.
        Some(hi) => _mm256_min_ps(_mm256_max_ps(x, _mm256_setzero_ps()), _mm256_set1_ps(hi)),
        None => x,
    }
}

/// `Axis::at`: the sign bit of a lane is set where `i` is outside the axis (`i < 0`, or
/// `n - 1 - i < 0`). A coordinate past int32 converts to `i32::MIN`, which is outside, as is its
/// successor.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn outside(i: __m256i, n: usize) -> __m256i {
    _mm256_or_si256(i, _mm256_sub_epi32(_mm256_set1_epi32(n as i32 - 1), i))
}

/// The gather mask (its sign bits) of a tap whose column and row are [`outside`] nowhere.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn live(column: __m256i, row: __m256i) -> __m256 {
    let out = _mm256_or_si256(column, row);
    _mm256_castsi256_ps(_mm256_xor_si256(out, _mm256_set1_epi32(-1)))
}

/// `Taps2::new` of the eight `(x, y)` pairs of `g`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn taps(plan: &Bilinear, g: &[f32; 16]) -> Eight {
    // SAFETY: both loads lie in `g`.
    let (a, b) = unsafe {
        (
            _mm256_loadu_ps(g.as_ptr()),
            _mm256_loadu_ps(g.as_ptr().add(8)),
        )
    };
    // [p0 p1 p4 p5 | p2 p3 p6 p7] per component, then put back in order.
    let order = |v: __m256| _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xD8));
    let x = source(plan.ax, order(_mm256_shuffle_ps(a, b, 0x88)));
    let y = source(plan.ay, order(_mm256_shuffle_ps(a, b, 0xDD)));
    let (xw, yn) = (_mm256_floor_ps(x), _mm256_floor_ps(y));
    let (we, ns) = (_mm256_sub_ps(x, xw), _mm256_sub_ps(y, yn));
    let one = _mm256_set1_ps(1.0);
    let (e, s) = (_mm256_sub_ps(one, we), _mm256_sub_ps(one, ns));
    let (ix, iy) = (_mm256_cvttps_epi32(xw), _mm256_cvttps_epi32(yn));
    let next = |i| _mm256_add_epi32(i, _mm256_set1_epi32(1));
    let (cw, ce) = (outside(ix, plan.ax.n), outside(next(ix), plan.ax.n));
    let (cn, cs) = (outside(iy, plan.ay.n), outside(next(iy), plan.ay.n));
    let any = _mm256_or_si256(_mm256_or_si256(cw, ce), _mm256_or_si256(cn, cs));
    Eight {
        i: _mm256_add_epi32(_mm256_mullo_epi32(iy, _mm256_set1_epi32(plan.w as i32)), ix),
        inner: _mm256_movemask_ps(_mm256_castsi256_ps(any)) == 0,
        on: [live(cw, cn), live(ce, cn), live(cw, cs), live(ce, cs)],
        w: [
            _mm256_mul_ps(s, e),
            _mm256_mul_ps(s, we),
            _mm256_mul_ps(ns, e),
            _mm256_mul_ps(ns, we),
        ],
    }
}

/// `F32Parts::gather` of eight points from the plane at `p`, `w` elements a row.
///
/// # Safety
/// Every element a live tap of `t` names is readable from `p`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval<T: F32Parts>(t: &Eight, p: *const T, w: usize, o: &mut [T; 8]) {
    let (north, south) = (p, p.wrapping_add(w));
    let o = o.as_mut_ptr().cast::<f32>();
    // SAFETY: the caller's contract; `o` holds `8 T::PARTS` floats.
    unsafe {
        if T::PARTS == 1 {
            let ([nw, ne], [sw, se]) = if t.inner {
                (pairs(t, north.cast()), pairs(t, south.cast()))
            } else {
                let (nw, ne) = (t.on[0], t.on[1]);
                let (sw, se) = (t.on[2], t.on[3]);
                (
                    gathers(t, north.cast(), nw, ne),
                    gathers(t, south.cast(), sw, se),
                )
            };
            _mm256_storeu_ps(o, chain([nw, ne, sw, se], t.w));
            return;
        }
        for half in 0..2 {
            let ([nw, ne], [sw, se]) = if t.inner {
                (
                    complex_pairs(t, half, north.cast()),
                    complex_pairs(t, half, south.cast()),
                )
            } else {
                let (nw, ne) = (t.on[0], t.on[1]);
                let (sw, se) = (t.on[2], t.on[3]);
                (
                    complex_gathers(t, half, north.cast(), nw, ne),
                    complex_gathers(t, half, south.cast(), sw, se),
                )
            };
            let w = [
                twice(t.w[0], half),
                twice(t.w[1], half),
                twice(t.w[2], half),
                twice(t.w[3], half),
            ];
            _mm256_storeu_ps(o.add(8 * half), chain([nw, ne, sw, se], w));
        }
    }
}

/// The west and east taps of one row, all inside: each point's two neighbours are one 64-bit load,
/// which costs less than two gathers.
///
/// # Safety
/// `t.inner`, and every tap of the row at `p` is readable.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn pairs(t: &Eight, p: *const f32) -> [__m256; 2] {
    let i = t.index();
    // SAFETY: the caller's contract.
    unsafe {
        let two = |a: usize, b: usize| {
            let at = |k: usize| p.add(i[k] as usize).cast::<f64>().read_unaligned();
            _mm_castpd_ps(_mm_set_pd(at(b), at(a)))
        };
        let (a, b) = (
            _mm256_set_m128(two(4, 5), two(0, 1)),
            _mm256_set_m128(two(6, 7), two(2, 3)),
        );
        [_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xDD)]
    }
}

/// [`pairs`] of four complex points, `half` 0 or 1.
///
/// # Safety
/// As [`pairs`].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_pairs(t: &Eight, half: usize, p: *const [f32; 2]) -> [__m256; 2] {
    let i = t.index();
    // SAFETY: the caller's contract.
    unsafe {
        let two = |a: usize, b: usize| {
            _mm256_loadu2_m128d(
                p.add(i[4 * half + b] as usize).cast(),
                p.add(i[4 * half + a] as usize).cast(),
            )
        };
        let (a, b) = (two(0, 2), two(1, 3));
        [
            _mm256_castpd_ps(_mm256_unpacklo_pd(a, b)),
            _mm256_castpd_ps(_mm256_unpackhi_pd(a, b)),
        ]
    }
}

/// The west and east taps of one row, a lane whose mask is clear reading 0 without a load.
///
/// # Safety
/// Every tap of the row at `p` whose mask is set is readable.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn gathers(t: &Eight, p: *const f32, west: __m256, east: __m256) -> [__m256; 2] {
    let zero = _mm256_setzero_ps();
    // SAFETY: the caller's contract.
    unsafe {
        [
            _mm256_mask_i32gather_ps::<4>(zero, p, t.i, west),
            _mm256_mask_i32gather_ps::<4>(zero, p.wrapping_add(1), t.i, east),
        ]
    }
}

/// [`gathers`] of four complex points, `half` 0 or 1.
///
/// # Safety
/// As [`gathers`].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn complex_gathers(
    t: &Eight,
    half: usize,
    p: *const [f32; 2],
    west: __m256,
    east: __m256,
) -> [__m256; 2] {
    let zero = _mm256_setzero_pd();
    let i = if half == 0 {
        _mm256_castsi256_si128(t.i)
    } else {
        _mm256_extracti128_si256::<1>(t.i)
    };
    let (west, east) = (
        _mm256_castps_pd(twice(west, half)),
        _mm256_castps_pd(twice(east, half)),
    );
    // SAFETY: the caller's contract.
    unsafe {
        [
            _mm256_castpd_ps(_mm256_mask_i32gather_pd::<8>(zero, p.cast(), i, west)),
            _mm256_castpd_ps(_mm256_mask_i32gather_pd::<8>(
                zero,
                p.wrapping_add(1).cast(),
                i,
                east,
            )),
        ]
    }
}

/// Lanes `4 half ..` of `v`, each twice: a point's value for both parts of its element.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn twice(v: __m256, half: usize) -> __m256 {
    let lanes = if half == 0 {
        _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)
    } else {
        _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)
    };
    _mm256_permutevar8x32_ps(v, lanes)
}

/// `Taps2::eval`'s fused chain, a NaN canonical.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn chain(t: [__m256; 4], w: [__m256; 4]) -> __m256 {
    let v = _mm256_fmadd_ps(t[1], w[1], _mm256_mul_ps(t[0], w[0]));
    let v = _mm256_fmadd_ps(t[3], w[3], _mm256_fmadd_ps(t[2], w[2], v));
    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v);
    _mm256_blendv_ps(v, _mm256_set1_ps(f32::NAN), nan)
}
