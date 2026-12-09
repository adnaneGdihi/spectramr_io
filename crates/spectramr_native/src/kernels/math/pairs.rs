//! Planar real/imaginary runs and interleaved complex values: the two directions of the plane's
//! complex encodings (`sample::layout` re-exports them). Pure data movement, bitwise.

use num_complex::Complex;

/// Every `plane`-long run of complex `src` becomes a real run then an imaginary run of `dst`,
/// each element through `f`. The caller checks `dst.len() == 2 * src.len()`.
pub fn split_pairs<S: Copy, D>(
    src: &[Complex<S>],
    plane: usize,
    dst: &mut [D],
    f: impl Fn(S) -> D,
) {
    if plane == 0 {
        return;
    }
    for (z, out) in src.chunks_exact(plane).zip(dst.chunks_exact_mut(2 * plane)) {
        let (re, im) = out.split_at_mut(plane);
        for ((r, i), v) in re.iter_mut().zip(im.iter_mut()).zip(z) {
            *r = f(v.re);
            *i = f(v.im);
        }
    }
}

/// The inverse of [`split_pairs`]: each real run and the imaginary run after it form one complex
/// run of `dst`. The caller checks `src.len() == 2 * dst.len()`.
pub fn join_pairs<S: Copy, D>(src: &[S], plane: usize, dst: &mut [Complex<D>], f: impl Fn(S) -> D) {
    if plane == 0 {
        return;
    }
    for (pair, out) in src.chunks_exact(2 * plane).zip(dst.chunks_exact_mut(plane)) {
        let (re, im) = pair.split_at(plane);
        for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
            *o = Complex::new(f(r), f(i));
        }
    }
}
