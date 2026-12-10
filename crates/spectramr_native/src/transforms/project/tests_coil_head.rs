use super::super::super::super::coils::kspace::{Pairing, coil_rss, rss_to_kspace};
use super::super::super::super::core::dtype::DType;
use super::super::super::super::core::error::Error;
use super::super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::super::kernels::math::Real;
use super::super::super::super::kernels::math::elem::Elem;
use super::super::super::super::sample::array::PlaneElem;
use super::super::super::super::sample::layout::channel_stacked_array;
use super::super::super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx};
use super::super::coil_head::{CoilHead, HeadMode, Served, apply};
use super::super::coil_head_axes::Axes;
use num_complex::Complex;

type C = Complex<f32>;

fn single() -> PrecisionPlan {
    PrecisionPlan::new(Mode::parse("single").unwrap(), None).unwrap()
}

/// `(C, H, W, D)` complex64 with distinct values.
fn coils(c: usize, d: usize) -> Array<'static> {
    let n = c * 4 * 6 * d;
    let v: Vec<C> = (0..n)
        .map(|i| C::new((i as f32 * 0.31).sin(), (i as f32 * 0.17).cos()))
        .collect();
    Array::owned(&[c, 4, 6, d], v).unwrap()
}

#[test]
fn unknown_modes_and_plan_axes_raise_the_owners_errors() {
    let p = Pairing::SliceInterleave;
    let e = HeadMode::parse("sum", p).unwrap_err();
    assert!(matches!(e, Error::Value(ref m) if m.contains("Unknown coil_processing_mode: sum")));
    assert!(Axes::parse("rss", "nowhere", "complex", p).is_err());
    assert!(Axes::parse("rss", "image", "bytes", p).is_err());
    assert!(Axes::parse("sense", "kspace", "magnitude", p).is_ok());
}

#[test]
fn flatten_stacks_re_im_per_coil_and_none_passes() {
    let a = coils(2, 1);
    let src = a.view::<C>().unwrap().to_vec();
    let kept = apply(a.clone(), HeadMode::None, true, &single()).unwrap();
    assert_eq!(kept.view::<C>().unwrap(), src.as_slice());
    let out = apply(a, HeadMode::Flatten, true, &single()).unwrap();
    assert_eq!((out.dtype(), out.shape()), (DType::F32, &[4, 4, 6, 1][..]));
    let v = out.view::<f32>().unwrap();
    let plane = 24;
    assert_eq!(
        v[..plane],
        src[..plane].iter().map(|z| z.re).collect::<Vec<_>>()[..]
    );
    assert_eq!(
        v[plane..2 * plane],
        src[..plane].iter().map(|z| z.im).collect::<Vec<_>>()[..]
    );
}

#[test]
fn magnitude_and_rss_image_are_coil_roots_and_rss_pairs_even_volumes() {
    let a = coils(3, 4);
    let src = a.view::<C>().unwrap().to_vec();
    let m = apply(a.clone(), HeadMode::Magnitude, false, &single()).unwrap();
    assert_eq!(m.shape(), &[1, 4, 6, 4]);
    let post = 96;
    let want0 = (0..3).map(|c| src[c * post].norm_sqr()).sum::<f32>().sqrt();
    assert!((m.view::<f32>().unwrap()[0] - want0).abs() < 1e-6);
    let paired = apply(
        a.clone(),
        HeadMode::Rss(Pairing::SliceInterleave),
        true,
        &single(),
    )
    .unwrap();
    assert_eq!(paired.shape(), &[2, 4, 6, 2]);
    let kept = apply(a, HeadMode::Rss(Pairing::ZeroImag), true, &single()).unwrap();
    assert_eq!(kept.shape(), &[2, 4, 6, 4]);
}

#[test]
fn real_input_reads_even_channels_as_pairs_and_odd_as_channels() {
    let even = Array::owned(&[2, 2, 2, 1], vec![3f32, 0., 0., 0., 4., 0., 0., 0.]).unwrap();
    let m = apply(even, HeadMode::Magnitude, false, &single()).unwrap();
    assert_eq!(m.view::<f32>().unwrap()[0], 5.0);
    let odd = Array::owned(&[1, 2, 2, 1], vec![-2f32, 0., 0., 0.]).unwrap();
    let kept = apply(odd, HeadMode::Magnitude, false, &single()).unwrap();
    assert_eq!(kept.view::<f32>().unwrap()[0], -2.0);
}

#[test]
fn a_plan_combines_in_its_domain_and_refuses_real_kspace_in_the_image_domain() {
    let p = Axes::parse("rss", "source", "magnitude", Pairing::SliceInterleave).unwrap();
    let out = apply(coils(2, 1), HeadMode::Axes(p), true, &single()).unwrap();
    assert_eq!((out.dtype(), out.shape()), (DType::F32, &[1, 4, 6, 1][..]));
    let p = Axes::parse("rss", "kspace", "real_interleaved", Pairing::ZeroImag).unwrap();
    let out = apply(coils(2, 2), HeadMode::Axes(p), true, &single()).unwrap();
    assert_eq!(out.shape(), &[2, 4, 6, 2]);
    let real = Array::owned(&[3, 4, 6, 1], vec![1f32; 72]).unwrap();
    let p = Axes::parse("rss", "image", "magnitude", Pairing::SliceInterleave).unwrap();
    let e = apply(real, HeadMode::Axes(p), true, &single()).unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)));
}

/// The image-domain RSS as computed before the FFT ran in place: a copy, `ifft2c`, the coil RSS.
fn copied_rss<T: FftReal + Real>(k: &[Complex<T>], s: [usize; 4]) -> Vec<T>
where
    Complex<T>: Elem<R = T>,
{
    let mut img = k.to_vec();
    fft2c(&mut img, (s[1], s[2], s[3]), Dir::Inverse, 1).unwrap();
    coil_rss(&img, s[0], T::ZERO, 1).unwrap()
}

/// fastMRI's `rss_image` and `rss` and BART's composable image-domain combine, on the owned
/// buffer, against [`copied_rss`] byte for byte.
fn owned_matches_copied<T: FftReal + Real + PlaneElem>(a: Array<'static>, plan: &PrecisionPlan)
where
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let s = [3, 4, 6, 2];
    let want = copied_rss(a.view::<Complex<T>>().unwrap(), s);
    let bytes = |x: Array<'_>| x.bytes().to_vec();
    let one = Array::owned(&[1, 4, 6, 2], want.clone()).unwrap();
    let got = apply(a.clone(), HeadMode::RssImage, true, plan).unwrap();
    assert_eq!(bytes(got), bytes(one.clone()));
    let p = Axes::parse("rss", "image", "complex", Pairing::SliceInterleave).unwrap();
    let got = apply(a.clone(), HeadMode::Axes(p), true, plan).unwrap();
    assert_eq!(bytes(got), bytes(one));
    let (k, shape) = rss_to_kspace(want, s, Pairing::ZeroImag, 1).unwrap();
    let got = apply(a, HeadMode::Rss(Pairing::ZeroImag), true, plan).unwrap();
    assert_eq!(
        bytes(got),
        bytes(channel_stacked_array(&k, &shape).unwrap())
    );
}

#[test]
fn the_in_place_fft_is_the_copying_path_byte_for_byte_in_f32_and_f64() {
    owned_matches_copied::<f32>(coils(3, 2), &single());
    let wide: Vec<Complex<f64>> = coils(3, 2)
        .view::<C>()
        .unwrap()
        .iter()
        .map(|z| Complex::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let double = PrecisionPlan::new(Mode::parse("double").unwrap(), None).unwrap();
    owned_matches_copied::<f64>(Array::owned(&[3, 4, 6, 2], wide).unwrap(), &double);
}

/// Planted: an `image` key on the item flips only a `by_image_key` head to the image path; a
/// `kspace` head stays on k-space and an `image` head on the image path whatever the item holds.
#[test]
fn the_declared_domain_decides_and_an_image_key_on_the_item_does_not() {
    let p = Axes::parse("rss", "image", "complex", Pairing::SliceInterleave).unwrap();
    let run = |served: Served, with_image: bool| -> Vec<u8> {
        let img = Image::held(coils(2, 1), [[0.0; 4]; 4], Kind::Scalar, Domain::KSpace).unwrap();
        let mut s = Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap();
        if with_image {
            s.insert("image".into(), Entry::Meta(Meta::None));
        }
        let head = CoilHead {
            mode: HeadMode::Axes(p),
            keys: vec!["input".into()],
            served,
            plan: single(),
            phase_ref: None,
            divisors: Vec::new(),
            layout_key: None,
        };
        let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
        head.apply(&mut s, &mut ctx).unwrap();
        s.image("input").unwrap().data().bytes().to_vec()
    };
    let kspace = run(Served::KSpace, false);
    assert_eq!(run(Served::KSpace, true), kspace);
    let by_key = || Served::ByImageKey("image".into());
    assert_eq!(run(by_key(), false), kspace);
    let image = run(by_key(), true);
    assert_ne!(image, kspace);
    assert_eq!(run(Served::Image, false), image);
    assert_eq!(run(Served::Image, true), image);
}

#[test]
fn held_casts_floats_integers_and_complex_and_raises_on_every_other_pair() {
    use super::super::super::super::sample::cast_held::held;
    let ints = || Array::owned(&[2], vec![1i16, 2]).unwrap();
    assert_eq!(held(ints(), DType::I16).unwrap().dtype(), DType::I16);
    let f = held(ints(), DType::F32).unwrap();
    assert_eq!(f.view::<f32>().unwrap(), &[1.0, 2.0]);
    assert!(matches!(
        held(ints(), DType::C64).unwrap_err(),
        Error::Type(_)
    ));
    let z = Array::owned(&[1], vec![C::new(1.0, 2.0)]).unwrap();
    assert!(matches!(
        held(z.clone(), DType::F32).unwrap_err(),
        Error::Type(_)
    ));
    let wide = held(z, DType::C128).unwrap();
    assert_eq!(
        wide.view::<Complex<f64>>().unwrap(),
        &[Complex::new(1.0, 2.0)]
    );
    let f = Array::owned(&[1], vec![1.5f32]).unwrap();
    assert!(matches!(
        held(f.clone(), DType::C64).unwrap_err(),
        Error::Type(_)
    ));
    assert_eq!(held(f, DType::F64).unwrap().view::<f64>().unwrap(), &[1.5]);
}
