//! The `repetitions_x_contrasts` member of `m4raw_group` through its heads (M8d-2): `input`,
//! `target` and `noise_power` are bitwise the family's arithmetic before M8d-2 under single,
//! double, half and header precision, on sub-pixel, zero and offset fits over partly acquired
//! k-space; no private key survives; the head order is pinned (moving before the noise power moves
//! `noise_power`, combining before the move fails).

use super::super::coils::kspace::image_rss;
use super::super::core::dtype::{DType, as_bytes};
use super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::core::strided::View;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::index::Entry as IndexEntry;
use super::super::datasets::item::Item;
use super::super::datasets::sources::parse_with_heads;
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::shift::fourier_shift;
use super::super::sample::Array;
use super::super::sample::Meta;
use super::super::sample::array::PlaneElem;
use super::super::sample::cast_held::as_float;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::subject::Entry;
use super::heads::Heads;
use num_complex::Complex;
use std::path::PathBuf;

const COILS: [usize; 3] = [2, 3, 4];
const SLICES: usize = 2;
const SIGMA: [f64; 6] = [0.5, 0.25, 3.0, 1.5, 9.0, 4.5];
/// Per contrast `(dy, dx, slice offset)`: sub-pixel, none, and whole-and-sub-pixel with an offset.
const FITS: [f64; 9] = [0.5, -1.25, 0.0, 0.0, 0.0, 0.0, 2.0, 0.75, 1.0];

/// Repetition file `f`'s slice `s` `(C, 4, 6)`; every third column is not acquired.
fn slice(f: usize, s: usize) -> Vec<Complex<f64>> {
    let c = COILS[f / 2];
    (0..c * 4 * 6)
        .map(|i| {
            if i % 6 % 3 == 2 {
                return Complex::new(0.0, 0.0);
            }
            let t = (i * 7 + f * 13 + s * 29) as f64;
            Complex::new((t * 0.37).sin() * 300.0, (t * 0.11).cos() * 170.0 - 9.0)
        })
        .collect()
}

fn files(tag: &str, dt: DType) -> Vec<String> {
    let d: PathBuf =
        std::env::temp_dir().join(format!("spectramr_m8d2_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    (0..6)
        .map(|f| {
            let p = d.join(format!("r{f}.h5"));
            let k: Vec<Complex<f64>> = (0..SLICES).flat_map(|s| slice(f, s)).collect();
            let shape = vec![SLICES, COILS[f / 2], 4, 6];
            let narrow: Vec<Complex<f32>> = k
                .iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            let v = match dt {
                DType::C64 => View::contiguous(as_bytes(&narrow), shape, 8),
                _ => View::contiguous(as_bytes(&k), shape, 16),
            }
            .unwrap();
            let ds = Dataset {
                name: "kspace",
                view: &v,
                dtype: dt,
                big: false,
                storage: Storage::Contiguous,
            };
            write(std::fs::File::create(&p).unwrap(), &[ds], &[], 1).unwrap();
            p.to_string_lossy().into_owned()
        })
        .collect()
}

fn entry(paths: &[String]) -> IndexEntry {
    let mut e = IndexEntry::new(paths[0].clone(), Some(1));
    let roles = ["T1", "T1", "T2", "T2", "FLAIR", "FLAIR"];
    e.links = roles
        .iter()
        .zip(paths)
        .map(|(r, p)| ((*r).into(), p.clone()))
        .collect();
    let floats = |shape: Vec<usize>, v: &[f64]| Meta::Floats {
        shape,
        values: v.to_vec(),
        f32: false,
    };
    e.derived = vec![
        ("fits".into(), floats(vec![3, 3], &FITS)),
        ("sigma_root".into(), floats(vec![6], &SIGMA)),
    ];
    e.meta = vec![
        ("subject_index".into(), Meta::Int(0)),
        ("slice_index".into(), Meta::Int(1)),
    ];
    e
}

fn options(precision: &str) -> Vec<(String, Meta)> {
    vec![
        ("precision".to_owned(), Meta::Str(precision.into())),
        ("compute".to_owned(), Meta::None),
        ("pairs".to_owned(), Meta::Str("first".into())),
        (
            "group".to_owned(),
            Meta::Str("repetitions_x_contrasts".into()),
        ),
    ]
}

/// The family's `image` before M8d-2 on file `f` held as `T`, then the head's RSS and division.
fn before<T>(f: usize, file: DType, plan: &PrecisionPlan) -> (Vec<u8>, f64)
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: PlaneElem,
{
    let (j, c) = (f / 2, COILS[f / 2]);
    let fit = &FITS[3 * j..3 * j + 3];
    let read = slice(f, 1 - fit[2] as usize)
        .into_iter()
        .map(|z| match file {
            DType::C64 => Complex::new(z.re as f32 as f64, z.im as f32 as f64),
            _ => z,
        });
    let mut z: Vec<Complex<T>> = read
        .map(|z| Complex::new(<T as Real>::from_f64(z.re), <T as Real>::from_f64(z.im)))
        .collect();
    let (h, w) = (4, 6);
    let mut hit = 0usize;
    for p in 0..h * w {
        let mut sum = T::ZERO;
        for coil in 0..c {
            let v = z[coil * h * w + p];
            sum = sum + <T as Real>::hypot(v.re, v.im);
        }
        hit += usize::from(sum > T::ZERO);
    }
    let acquired = hit as f32 / (h * w) as f32;
    if fit[0] != 0.0 || fit[1] != 0.0 {
        fft2c(&mut z, (h, w, 1), Dir::Inverse, 1).unwrap();
        fourier_shift(&mut z, (h, w), &vec![(fit[0] as f32, fit[1] as f32); c], 1).unwrap();
        fft2c(&mut z, (h, w, 1), Dir::Forward, 1).unwrap();
    }
    let rss = image_rss(&z, [c, h, w, 1], 1, 1).unwrap();
    let d = <T as Real>::from_f64(SIGMA[f]);
    let v: Vec<T> = rss.into_iter().map(|v| v / d).collect();
    let bytes = as_float(Array::owned(&[1, h, w, 1], v).unwrap(), plan)
        .unwrap()
        .bytes()
        .to_vec();
    (bytes, f64::from((f64::from(acquired) * c as f64) as f32))
}

fn image_bytes(item: &Item, k: &str) -> Vec<u8> {
    match item.subject.get(k) {
        Some(Entry::Image(im)) => im.data().bytes().to_vec(),
        _ => panic!("{k} is not an image"),
    }
}

fn noise_power(item: &Item) -> Vec<u64> {
    match item.subject.get("noise_power") {
        Some(Entry::Meta(Meta::Floats { shape, values, f32 })) => {
            assert!(*f32 && shape == &[3]);
            values.iter().map(|v| v.to_bits()).collect()
        }
        other => panic!("noise_power is {other:?}"),
    }
}

/// Item 1 with the member's heads applied in the order `perm` gives.
fn permuted(tag: &str, precision: &str, file: DType, perm: [usize; 4]) -> Result<Item, String> {
    let e = entry(&files(tag, file));
    let (family, given) = parse_with_heads("m4raw_group", &options(precision)).unwrap();
    let given = perm.iter().map(|&i| given[i].clone()).collect();
    let heads = Heads::build("m4raw_group", &given).unwrap();
    let key: Key = Err(Missing::Scope);
    let mut item = family.item(1, &e, &key).unwrap();
    heads.apply(&mut item, &key).map_err(|x| x.to_string())?;
    Ok(item)
}

#[test]
fn the_moves_and_noise_power_are_bitwise_the_familys_under_every_precision() {
    let cases = [
        ("single", DType::C64, DType::C64),
        ("double", DType::C64, DType::C128),
        ("half", DType::C64, DType::C64),
        ("header", DType::C64, DType::C64),
        ("header", DType::C128, DType::C128),
    ];
    for (precision, file, held) in cases {
        let tag = format!("{precision}_{}", file.name());
        let item = permuted(&tag, precision, file, [0, 1, 2, 3]).unwrap();
        let plan = PrecisionPlan::named(precision, None).unwrap();
        let rep = |f| match held {
            DType::C64 => before::<f32>(f, file, &plan),
            _ => before::<f64>(f, file, &plan),
        };
        let (mut input, mut target, mut power) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..3 {
            input.extend(rep(2 * j).0);
            let (t, p) = rep(2 * j + 1);
            target.extend(t);
            power.push(p.to_bits());
        }
        assert_eq!(image_bytes(&item, "input"), input, "{tag}");
        assert_eq!(image_bytes(&item, "target"), target, "{tag}");
        assert_eq!(noise_power(&item), power, "{tag}");
        assert!(
            power.iter().any(|p| f64::from_bits(*p).fract() != 0.0),
            "partly acquired"
        );
        let left: Vec<&str> = item.subject.keys().filter(|k| k.starts_with('_')).collect();
        assert!(left.is_empty(), "{tag}: private keys left: {left:?}");
        let order: Vec<&str> = item.order.iter().map(String::as_str).collect();
        let owner = [
            "input",
            "target",
            "noise_power",
            "subject_index",
            "slice_index",
        ];
        assert_eq!(order, owner, "{tag}");
    }
}

#[test]
fn moving_before_the_noise_power_moves_it_and_combining_first_fails() {
    let declared = permuted("order", "single", DType::C64, [0, 1, 2, 3]).unwrap();
    let swapped = permuted("order", "single", DType::C64, [1, 0, 2, 3]).unwrap();
    assert_eq!(
        image_bytes(&swapped, "input"),
        image_bytes(&declared, "input")
    );
    assert_ne!(noise_power(&swapped), noise_power(&declared));
    let err = permuted("order", "single", DType::C64, [0, 2, 1, 3]).unwrap_err();
    assert!(err.contains("must be complex k-space"), "{err}");
}
