use super::super::kernels::math::elementwise::CHUNK;
use super::super::kernels::math::gather::gather_bytes;
use super::super::kernels::math::pad::PadMode;
use super::super::rng::Stream;
use super::intensity::{add_noise, bias_field, gamma, multiply_field, znorm};
use super::spatial::{crop, flip, out_shape, pad};

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn run(maps: &[Vec<isize>], shape: &[usize], src: &[f32], threads: usize) -> Vec<f32> {
    let n: usize = out_shape(maps).iter().product();
    let mut dst = vec![0u8; n * 4];
    gather_bytes(
        &bytes(src),
        4,
        shape,
        maps,
        &0f32.to_ne_bytes(),
        &mut dst,
        threads,
    )
    .unwrap();
    floats(&dst)
}

#[test]
fn crop_keeps_ini_to_fin_of_each_spatial_axis() {
    let shape = [1, 3, 4, 2];
    let maps = crop(&shape, [1, 0, 1], [3, 2, 2]).unwrap();
    assert_eq!(out_shape(&maps), vec![1, 2, 2, 1]);
    // (x, y, z) -> x * 8 + y * 2 + z
    assert_eq!(
        run(&maps, &shape, &ramp(24), 1),
        vec![9.0, 11.0, 17.0, 19.0]
    );
}

#[test]
fn pad_writes_zeros_around_and_flip_reverses() {
    let shape = [1, 2, 1, 1];
    let maps = pad(&shape, [1, 2, 0, 0, 0, 0], PadMode::Constant).unwrap();
    assert_eq!(
        run(&maps, &shape, &[5.0, 6.0], 1),
        vec![0.0, 5.0, 6.0, 0.0, 0.0]
    );
    let maps = flip(&[1, 3, 1, 1], &[0]).unwrap();
    assert_eq!(
        run(&maps, &[1, 3, 1, 1], &[1.0, 2.0, 3.0], 1),
        vec![3.0, 2.0, 1.0]
    );
    assert!(flip(&[1, 3, 1, 1], &[3]).is_err());
}

#[test]
fn gather_is_independent_of_the_thread_count_and_of_element_size() {
    let shape = [2, 64, 64, 33];
    let src = ramp(2 * 64 * 64 * 33);
    let maps = flip(&shape, &[0, 2]).unwrap();
    assert_eq!(run(&maps, &shape, &src, 1), run(&maps, &shape, &src, 5));
    let wide: Vec<u8> = src
        .iter()
        .flat_map(|x| f64::from(*x).to_ne_bytes())
        .collect();
    let mut out = vec![0u8; wide.len()];
    gather_bytes(&wide, 8, &shape, &maps, &[0; 8], &mut out, 3).unwrap();
    let back: Vec<f32> = out
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_ne_bytes(*c) as f32)
        .collect();
    assert_eq!(back, run(&maps, &shape, &src, 1));
    assert!(gather_bytes(&wide, 3, &shape, &maps, &[0; 3], &mut out, 1).is_err());
}

#[test]
fn znorm_gives_zero_mean_unit_unbiased_std_and_refuses_constant_input() {
    let x = ramp(10);
    let mut out = vec![0f32; 10];
    assert!(znorm(&x, None, None, &mut out, 1).unwrap());
    let m: f64 = out.iter().map(|v| f64::from(*v)).sum::<f64>() / 10.0;
    let s = (out.iter().map(|v| (f64::from(*v) - m).powi(2)).sum::<f64>() / 9.0).sqrt();
    assert!(m.abs() < 1e-6 && (s - 1.0).abs() < 1e-6);
    assert!(!znorm(&[2f32; 4], None, None, &mut [0f32; 4], 1).unwrap());
    let mut zeros = [1f32; 4];
    assert!(znorm(&[2f32; 4], None, Some(1e-8), &mut zeros, 1).unwrap());
    assert_eq!(zeros, [0f32; 4]);
    let mask = [1u8, 1, 0, 0];
    let mut o = [0f32; 4];
    assert!(znorm(&[0.0, 2.0, 7.0, 9.0], Some(&mask), None, &mut o, 1).unwrap());
    assert_eq!(o[0], -std::f32::consts::FRAC_1_SQRT_2);
}

#[test]
fn gamma_keeps_signs_and_inverts() {
    let x = [-4.0f32, 4.0, 9.0, 16.0];
    let mut o = [0f32; 4];
    gamma(&x, 2, &[0.5, 0.5], false, &mut o, 1).unwrap();
    assert_eq!(o, [-2.0, 2.0, 3.0, 4.0]);
    gamma(&o.clone(), 2, &[0.5, 0.5], true, &mut o, 1).unwrap();
    assert_eq!(&o[2..], &[3.0 * 3f32.sqrt(), 8.0]);
}

#[test]
fn noise_is_the_streams_normal_at_each_index_after_its_float32_roundings() {
    let s = Stream::from_seed(7);
    let n = 3 * CHUNK + 5;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut z = vec![0f32; n];
    s.fill_normal_f32(0, &mut z).unwrap();
    let mut one = vec![0f64; n];
    add_noise(&x, &s, 0.5, 3.0, false, &mut one, 1).unwrap();
    for i in [0, 1, CHUNK, n - 1] {
        assert_eq!(one[i], x[i] + f64::from(z[i] * 3.0 + 0.5));
    }
    let mut four = vec![0f64; n];
    add_noise(&x, &s, 0.5, 3.0, false, &mut four, 4).unwrap();
    assert_eq!(one, four);
    let mut back = vec![0f64; n];
    add_noise(&one, &s, 0.5, 3.0, true, &mut back, 2).unwrap();
    assert!(back.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-9));
}

#[test]
fn bias_field_of_order_zero_is_the_exponential_of_its_coefficient() {
    let f = bias_field([2, 3, 1], 0, &[0.25], false).unwrap();
    assert!(f.iter().all(|&v| v == 0.25f64.exp() as f32));
    assert_eq!(
        bias_field([2, 2, 2], 1, &[0.0; 4], true).unwrap(),
        vec![1.0; 8]
    );
    assert!(bias_field([2, 2, 2], 1, &[0.0; 3], false).is_err());
    let mut o = [0f32; 12];
    multiply_field(&[2.0f32; 12], &f, &mut o, 1).unwrap();
    assert!(o.iter().all(|&v| v == 2.0 * f[0]));
}

#[test]
fn rescale_is_independent_of_the_thread_count() {
    use super::rescale::rescale;
    let n = 3 << 18;
    let mut x = vec![0f32; n];
    Stream::from_seed(3).fill_normal_f32(0, &mut x).unwrap();
    let mask: Vec<u8> = (0..n).map(|i| u8::from(i % 3 != 0)).collect();
    let run = |threads, mask: Option<&[u8]>| {
        let mut out = vec![0f32; n];
        rescale(&x, mask, [0.5, 99.5], None, (-1.0, 1.0), &mut out, threads).unwrap();
        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    for mask in [None, Some(&mask[..])] {
        let one = run(1, mask);
        assert_eq!(run(4, mask), one);
        assert_eq!(run(7, mask), one);
    }
}
