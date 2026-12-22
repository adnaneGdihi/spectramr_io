use super::*;

fn bytes(n: usize) -> Vec<u8> {
    (0..n as u32).flat_map(|v| v.to_le_bytes()).collect()
}

fn gather_all(v: &View) -> Vec<u32> {
    let mut out = vec![0u8; v.len() * 4];
    v.gather(0, &mut out);
    out.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn reversed_c_array_is_fortran_order() {
    let b = bytes(6);
    let v = View::contiguous(&b, vec![2, 3], 4).unwrap();
    assert!(v.is_c_contiguous() && !v.is_f_contiguous());
    assert_eq!(gather_all(&v.reversed()), [0, 3, 1, 4, 2, 5]);
    assert!(v.reversed().is_f_contiguous());
}

#[test]
fn gather_from_any_start_matches_the_whole() {
    let b = bytes(60);
    let v = View::contiguous(&b, vec![3, 4, 5], 4)
        .unwrap()
        .permuted(&[2, 0, 1])
        .unwrap();
    let all = gather_all(&v);
    for start in [0, 1, 7, 19, 59] {
        let mut part = vec![0u8; (60 - start) * 4];
        v.gather(start, &mut part);
        let got: Vec<u32> = part
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, all[start..]);
    }
}

#[test]
fn negative_strides_and_bounds_are_checked() {
    let b = bytes(4);
    let rev = View::new(&b, 12, vec![4], vec![-4], 4).unwrap();
    assert_eq!(gather_all(&rev), [3, 2, 1, 0]);
    assert!(rev.as_c_bytes().is_none());
    assert!(View::new(&b, 0, vec![5], vec![4], 4).is_err());
    assert!(View::new(&b, 8, vec![4], vec![-4], 4).is_err());
    assert!(View::new(&b, 0, vec![2], vec![4, 4], 4).is_err());
    assert!(
        View::contiguous(&b, vec![2, 2], 4)
            .unwrap()
            .permuted(&[0, 0])
            .is_err()
    );
}

#[test]
fn empty_and_scalar_views() {
    let b = bytes(1);
    let s = View::contiguous(&b, vec![], 4).unwrap();
    assert_eq!(gather_all(&s), [0]);
    let e = View::new(&[], 0, vec![0, 3], vec![12, 4], 4).unwrap();
    assert!(e.is_empty() && e.is_c_contiguous() && e.is_f_contiguous());
    let mut out = Vec::new();
    e.stream(&mut out, 16, |_| ()).unwrap();
    assert!(out.is_empty());
}

#[test]
fn stream_crosses_chunk_boundaries() {
    let b = bytes(1000);
    let v = View::contiguous(&b, vec![10, 100], 4).unwrap().reversed();
    let mut out = Vec::new();
    v.stream(&mut out, 52, |_| ()).unwrap();
    let mut whole = vec![0u8; 4000];
    v.gather(0, &mut whole);
    assert_eq!(out, whole);
}

#[test]
fn a_clipped_block_is_padded_with_zeros_at_its_origin() {
    let b = bytes(12);
    let v = View::contiguous(&b, vec![3, 4], 4).unwrap();
    let edge = v.block(&[2, 3], &[2, 2]).unwrap();
    assert_eq!(edge.shape(), [1, 1]);
    let mut out = vec![0u8; 4 * 4];
    edge.gather_padded(&mut out, &[2, 2]);
    let got: Vec<u32> = out
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, [11, 0, 0, 0]);
    let t = v.reversed().block(&[1, 0], &[2, 2]).unwrap();
    assert_eq!(gather_all(&t), [1, 5, 2, 6]);
    assert!(v.block(&[0], &[1]).is_err());
}

#[test]
fn copy_run_matches_an_element_by_element_walk() {
    let src: Vec<u8> = (0..=250).collect();
    for item in [1usize, 2, 3, 4, 8, 16] {
        // Flips, forward and backward steps, overlapping and repeated elements.
        for step in [-1, 1, 2, -2, 3, 0].map(|k: isize| k * item as isize) {
            for step in [step, step + 1] {
                let at = if step < 0 { src.len() - item } else { 0 } as isize;
                let mut got = vec![0u8; 5 * item];
                copy_run(&src, at, step, item, &mut got);
                let want: Vec<u8> = (0..5)
                    .flat_map(|j| &src[(at + j * step) as usize..][..item])
                    .copied()
                    .collect();
                assert_eq!(got, want, "item {item} step {step}");
            }
        }
    }
}
