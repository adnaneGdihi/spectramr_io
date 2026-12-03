use super::*;

#[test]
fn try_map_keeps_item_order_and_first_error() {
    let items: Vec<u32> = (0..37).collect();
    assert_eq!(
        try_map(&items, |&i| Ok::<_, String>(i * 2)).unwrap()[36],
        72
    );
    let err = try_map(&items, |&i| {
        if i == 5 || i == 30 {
            Err(format!("bad {i}"))
        } else {
            Ok(i)
        }
    });
    assert_eq!(err.unwrap_err(), "bad 5");
}

#[test]
fn slabs_are_disjoint_windows_in_item_order() {
    let items: Vec<usize> = (0..11).collect();
    let mut out = vec![0usize; 11 * 4];
    try_for_each_slab(&mut out, 4, &items, |&i, dst| {
        dst.iter_mut().for_each(|v| *v = i);
        Ok::<_, String>(())
    })
    .unwrap();
    assert!(
        out.chunks(4)
            .enumerate()
            .all(|(i, c)| c.iter().all(|&v| v == i))
    );
}

#[test]
fn zero_slab_runs_every_item_with_an_empty_window() {
    let items = [1, 2, 3];
    let seen = std::sync::atomic::AtomicUsize::new(0);
    try_for_each_slab(&mut Vec::<u8>::new(), 0, &items, |_, dst| {
        assert!(dst.is_empty());
        seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok::<_, String>(())
    })
    .unwrap();
    assert_eq!(seen.into_inner(), 3);
}

#[test]
fn slab_error_names_the_failing_item() {
    let items: Vec<usize> = (0..9).collect();
    let mut out = vec![0u8; 9];
    let r = try_for_each_slab(
        &mut out,
        1,
        &items,
        |&i, _| if i == 7 { Err(i) } else { Ok(()) },
    );
    assert_eq!(r, Err(7));
}
