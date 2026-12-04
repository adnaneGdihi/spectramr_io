use super::*;

fn sl(a: Option<i64>, b: Option<i64>, c: Option<i64>) -> Ax {
    Ax::Slice(a, b, c)
}

fn idx(d: &Dim) -> Vec<usize> {
    d.indices().collect()
}

#[test]
fn slices_match_python_range_semantics() {
    // Expected values are `list(range(10))[s]` in CPython.
    let cases: [(Ax, Vec<usize>); 7] = [
        (sl(None, None, None), (0..10).collect()),
        (sl(Some(2), Some(-3), None), vec![2, 3, 4, 5, 6]),
        (sl(None, None, Some(-1)), (0..10).rev().collect()),
        (sl(Some(-2), Some(-20), Some(-3)), vec![8, 5, 2]),
        (sl(Some(20), None, None), vec![]),
        (sl(Some(-20), Some(3), Some(2)), vec![0, 2]),
        (sl(Some(8), Some(2), Some(1)), vec![]),
    ];
    for (ax, want) in cases {
        assert_eq!(
            idx(&resolve(std::slice::from_ref(&ax), &[10]).unwrap()[0]),
            want,
            "{ax:?}"
        );
    }
    assert!(matches!(
        resolve(&[sl(None, None, Some(0))], &[10]),
        Err(Error::Value(_))
    ));
}

#[test]
fn ints_drop_axes_and_out_of_range_raises_index_error() {
    let d = resolve(&[Ax::Int(-1), sl(Some(1), None, None)], &[4, 3, 2]).unwrap();
    assert!(!d[0].keep && idx(&d[0]) == [3]);
    assert_eq!(idx(&d[1]), vec![1, 2]);
    assert_eq!(idx(&d[2]), vec![0, 1]);
    assert!(matches!(resolve(&[Ax::Int(4)], &[4]), Err(Error::Index(_))));
    assert!(matches!(
        resolve(&[Ax::Int(-5)], &[4]),
        Err(Error::Index(_))
    ));
    let three = [Ax::Int(0), Ax::Int(0), Ax::Int(0)];
    assert!(matches!(resolve(&three, &[4, 4]), Err(Error::Index(_))));
    assert!(matches!(
        resolve(&[Ax::Bad("True".into())], &[4]),
        Err(Error::Type(_))
    ));
}

#[test]
fn trailing_ellipsis_after_every_axis_expands_to_nothing() {
    let d = resolve(&[Ax::Int(0), Ax::Int(0), Ax::Ellipsis], &[3, 4]).unwrap();
    assert_eq!(d.len(), 2);
    assert!(d.iter().all(|d| !d.keep && idx(d) == [0]));
    let d = resolve(&[sl(None, None, None), Ax::Ellipsis], &[3]).unwrap();
    assert_eq!(idx(&d[0]), [0, 1, 2]);
}

#[test]
fn a_step_past_isize_max_stops_after_one_index() {
    let d = resolve(&[sl(Some(1), None, Some(i64::MAX))], &[5]).unwrap();
    assert_eq!(idx(&d[0]), [1]);
    let d = resolve(&[sl(Some(3), None, Some(i64::MIN))], &[5]).unwrap();
    assert_eq!(idx(&d[0]), [3]);
}

#[test]
fn ellipsis_expands_once() {
    let d = resolve(&[Ax::Ellipsis, Ax::Int(1)], &[2, 3, 4]).unwrap();
    assert_eq!(d.iter().map(|d| d.count).collect::<Vec<_>>(), vec![2, 3, 1]);
    assert!(!d[2].keep);
    assert!(matches!(
        resolve(&[Ax::Ellipsis, Ax::Ellipsis], &[2]),
        Err(Error::Index(_))
    ));
}

#[test]
fn gather_picks_and_reverses() {
    let src: Vec<u16> = (0..12).collect(); // shape (3, 4)
    let dims = resolve(&[sl(None, None, Some(-1)), Ax::Int(1)], &[3, 4]).unwrap();
    let mut dst = [0u16; 3];
    gather(&src, &[3, 4], &dims, &mut dst);
    assert_eq!(dst, [9, 5, 1]);
}

#[test]
fn runs_coalesce_whole_tails_and_match_an_elementwise_walk() {
    let shape = [3, 4, 5];
    let mut runs = Vec::new();
    for_each_run::<()>(&shape, &resolve(&[], &shape).unwrap(), |s, n| {
        runs.push((s, n));
        Ok(())
    })
    .unwrap();
    assert_eq!(runs, [(0, 60)]);
    runs.clear();
    let dims = resolve(&[Ax::Int(1), sl(Some(1), Some(3), None)], &shape).unwrap();
    for_each_run::<()>(&shape, &dims, |s, n| {
        runs.push((s, n));
        Ok(())
    })
    .unwrap();
    assert_eq!(runs, [(25, 10)]);
    // Every selection agrees with the index-by-index definition.
    let src: Vec<u32> = (0..60).collect();
    for items in [
        vec![
            sl(None, None, Some(2)),
            Ax::Ellipsis,
            sl(Some(4), None, Some(-2)),
        ],
        vec![Ax::Ellipsis, Ax::Int(-1)],
        vec![sl(Some(1), Some(1), None)],
        vec![Ax::Int(2), Ax::Int(3), Ax::Int(4)],
    ] {
        let dims = resolve(&items, &shape).unwrap();
        let n: usize = dims.iter().map(|d| d.count).product();
        let mut got = vec![0u32; n];
        gather(&src, &shape, &dims, &mut got);
        let mut want = Vec::new();
        for i in dims[0].indices() {
            for j in dims[1].indices() {
                for k in dims[2].indices() {
                    want.push((i * 20 + j * 5 + k) as u32);
                }
            }
        }
        assert_eq!(got, want, "{items:?}");
    }
}

#[test]
fn sorted_runs_are_storage_ordered_and_fill_the_same_output() {
    let shape = [3, 4, 5];
    let src: Vec<u32> = (0..60).collect();
    for items in [
        vec![sl(None, None, Some(-1))],
        vec![Ax::Ellipsis, sl(None, None, Some(-1))],
        vec![
            sl(None, None, Some(-2)),
            sl(None, None, Some(-1)),
            Ax::Int(0),
        ],
        vec![
            sl(None, None, Some(-1)),
            Ax::Ellipsis,
            sl(Some(4), None, Some(-2)),
        ],
    ] {
        let dims = resolve(&items, &shape).unwrap();
        let n: usize = dims.iter().map(|d| d.count).product();
        let mut want = vec![0u32; n];
        gather(&src, &shape, &dims, &mut want);
        let mut got = vec![0u32; n];
        let mut last_src = None;
        for_each_run_sorted::<()>(&shape, &dims, |s, o, len| {
            assert!(
                last_src.is_none_or(|l| s > l),
                "{items:?} visits {s} after {last_src:?}"
            );
            last_src = Some(s);
            got[o..o + len].copy_from_slice(&src[s..s + len]);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, want, "{items:?}");
    }
}
