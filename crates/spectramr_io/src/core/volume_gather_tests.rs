//! General selections against a brute-force walk of the volume, and the selector's refusals.

use super::*;

/// Values are their own element index, so a gather is checked by reading the values back.
fn volume(n: usize) -> Vec<u8> {
    (0..n as u16).flat_map(u16::to_le_bytes).collect()
}

/// Run `pick` over `dims` and return `(out_shape, values, gathered)`.
fn run(dims: &[usize], items: Vec<Ax>) -> Result<(Vec<usize>, Vec<u16>, bool)> {
    let p = pick(dims, &Pick::Index(items))?;
    let all = volume(dims.iter().product());
    let cover = &all[p.start * 2..(p.start + p.len) * 2];
    let mut out = vec![0u8; p.n * 2];
    match &p.gather {
        Some(g) => g.copy(cover, 2, &mut out),
        None => out.copy_from_slice(cover),
    }
    let got = out
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    Ok((p.out_shape, got, p.gather.is_some()))
}

/// The elements at `axes[0] x axes[1] x ...` of a Fortran-ordered volume, first axis fastest.
fn expect(dims: &[usize], axes: &[Vec<usize>]) -> Vec<u16> {
    let mut out = Vec::new();
    let total: usize = axes.iter().map(Vec::len).product();
    for i in 0..total {
        let (mut rest, mut at, mut stride) = (i, 0, 1);
        for (a, &d) in axes.iter().zip(dims) {
            at += a[rest % a.len()] * stride;
            rest /= a.len();
            stride *= d;
        }
        out.push(at as u16);
    }
    out
}

/// Items, the indices each axis keeps, the output shape, and whether the read gathers.
type Case = (Vec<Ax>, Vec<Vec<usize>>, Vec<usize>, bool);

fn sl(a: Option<i64>, b: Option<i64>, c: Option<i64>) -> Ax {
    Ax::Slice(a, b, c)
}

#[test]
fn strided_and_negative_selections_match_a_brute_force_walk() {
    let dims = [3usize, 4, 5];
    let cases: Vec<Case> = vec![
        (
            vec![
                sl(None, None, Some(2)),
                Ax::Int(-1),
                sl(Some(4), None, Some(-2)),
            ],
            vec![vec![0, 2], vec![3], vec![4, 2, 0]],
            vec![2, 3],
            true,
        ),
        (
            vec![Ax::Ellipsis, sl(Some(1), Some(3), None)],
            vec![vec![0, 1, 2], vec![0, 1, 2, 3], vec![1, 2]],
            vec![3, 4, 2],
            false,
        ),
        (
            vec![Ax::Int(1), Ax::Ellipsis],
            vec![vec![1], vec![0, 1, 2, 3], vec![0, 1, 2, 3, 4]],
            vec![4, 5],
            true,
        ),
        (
            vec![Ax::Ellipsis, Ax::Int(0), Ax::Int(0)],
            vec![vec![0, 1, 2], vec![0], vec![0]],
            vec![3],
            false,
        ),
        (
            vec![sl(None, None, Some(-1)), Ax::Ellipsis, Ax::Int(-2)],
            vec![vec![2, 1, 0], vec![0, 1, 2, 3], vec![3]],
            vec![3, 4],
            true,
        ),
        (
            vec![Ax::Ellipsis],
            vec![vec![0, 1, 2], vec![0, 1, 2, 3], vec![0, 1, 2, 3, 4]],
            vec![3, 4, 5],
            false,
        ),
    ];
    for (items, axes, shape, gathered) in cases {
        let (out_shape, got, was_gathered) = run(&dims, items.clone()).unwrap();
        assert_eq!(out_shape, shape, "{items:?}");
        assert_eq!(got, expect(&dims, &axes), "{items:?}");
        assert_eq!(was_gathered, gathered, "{items:?}");
    }
}

#[test]
fn an_empty_selection_reads_nothing() {
    let (shape, got, gathered) = run(&[3, 4, 5], vec![sl(Some(2), Some(2), None)]).unwrap();
    assert_eq!((shape, got, gathered), (vec![0, 4, 5], vec![], false));
}

#[test]
fn out_of_range_and_malformed_indices_raise() {
    let dims = [3usize, 4, 5];
    for items in [
        vec![Ax::Int(3)],
        vec![Ax::Ellipsis, Ax::Int(-6)],
        vec![Ax::Int(0); 4],
    ] {
        assert!(matches!(run(&dims, items), Err(Error::Index(_))));
    }
    let two = vec![Ax::Ellipsis, Ax::Ellipsis];
    assert!(matches!(run(&dims, two), Err(Error::Index(_))));
    let zero = vec![sl(None, None, Some(0))];
    assert!(matches!(run(&dims, zero), Err(Error::Value(_))));
}

fn selector(items: Vec<Ax>, form: Form) -> Selector {
    Selector {
        items,
        form,
        repr: "the selector".into(),
        key: None,
    }
}

#[test]
fn the_selector_forms() {
    let all = Pick::Plain(Select::All);
    assert_eq!(Pick::from_selector(&Selector::all()).unwrap(), all);
    assert_eq!(
        Pick::from_selector(&selector(vec![], Form::Tuple)).unwrap(),
        all
    );
    let last = selector(vec![Ax::Ellipsis, Ax::Int(-1)], Form::Tuple);
    assert_eq!(
        Pick::from_selector(&last).unwrap(),
        Pick::Plain(Select::Last(-1))
    );
    let bare = selector(vec![Ax::Int(2)], Form::Bare);
    assert_eq!(
        Pick::from_selector(&bare).unwrap(),
        Pick::Index(vec![Ax::Int(2)])
    );
    for bad in ["1.5", "True", "None", "[0, 1]"] {
        let s = selector(vec![Ax::Int(0), Ax::Bad(bad.into())], Form::Tuple);
        let e = Pick::from_selector(&s).unwrap_err();
        assert!(
            matches!(&e, Error::Value(m) if m.contains("selector")),
            "{e}"
        );
    }
}
