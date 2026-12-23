//! Every operation of the widest register against the array's, lane by lane.

use super::*;

struct Ops<'a>(&'a mut Vec<Vec<f32>>);

impl Job for Ops<'_> {
    fn run<V: Vf>(self) {
        let v = |k: usize| -> Vec<f32> {
            (0..V::L)
                .map(|l| ((l * 7 + k * 3) % 11) as f32 - 5.0)
                .collect()
        };
        // SAFETY: `L` elements each.
        let reg = |k: usize| unsafe { V::load(v(k).as_ptr()) };
        let out = |r: V| {
            let mut o = vec![0.0; V::L];
            // SAFETY: as above.
            unsafe { r.store(o.as_mut_ptr()) };
            o
        };
        let (a, b, c) = (reg(1), reg(2), reg(5));
        for r in [
            a.add(b),
            a.sub(b),
            a.mul(b),
            a.madd(b, c),
            a.msub(b, c),
            a.nmadd(b, c),
        ] {
            self.0.push(out(r));
        }
        let (even, odd) = a.unzip(b);
        let both = [v(1), v(2)].concat();
        assert!(out(even).iter().eq(both.iter().step_by(2)), "even");
        assert!(out(odd).iter().eq(both.iter().skip(1).step_by(2)), "odd");
        let (x, y) = even.zip(odd);
        assert_eq!((out(x), out(y)), (v(1), v(2)), "zip undoes unzip");
        let mut rows: Vec<V> = (0..V::L).map(|k| V::splat(0.0).add(reg(k))).collect();
        // SAFETY: `L` registers.
        unsafe { V::transpose(rows.as_mut_ptr()) };
        for (l, r) in rows.into_iter().enumerate() {
            let column: Vec<f32> = (0..V::L).map(|k| v(k)[l]).collect();
            assert_eq!(out(r), column, "row {l} of {}", V::L);
        }
    }
}

#[test]
fn a_register_is_its_lanes_at_every_width() {
    let (mut wide, mut plain) = (vec![], vec![]);
    run(Ops(&mut wide));
    Ops(&mut plain).run::<[f32; 8]>();
    #[cfg(target_arch = "x86_64")]
    if x86::narrow() {
        let mut half = vec![];
        // SAFETY: checked just above.
        unsafe { x86::at_256(Ops(&mut half)) };
        assert_eq!(half, plain);
    }
    println!("{} lanes", wide[0].len());
    assert_eq!(wide[0].len(), lanes());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        assert_eq!(lanes(), 16, "the AVX-512 form was not taken");
    }
    // Small integers: exact with and without the fused operations.
    assert!(wide.iter().zip(&plain).all(|(w, p)| w[..8] == p[..]));
}
