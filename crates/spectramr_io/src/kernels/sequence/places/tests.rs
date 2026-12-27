use super::*;

#[test]
fn a_place_is_new_only_where_another_would_put_much_amplitude_wrong() {
    let reach = Reach {
        m: [0.1; 3],
        hz: 1.0,
    };
    let mut p = Places::new(
        2,
        Rule {
            split: 2e-6,
            rest_apart: false,
        },
    );
    p.head.push(NONE);
    let k = [100.0, 0.0, 0.0, 0.0];
    assert_eq!(p.land(1, k, &[0.0, 0.0], 0.5, &reach), (1, 0.0));
    let (at, wrong) = p.land(1, [100.001, 0.0, 0.0, 0.0], &[0.0, 0.0], 1e-3, &reach);
    assert!(at == 1 && wrong > 0.0 && wrong < p.rule.split);
    // Half a turn away: too far for this amplitude, and near enough for a faint one.
    let far = [100.0, 0.0, 0.0, 0.5];
    assert_eq!(p.land(1, far, &[0.0, 0.0], 1e-7, &reach).0, 1);
    assert_eq!(p.land(1, far, &[0.0, 0.0], 0.1, &reach).0, 2);
    // The same `k`, dephased in the other pose.
    assert_eq!(p.land(1, k, &[1.0, -1.0], 0.1, &reach).0, 3);
    assert_eq!(p.of(1, B).len(), 3);
    // The zero state keeps its first place at 0, and elsewhere its slots are two coherences.
    assert_eq!(p.land(0, k, &[0.0, 0.0], 0.1, &reach).0, 4);
    assert_eq!(p.place[0].k, [0.0; 4]);
    assert_eq!(p.of(0, A).len(), 3);
}
