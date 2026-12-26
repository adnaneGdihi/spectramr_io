//! Leaves out the states that no later readout sees: they change no sample.

use super::graph::Graph;

/// `g` without the states and routes that lead to no readout. What is left keeps its order, so the
/// sums of a player are those of the whole graph, bit for bit. The zero state always stays.
pub(super) fn pruned(mut g: Graph, readouts: &[std::ops::Range<usize>]) -> Graph {
    let n = g.keys.len();
    // Of the period after the one at hand: its states' new numbers, `u32::MAX` for none.
    let mut after: Vec<u32> = vec![0];
    g.held = 1;
    for i in (0..n).rev() {
        let mut live = vec![false; g.keys[i].len()];
        live[0] = true;
        g.routes[i].retain_mut(|r| {
            r.dst = after.get(r.dst as usize).copied().unwrap_or(u32::MAX);
            r.dst != u32::MAX
        });
        // A pulse mixes the three slots of a state, so a state is needed as a whole.
        g.routes[i].iter().for_each(|r| live[r.src as usize] = true);
        for s in g.seen[readouts[i].clone()].iter().flatten() {
            live[s.state as usize] = true;
        }
        let mut count = 0;
        let new: Vec<u32> = live
            .iter()
            .map(|&l| {
                count += u32::from(l);
                if l { count - 1 } else { u32::MAX }
            })
            .collect();
        g.routes[i]
            .iter_mut()
            .for_each(|r| r.src = new[r.src as usize]);
        for s in g.seen[readouts[i].clone()].iter_mut().flatten() {
            s.state = new[s.state as usize];
        }
        let mut at = 0;
        g.keys[i].retain(|_| {
            at += 1;
            live[at - 1]
        });
        g.held = g.held.max(count as usize);
        after = new;
    }
    g
}

#[cfg(test)]
mod tests {
    use super::super::graph::{Route, Seen};
    use super::*;

    fn route(src: u32, dst: u32) -> Route {
        Route {
            src,
            from: 0,
            dst,
            to: 0,
            b: 0.0,
            bt: [0.0; 6],
        }
    }

    #[test]
    fn a_state_without_a_way_to_a_readout_goes() {
        let seen = |state| Seen {
            state,
            from: 0,
            k: [0.0; 3],
            own: [0.0; 3],
            tau: 0.0,
            b: 0.0,
            bt: [0.0; 6],
        };
        let g = Graph {
            routes: vec![
                vec![route(0, 0), route(0, 1), route(0, 2)],
                vec![route(0, 0), route(1, 1), route(2, 2)],
                vec![route(0, 0)],
            ],
            keys: vec![vec![[0.0; 4]], vec![[0.0; 4]; 3], vec![[0.0; 4]; 3]],
            seen: vec![vec![seen(2)]],
            states: 3,
            ..Graph::default()
        };
        let g = pruned(g, &[0..0, 0..0, 0..1]);
        assert_eq!((g.states, g.held), (3, 2));
        let pairs =
            |i: usize| -> Vec<(u32, u32)> { g.routes[i].iter().map(|r| (r.src, r.dst)).collect() };
        assert_eq!(pairs(0), [(0, 0), (0, 1)]);
        assert_eq!(pairs(1), [(0, 0), (1, 1)]);
        assert_eq!(g.seen[0][0].state, 1);
        assert_eq!(g.keys[1].len(), 2);
    }
}
