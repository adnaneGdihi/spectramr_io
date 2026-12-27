//! The routes of the state graph as `sq_step` reads them: cut into chunks of rows that write
//! different slots, so that every (chunk, cell) is a thread of its own.

use crate::kernels::sequence::{Graph, Route};

/// `ROUTE_ADD` and `ROUTE_STORE` of `step.cu`.
const ADD: i32 = 4;
const STORE: i32 = 8;
/// Rows a chunk holds before it may end: four states of three routes. A shorter chunk loads the
/// cell's factors more often, a longer one makes fewer threads.
const CHUNK: usize = 12;
/// The slot `F_-K` of `K = 0`, which is `F_K` of the same state and written with it.
const CENTRE: usize = 1;

/// Every period's rows `[src, flags, dst, to]`, `flags` the slot of `src` with [`ADD`] where the row
/// adds to the one before it and [`STORE`] where the sum is complete, and a row's weighting.
#[derive(Default)]
pub struct Steps {
    pub rows: Vec<[i32; 4]>,
    pub b: Vec<f32>,
    pub bt: Vec<[f32; 6]>,
    /// The first row of every chunk of every period, and the end of the last chunk.
    pub chunks: Vec<i32>,
    /// Per period: its chunks in `chunks`.
    pub periods: Vec<std::ops::Range<usize>>,
}

impl Steps {
    pub fn of(g: &Graph) -> Self {
        let mut out = Self::default();
        for period in &g.routes {
            let first = out.chunks.len();
            out.add(period);
            out.periods.push(first..out.chunks.len());
        }
        out.chunks.push(out.rows.len() as i32);
        out
    }

    /// One period. The slots that one route writes come state by state, which loads each state once;
    /// the others gather their routes, in the order of `routes`, which fixes the rounding of the sum.
    fn add(&mut self, routes: &[Route]) {
        let slot = |r: &Route| 3 * r.dst as usize + usize::from(r.to);
        let states = routes.iter().map(|r| r.dst as usize + 1).max().unwrap_or(1);
        let mut writers = vec![Vec::new(); 3 * states];
        for (i, r) in routes.iter().enumerate() {
            writers[slot(r)].push(i);
        }
        writers[CENTRE].clear();
        let mut start = self.rows.len();
        for (i, r) in routes.iter().enumerate() {
            if writers[slot(r)].len() == 1 && slot(r) != CENTRE {
                let same = i > 0 && routes[i - 1].src == r.src;
                self.cut(&mut start, same);
                self.push(r, STORE);
            }
        }
        for (s, w) in writers.iter().enumerate() {
            if w.len() == 1 || s == CENTRE {
                continue;
            }
            self.cut(&mut start, false);
            for (j, &i) in w.iter().enumerate() {
                let add = if j > 0 { ADD } else { 0 };
                let store = if j + 1 == w.len() { STORE } else { 0 };
                self.push(&routes[i], add | store);
            }
            if w.is_empty() {
                self.rows.push([-1, STORE, (s / 3) as i32, (s % 3) as i32]);
                self.b.push(0.0);
                self.bt.push([0.0; 6]);
            }
        }
        self.chunks.push(start as i32);
    }

    fn push(&mut self, r: &Route, flags: i32) {
        self.rows.push([
            r.src as i32,
            i32::from(r.from) | flags,
            r.dst as i32,
            r.to.into(),
        ]);
        self.b.push(r.b);
        self.bt.push(r.bt);
    }

    /// Ends the chunk from `start` ahead of the next row if it is full, unless the row shares its
    /// state with the last one.
    fn cut(&mut self, start: &mut usize, same: bool) {
        if self.rows.len() >= *start + CHUNK && !same {
            self.chunks.push(*start as i32);
            *start = self.rows.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(src: u32, from: u8, dst: u32, to: u8) -> Route {
        Route {
            src,
            from,
            dst,
            to,
            b: src as f32,
            bt: [f32::from(from); 6],
        }
    }

    /// `n` states whose Z stays and whose F move by one state; F of the last two meet in one slot.
    fn period(n: u32) -> Vec<Route> {
        let mut out = Vec::new();
        for s in 0..n {
            out.push(route(s, 0, (s + 1).min(n - 1), 0));
            out.push(route(s, 1, s.saturating_sub(1), 1));
            out.push(route(s, 2, s, 2));
        }
        out
    }

    /// The writes of a table run in any order of its chunks: `slot -> routes summed, in order`.
    fn written(s: &Steps, period: usize, back: bool) -> Vec<(i32, Vec<(i32, i32)>)> {
        let mut chunks: Vec<usize> = s.periods[period].clone().collect();
        if back {
            chunks.reverse();
        }
        let mut out = Vec::new();
        for c in chunks {
            let mut sum = Vec::new();
            for r in &s.rows[s.chunks[c] as usize..s.chunks[c + 1] as usize] {
                if r[1] & ADD == 0 {
                    sum.clear();
                }
                if r[0] >= 0 {
                    sum.push((r[0], r[1] & 3));
                }
                if r[1] & STORE != 0 {
                    out.push((3 * r[2] + r[3], sum.clone()));
                }
            }
        }
        out.sort();
        out
    }

    /// What one thread per cell does: the routes in order, each added to its slot.
    fn plain(routes: &[Route]) -> Vec<(i32, Vec<(i32, i32)>)> {
        let n = routes.iter().map(|r| r.dst + 1).max().unwrap_or(1) as i32;
        let slot = |r: &Route| 3 * r.dst as i32 + i32::from(r.to);
        let of = |s: i32| routes.iter().filter(move |r| slot(r) == s);
        (0..3 * n)
            .filter(|s| *s != CENTRE as i32)
            .map(|s| (s, of(s).map(|r| (r.src as i32, r.from.into())).collect()))
            .collect()
    }

    #[test]
    fn the_chunks_write_every_slot_once_with_its_routes_in_order() {
        let lone = vec![route(0, 2, 0, 2)];
        let g = Graph {
            routes: vec![period(40), lone.clone(), Vec::new(), period(3)],
            ..Graph::default()
        };
        let s = Steps::of(&g);
        assert_eq!(s.rows.len(), s.b.len());
        assert_eq!(s.rows.len(), s.bt.len());
        for (i, routes) in g.routes.iter().enumerate() {
            for back in [false, true] {
                assert_eq!(written(&s, i, back), plain(routes), "period {i}");
            }
        }
        assert!(s.periods[0].len() > 6, "{:?}", s.periods);
        assert_eq!(s.periods[1].len(), 1);
        // A weighting stays with its route.
        for (r, b) in s.rows.iter().zip(&s.b).filter(|(r, _)| r[0] >= 0) {
            assert_eq!(r[0] as f32, *b);
        }
    }

    #[test]
    fn a_state_is_loaded_by_one_chunk_where_no_slot_is_shared() {
        let mut g = Graph::default();
        // Every state to a slot of its own.
        g.routes.push(
            (0..64)
                .flat_map(|s| (0..3).map(move |f| route(s, f, s + 1, f)))
                .collect(),
        );
        let s = Steps::of(&g);
        let mut seen = std::collections::HashMap::new();
        for c in s.periods[0].clone() {
            for r in &s.rows[s.chunks[c] as usize..s.chunks[c + 1] as usize] {
                if r[0] >= 0 {
                    assert_eq!(*seen.entry(r[0]).or_insert(c), c, "state {}", r[0]);
                }
            }
        }
        assert_eq!(seen.len(), 64);
    }
}
