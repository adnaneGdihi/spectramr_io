//! The blocks of one item `(frames, h, w)`: `(bh, bw)` tiles of the plane, the first at `shift`,
//! wrapping around the edges. They partition `area`, the whole plane but for [`Tiling::layers`];
//! where a side of it is not a multiple of the block's, the last tile of that axis is the remainder.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub frames: usize,
    pub plane: (usize, usize),
    pub block: (usize, usize),
    pub shift: (usize, usize),
    /// The sides the tiles cover, from `shift`.
    pub area: (usize, usize),
}

impl Tiling {
    /// The side of the Gram of a patch: the smaller of its frames and pixels.
    pub fn side(&self) -> usize {
        self.frames.min(self.block.0 * self.block.1)
    }

    /// Tiles of `block`, cut down to the plane; one tile over the whole plane is global low rank.
    pub fn new(frames: usize, (h, w): (usize, usize), block: (usize, usize)) -> Self {
        Tiling {
            frames,
            plane: (h, w),
            block: (block.0.min(h), block.1.min(w)),
            shift: (0, 0),
            area: (h, w),
        }
    }

    /// The same shift as tilings of full blocks only, where a side leaves a remainder: the last
    /// block of that side moves inward, and the overlap is covered twice.
    pub fn layers(&self) -> Vec<Tiling> {
        let cuts = |n: usize, b: usize, shift: usize| {
            let full = n - n % b;
            let mut cuts = vec![(shift, full)];
            if full < n {
                cuts.push(((shift + n - b) % n, b));
            }
            cuts
        };
        let ((h, w), (bh, bw)) = (self.plane, self.block);
        (cuts(h, bh, self.shift.0).iter())
            .flat_map(|&(sh, ah)| {
                cuts(w, bw, self.shift.1)
                    .into_iter()
                    .map(move |(sw, aw)| Tiling {
                        shift: (sh, sw),
                        area: (ah, aw),
                        ..*self
                    })
            })
            .collect()
    }

    /// Tiles down and across.
    pub fn grid(&self) -> (usize, usize) {
        (
            self.area.0.div_ceil(self.block.0),
            self.area.1.div_ceil(self.block.1),
        )
    }

    pub fn blocks(&self) -> usize {
        self.grid().0 * self.grid().1
    }
}
