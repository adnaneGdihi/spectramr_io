//! The blocks of one item `(frames, h, w)`: `(bh, bw)` tiles of the plane, the first at `shift`,
//! wrapping around the edges. When a side is not a multiple of the block's, the last tile of that
//! axis is the remainder, so the tiles always partition the plane.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub frames: usize,
    pub plane: (usize, usize),
    pub block: (usize, usize),
    pub shift: (usize, usize),
}

impl Tiling {
    /// Tiles of `block`, cut down to the plane; one tile over the whole plane is global low rank.
    pub fn new(frames: usize, (h, w): (usize, usize), block: (usize, usize)) -> Self {
        Tiling {
            frames,
            plane: (h, w),
            block: (block.0.min(h), block.1.min(w)),
            shift: (0, 0),
        }
    }

    /// Tiles down and across.
    pub fn grid(&self) -> (usize, usize) {
        (
            self.plane.0.div_ceil(self.block.0),
            self.plane.1.div_ceil(self.block.1),
        )
    }

    pub fn blocks(&self) -> usize {
        self.grid().0 * self.grid().1
    }

    /// Complex64 elements one item's Grams, eigenvectors and eigenvalues take: complex128
    /// `frames x frames` twice and `frames` float64 per block.
    pub fn work(&self) -> usize {
        self.blocks() * (4 * self.frames + 1) * self.frames
    }
}
