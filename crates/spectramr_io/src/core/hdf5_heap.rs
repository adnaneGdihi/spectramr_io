//! The global heap of one written file: every variable-length value (string attributes, string
//! datasets, vlen payloads) is an object of a heap collection, and its holder stores
//! `(length, collection address, object index)`. A collection indexes its objects with 16 bits,
//! so a file with more objects than [`PER_COLLECTION`] gets several, laid end to end; the heap is
//! written before any dataset, so every address is known when a reference is encoded.

use super::hdf5_writer_meta::{heap, heap_len};

/// Object indices are 1..=65535 in a collection; 65534 keeps the free-space object clear.
pub const PER_COLLECTION: usize = 65534;

/// A reference's bytes as a holder stores it: length, collection address, object index.
pub type Ref = (u32, u64, u32);

/// The empty value: length 0, no object.
pub const EMPTY: Ref = (0, 0, 0);

#[derive(Default)]
pub struct Heap<'a> {
    objects: Vec<&'a [u8]>,
}

impl<'a> Heap<'a> {
    pub fn push(&mut self, object: &'a [u8]) {
        self.objects.push(object);
    }

    pub fn count(&self) -> usize {
        self.objects.len()
    }

    /// The collections, each built when asked for.
    fn collections(&self) -> impl Iterator<Item = Vec<u8>> + '_ {
        self.objects.chunks(PER_COLLECTION).map(heap)
    }

    /// Every reference at once, in pushed order (one pass over the collection sizes).
    pub fn references(&self, base: u64) -> Vec<Ref> {
        let mut out = Vec::with_capacity(self.objects.len());
        let mut at = base;
        for c in self.objects.chunks(PER_COLLECTION) {
            for (k, o) in c.iter().enumerate() {
                out.push((o.len() as u32, at, k as u32 + 1));
            }
            at += heap_len(c) as u64;
        }
        out
    }

    pub fn write<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        self.collections().try_for_each(|c| out.write_all(&c))
    }
}

/// The 16 bytes a holder stores for `r`.
pub fn encode(r: Ref) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..4].copy_from_slice(&r.0.to_le_bytes());
    b[4..12].copy_from_slice(&r.1.to_le_bytes());
    b[12..].copy_from_slice(&r.2.to_le_bytes());
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_continue_across_collections() {
        let one = [7u8; 3];
        let mut h = Heap::default();
        for _ in 0..PER_COLLECTION + 2 {
            h.push(&one);
        }
        let refs = h.references(48);
        let second = refs[PER_COLLECTION].1;
        assert_eq!(refs[0], (3, 48, 1));
        assert_eq!(refs[PER_COLLECTION - 1].1, 48);
        assert_eq!(refs[PER_COLLECTION], (3, second, 1));
        assert_eq!(refs[PER_COLLECTION + 1], (3, second, 2));
        let mut bytes = Vec::new();
        h.write(&mut bytes).unwrap();
        assert_eq!(
            second - 48,
            heap_len(&vec![&one[..]; PER_COLLECTION]) as u64
        );
        assert_eq!(&bytes[(second - 48) as usize..][..4], b"GCOL");
    }
}
