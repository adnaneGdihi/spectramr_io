//! A sequence as gradient amplifiers off in their gain play it.

use super::events::Grad;
use super::parse::Sequence;
use std::collections::HashMap;

impl Sequence {
    /// The sequence with every gradient of the x, y and z axis times `gain` of that axis. Axes that share
    /// an event of the file get one each; the version, the signature and the hash stay those of the file.
    pub fn scaled(&self, gain: [f64; 3]) -> Sequence {
        let mut out = self.clone();
        let mut own: HashMap<(usize, u64), u64> = HashMap::new();
        let mut next = self.grad.keys().max().map_or(1, |m| m + 1);
        for block in &mut out.blocks {
            for (axis, id) in block.grad.iter_mut().enumerate() {
                if *id == 0 || gain[axis] == 1.0 {
                    continue;
                }
                let Some(event) = self.grad.get(id) else {
                    continue;
                };
                *id = *own.entry((axis, *id)).or_insert_with(|| {
                    out.grad.insert(next, times(event, gain[axis]));
                    next += 1;
                    next - 1
                });
            }
        }
        out
    }
}

fn times(event: &Grad, gain: f64) -> Grad {
    let mut g = event.clone();
    match &mut g {
        Grad::Trap { amp, .. } => *amp *= gain,
        Grad::Arb { amp, ends, .. } => {
            *amp *= gain;
            if let Some((first, last)) = ends {
                *first *= gain;
                *last *= gain;
            }
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::super::tests::protocol;
    use super::super::{gradients, read, write_spin_echo};

    #[test]
    fn each_axis_takes_its_own_gain() {
        let seq = read(write_spin_echo(&protocol(16, 500.0)).unwrap().as_bytes()).unwrap();
        let gain = [1.04, 0.94, 1.5];
        let got = seq.scaled(gain);
        let n = (seq.duration_s() / 1e-4) as usize;
        let (a, b) = (
            gradients(&seq, 0.0, 1e-4, n).unwrap(),
            gradients(&got, 0.0, 1e-4, n).unwrap(),
        );
        let mut most = [0.0f64; 3];
        for (a, b) in a.iter().zip(&b) {
            for x in 0..3 {
                assert!((a[x] * gain[x] - b[x]).abs() <= 1e-9 * (1.0 + b[x].abs()));
                most[x] = most[x].max(a[x].abs());
            }
        }
        assert!(most.iter().all(|&m| m > 1e3));
        assert_eq!(got.md5, seq.md5);
        assert_eq!(seq.scaled([1.0; 3]).grad.len(), seq.grad.len());
    }
}
