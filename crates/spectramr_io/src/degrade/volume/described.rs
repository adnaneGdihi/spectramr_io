//! What a volume axis takes, read from the op that runs it: its options and its named inputs. A
//! per-slice fold runs the 2-D op, so its row comes from the 2-D table; the voxel size is the
//! geometry's, never an input.

use super::super::table::{self, Source};
use super::geometry::Mode;
use super::{all_ops, owns, per_slice};

/// The `(options, inputs)` of `name` in `mode`; `None` when the axis does not serve it.
pub(crate) fn described(name: &str, mode: Mode) -> Option<(Vec<&'static str>, Vec<&'static str>)> {
    if per_slice::folds(name) && !owns(name, mode) {
        let op = table::lookup(Source::Registry, name).ok()?;
        let inputs = op.inputs.iter().filter(|i| **i != "voxel_mm");
        return Some((op.names(), inputs.copied().collect()));
    }
    all_ops()
        .find(|o| o.name == name && o.modes.contains(&mode))
        .map(|o| (o.spec.names(), o.inputs.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::super::super::{Data, DataMut, Draws, Inputs};
    use super::super::geometry::{Fields, Geometry};
    use super::super::{VolumeCall, apply_volume, ported};
    use super::*;

    /// Whether the entry point refuses `name` for its mode (any other outcome is a served call).
    fn refused(name: &str, mode: Mode) -> bool {
        let geometry = Geometry::from_fields(&Fields {
            mode: Some(mode.name().into()),
            voxel_mm: Some(vec![3.0, 1.0, 1.0]),
            ..Fields::default()
        })
        .unwrap();
        let call = VolumeCall {
            name,
            shape: [1, 2, 4, 8, 8],
            theta: 0.5,
            master_seed: Some(3),
            threads: 1,
            geometry: &geometry,
        };
        let (x, mut y) = (vec![1f32; 512], vec![0f32; 512]);
        let (draws, inputs) = (Draws::default(), Inputs::default());
        apply_volume(
            &call,
            Data::Real(&x),
            DataMut::Real(&mut y),
            &[],
            &draws,
            &inputs,
        )
        .is_err_and(|e| e.to_string().contains("does not support acquisition mode"))
    }

    #[test]
    fn every_ported_axis_is_described_in_each_mode_it_serves() {
        for name in ported() {
            let mut served = 0;
            for (label, mode) in Mode::NAMES {
                let row = described(name, mode);
                assert_eq!(row.is_none(), refused(name, mode), "{name} in {label}");
                served += usize::from(row.is_some());
            }
            assert!(served > 0, "{name} is ported and serves no mode");
        }
    }

    #[test]
    fn a_fold_takes_what_its_2d_axis_takes() {
        let (options, inputs) = described("chemical_shift", Mode::Volume3d).unwrap();
        assert_eq!(inputs, ["fat_fraction_map"]);
        assert!(!options.is_empty());
        let sar = described("sar_limited_flip", Mode::Volume3d).unwrap();
        assert!(sar.1.is_empty(), "the geometry holds the voxel size");
        assert!(described("no_such_axis", Mode::Volume3d).is_none());
    }
}
