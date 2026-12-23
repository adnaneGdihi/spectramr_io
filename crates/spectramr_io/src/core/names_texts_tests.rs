//! The refusal of an unknown name at each string-to-enum parser, byte for byte as its Python
//! owner prints it. Two parsers' texts differ where their owners differ; that stays.

use crate::coils::compress::Solver;
use crate::coils::kspace::Pairing;
use crate::collate::Strategy;
use crate::core::dicom_plan::Float;
use crate::core::error::Error;
use crate::kernels::bloch::Contrast;
use crate::kernels::interp::grid_sample::Padding;
use crate::masks::loader::Pattern as LoaderPattern;
use crate::masks::rep::Mode as RepMode;
use crate::masks::rep_draw::Pattern as RepPattern;
use crate::sample::layout::PeAxis;
use crate::sample::precision::Mode as Precision;
use crate::transforms::project::joint_rotation::JointRotation;
use crate::transforms::project::non_cartesian::Pattern as TrajPattern;
use crate::transforms::project::operator_sim::Group;
use crate::transforms::project::slice_profile::Profile;

/// The `ValueError` text of a refused parse.
fn refused<T>(r: Result<T, Error>) -> String {
    match r {
        Ok(_) => panic!("an unknown name was accepted"),
        Err(Error::Value(m)) => m,
        Err(e) => panic!("not a ValueError: {e}"),
    }
}

#[test]
fn precision_mode() {
    assert_eq!(
        refused(Precision::parse("x")),
        "data.precision.mode=\"x\"; allowed: ['single', 'double', 'half', 'header']"
    );
    assert!(Precision::parse("half").is_ok());
}

#[test]
fn trajectory_pattern() {
    assert_eq!(
        refused(TrajPattern::parse("x")),
        "Unknown pattern: x. Expected one of ('radial', 'golden_angle', 'spiral', 'epi')."
    );
    assert!(TrajPattern::parse("epi").is_ok());
}

#[test]
fn pe_axis() {
    assert_eq!(
        refused(PeAxis::parse("x")),
        "pe_axis must be one of ['W', 'H'], got \"x\""
    );
    assert!(PeAxis::parse("H").is_ok());
}

#[test]
fn dicom_float() {
    assert_eq!(
        refused(Float::parse("x")),
        "float_dtype is 'float32' or 'float64'; got \"x\""
    );
    assert!(Float::parse("float64").is_ok());
}

#[test]
fn collate_strategy() {
    assert_eq!(
        refused(Strategy::parse("x")),
        "Unknown data type: x. Supported: ['image', 'graph', 'sequence', 'robust', 'physics', \
         'slab', 'flow']"
    );
    assert!(Strategy::parse("flow").is_ok());
}

#[test]
fn basis_solver() {
    assert_eq!(
        refused(Solver::parse("x")),
        "unknown basis solver \"x\"; expected one of ('svd', 'eigh')"
    );
    assert!(Solver::parse("eigh").is_ok());
}

#[test]
fn rep_mode() {
    assert_eq!(
        refused(RepMode::parse("x")),
        "unknown mode \"x\"; one of complementary, full_target, independent, same"
    );
    assert!(RepMode::parse("same").is_ok());
}

#[test]
fn loader_pattern() {
    assert_eq!(
        refused(LoaderPattern::parse("x")),
        "loader sampling pattern \"x\"; expected one of ['random_cartesian', \
         'variable_density_1d', 'sle_kappa', 'equispaced']"
    );
    assert!(LoaderPattern::parse("sle_kappa").is_ok());
}

#[test]
fn rss_pairing() {
    assert_eq!(
        refused(Pairing::parse("x")),
        "rss_volume_pairing \"x\": one of 'slice_interleave' (the owner's), 'zero_imag'"
    );
    assert!(Pairing::parse("zero_imag").is_ok());
}

#[test]
fn bloch_contrast() {
    assert_eq!(
        refused(Contrast::from_name("x")),
        "unknown contrast_type \"x\"; the Bloch synthesis knows spin_echo, inversion_recovery, \
         gradient_echo and diffusion_weighted."
    );
    assert!(Contrast::from_name("gradient_echo").is_ok());
}

#[test]
fn grid_padding() {
    assert_eq!(
        refused(Padding::parse("x")),
        "padding_mode must be one of ['border', 'zeros'], got \"x\""
    );
    assert!(Padding::parse("zeros").is_ok());
}

#[test]
fn grid_group() {
    assert_eq!(refused(Group::parse("x")), "'x' is not a valid GridGroup");
    assert!(Group::parse("rot90").is_ok());
}

#[test]
fn rep_draw_pattern() {
    assert_eq!(refused(RepPattern::parse("x")), "pattern \"x\"");
    assert!(RepPattern::parse("golden_angle").is_ok());
    assert!(RepPattern::parse("equispaced").is_ok());
}

#[test]
fn joint_rotation_group() {
    assert_eq!(
        refused(JointRotation::parse("x", "uniform")),
        "Unsupported group 'x'. Expected one of ('SO2', 'SE2')."
    );
    assert_eq!(
        refused(JointRotation::parse("SO2", "x")),
        "Unsupported angle_distribution 'x'. Only 'uniform' is implemented."
    );
    assert!(JointRotation::parse("SE2", "uniform").unwrap());
}

#[test]
fn slice_profile_names_stay_an_option() {
    assert!(Profile::parse("x").is_none());
    assert!(Profile::parse("gauss").is_some());
}
