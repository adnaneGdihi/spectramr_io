use super::{first_encoded_matrix, first_recon_space, k_columns};

/// The kasper singleVolume050 reconSpace and trajectoryDescription (SPIFI_0007, td 13 and 8).
const LABELS: &str = "B0, X, Y, Z, XY, ZY, 3Z^2-R^2, XZ, X^2-Y^2, 3YX^2-Y^3, XYZ, 5Z^2-R^2, \
                      5Z^3-3ZR^2, 5Z^2-XR^2, X^2Z-YR^2, X^3-3XY^2, Z^2, X^2+Y^2, XZ, YZ";
const MEASURED: &str = "1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1";
const NOMINAL: &str = "1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1";

fn header(params: &[(&str, &str)]) -> String {
    let p: String = params
        .iter()
        .map(|(n, v)| {
            format!("<userParameterString><name>{n}</name><value>{v}</value></userParameterString>")
        })
        .collect();
    format!(
        "<ismrmrdHeader><encoding><reconSpace><matrixSize><x>240</x><y>292</y><z>36</z>\
         </matrixSize><fieldOfView_mm><x>190</x><y>230</y><z>36</z></fieldOfView_mm></reconSpace>\
         <trajectoryDescription><identifier>spiral</identifier>{p}</trajectoryDescription>\
         </encoding></ismrmrdHeader>"
    )
}

#[test]
fn the_first_encoding_gives_the_encoded_matrix_with_absent_axes_at_zero() {
    let two = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>64</x><y>32</y><z>1</z>\
               </matrixSize></encodedSpace></encoding><encoding><encodedSpace><matrixSize>\
               <x>8</x><y>8</y></matrixSize></encodedSpace></encoding></ismrmrdHeader>";
    assert_eq!(first_encoded_matrix(two).unwrap(), Some([64, 32, 1]));
    let no_z = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>4</x><y>5</y>\
                </matrixSize></encodedSpace></encoding></ismrmrdHeader>";
    assert_eq!(first_encoded_matrix(no_z).unwrap(), Some([4, 5, 0]));
    assert_eq!(first_encoded_matrix("<ismrmrdHeader/>").unwrap(), None);
}

#[test]
fn an_axis_that_is_not_a_number_or_a_malformed_header_raises() {
    let bad = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>a</x></matrixSize>\
               </encodedSpace></encoding></ismrmrdHeader>";
    assert!(first_encoded_matrix(bad).is_err());
    assert!(first_encoded_matrix("<ismrmrdHeader>").is_err());
}

#[test]
fn the_kasper_recon_space_gives_its_matrix_and_spacing_in_metres() {
    let r = first_recon_space(&header(&[])).unwrap().unwrap();
    assert_eq!(r.matrix, (240, 292));
    let [dx, dy] = r.spacing_m();
    assert!(
        (dx - 190.0 / 240.0 / 1000.0).abs() < 1e-15 && (dy - 230.0 / 292.0 / 1000.0).abs() < 1e-15
    );
    // The raw kasper max |k| (3937.73, 3897.40 rad/m) lands inside +-pi.
    assert!(3937.73 * dx < std::f64::consts::PI && 3897.40 * dy < std::f64::consts::PI);
    assert_eq!(first_recon_space("<ismrmrdHeader/>").unwrap(), None);
}

#[test]
fn a_recon_space_without_its_field_of_view_or_with_a_zero_side_is_refused() {
    let no_fov = "<ismrmrdHeader><encoding><reconSpace><matrixSize><x>4</x><y>5</y></matrixSize>\
                  </reconSpace></encoding></ismrmrdHeader>";
    let e = first_recon_space(no_fov).unwrap_err().to_string();
    assert!(e.contains("must both give a positive x and y"), "{e}");
    let zero = header(&[]).replace("<x>240</x>", "<x>0</x>");
    assert!(first_recon_space(&zero).is_err());
}

#[test]
fn the_field_camera_basis_takes_kx_and_ky_from_the_x_and_y_labels() {
    let measured = header(&[
        ("kBasisType", super::HARMONICS),
        ("kBasisLabels", LABELS),
        ("kBasisMask", MEASURED),
    ]);
    assert_eq!(k_columns(&measured, 13).unwrap(), ([1, 2], true));
    let nominal = header(&[
        ("kBasisType", super::HARMONICS),
        ("kBasisLabels", LABELS),
        ("kBasisMask", NOMINAL),
    ]);
    assert_eq!(k_columns(&nominal, 8).unwrap(), ([1, 2], true));
    let e = k_columns(&measured, 8).unwrap_err().to_string();
    assert!(
        e.contains("13 masked labels for 8 trajectory dimensions"),
        "{e}"
    );
    let short = header(&[
        ("kBasisType", super::HARMONICS),
        ("kBasisLabels", LABELS),
        ("kBasisMask", "1, 1"),
    ]);
    assert!(
        k_columns(&short, 13)
            .unwrap_err()
            .to_string()
            .contains("is not one 0 or 1")
    );
}

#[test]
fn the_slice_geometry_or_no_basis_at_td_2_or_3_takes_columns_0_and_1() {
    let slice = header(&[
        ("kBasisType", super::SLICE_GEOMETRY),
        ("kBasisLabels", "Measurement, Phase, Slice"),
    ]);
    assert_eq!(k_columns(&slice, 3).unwrap(), ([0, 1], true));
    assert_eq!(k_columns(&header(&[]), 2).unwrap(), ([0, 1], false));
    assert_eq!(k_columns("<ismrmrdHeader/>", 3).unwrap(), ([0, 1], false));
}

#[test]
fn an_unknown_td_or_basis_is_refused_by_name() {
    for (xml, td) in [
        (header(&[]), 13),
        (header(&[("kBasisType", super::SLICE_GEOMETRY)]), 8),
        (header(&[("kBasisType", "zernike")]), 3),
    ] {
        let e = k_columns(&xml, td).unwrap_err().to_string();
        assert!(
            e.contains(&format!("trajectory of {td} dimensions with kBasisType")),
            "{e}"
        );
        assert!(e.contains("is not served"), "{e}");
    }
}
