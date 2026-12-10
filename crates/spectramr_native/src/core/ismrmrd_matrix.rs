//! The image size `IsmrmrdKspaceDataset` falls back to when no `im_size` is declared, read off the
//! XML header with `ismrmrd_xml`'s scanner: an unparsable header or axis raises its error.

use super::error::Result;
use super::ismrmrd_xml::{Header, leaves};

/// `IsmrmrdStrategy._parse_header`'s `encoded_matrix`: `[x, y, z]` of the FIRST `<encoding>`'s
/// `encodedSpace/matrixSize`, an absent axis read as 0; `None` when that encoding has none.
pub fn first_encoded_matrix(xml: &str) -> Result<Option<[i64; 3]>> {
    let leaves = leaves(xml)?;
    let at = |ax: &str| {
        let p = format!("ismrmrdHeader/encoding/encodedSpace/matrixSize/{ax}");
        leaves.iter().find(|(q, _, e)| *e == 1 && *q == p)
    };
    if ["x", "y", "z"].iter().all(|ax| at(ax).is_none()) {
        return Ok(None);
    }
    let mut v = [0i64; 3];
    for (slot, ax) in v.iter_mut().zip(["x", "y", "z"]) {
        if let Some((p, t, _)) = at(ax) {
            *slot = Header::num(p, t)?;
        }
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::first_encoded_matrix;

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
}
