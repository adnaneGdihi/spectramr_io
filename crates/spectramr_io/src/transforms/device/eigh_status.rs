//! The two status codes every stage that eigendecomposes reports, with the text they share.

pub const NONFINITE: i32 = 4;
pub const QL: i32 = 5;

/// The host's text for an eigendecomposition failure; `None` for any other code.
pub fn message(code: i32, file_id: &str) -> Option<String> {
    match code {
        NONFINITE => Some(format!(
            "{file_id}: eigh: the matrix holds a non-finite value"
        )),
        QL => Some(format!("{file_id}: eigh: QL iteration did not converge")),
        _ => None,
    }
}
