//! The one reading of a dataset file's format from its name, whatever its case: every family that
//! picks a reader by suffix asks here.

use std::path::Path;

/// `Path(path).suffix.lower()`, with `.nii.gz` kept whole.
pub(super) fn suffix(path: &str) -> String {
    let p = Path::new(path);
    let ext = |q: &Path| {
        q.extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
    };
    match ext(p).unwrap_or_default().as_str() {
        ".gz"
            if p.file_stem()
                .is_some_and(|s| s.to_string_lossy().to_lowercase().ends_with(".nii")) =>
        {
            ".nii.gz".into()
        }
        s => s.into(),
    }
}

/// Whether `path` is a NIfTI file by its suffix.
pub(super) fn is_nifti(path: &str) -> bool {
    matches!(suffix(path).as_str(), ".nii" | ".nii.gz")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_suffix_is_read_in_any_case_and_nii_gz_is_one() {
        for (path, want) in [
            ("/d.x/a.NPY", ".npy"),
            ("a.dscalar.nii", ".nii"),
            ("a.b.Nii.GZ", ".nii.gz"),
            ("a.npy.gz", ".gz"),
            ("/d.npy/a", ""),
        ] {
            assert_eq!(suffix(path), want, "{path}");
        }
        assert!(is_nifti("a.NII") && is_nifti("a.nii.gz") && !is_nifti("a.gz"));
    }
}
