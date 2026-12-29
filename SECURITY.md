# Security policy

## Supported versions

Fixes go into the newest release on PyPI. Older versions are not patched.

## Report a vulnerability

Use GitHub's private form:
<https://github.com/adnaneGdihi/spectramr_io/security/advisories/new>. Do not open a public issue.

Include the version, what an attacker can do, and a file or script that shows it. **Do not send patient
data**; a synthetic file is enough.

The readers parse untrusted binary files (DICOM, HDF5, TWIX, NIfTI, MAT, images). A crafted file that
causes a crash, memory corruption or unbounded memory use is in scope.

## Verify a release

Files of releases after 0.1.1 carry a signed build record:

```bash
gh attestation verify <file> --repo adnaneGdihi/spectramr_io
```
