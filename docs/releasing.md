# Releasing

`main` is stable and `dev` is unstable. A tag `vX.Y.Z` on `main` publishes a release; a tag
`dev-build-*` on the head of `dev` publishes a pre-release (`.github/workflows/dev-publish.yml`).

## One release

1. On `dev`, set the version in `pyproject.toml` and `crates/spectramr_io/Cargo.toml` (then refresh
   `Cargo.lock` with `cargo update -p spectramr_io`) and give `CHANGELOG.md` a heading for it.
   Merge `dev` into `main`.
2. Rehearse: run the `release` workflow by hand on `main`. It builds and checks, and publishes nothing.
3. Push the tag: `git tag vX.Y.Z origin/main && git push origin vX.Y.Z`. This creates the GitHub
   release and leaves the `pypi` job waiting for approval.
4. Zenodo archives the GitHub release by itself, within about a minute, as a new version of
   [10.5281/zenodo.25610808](https://doi.org/10.5281/zenodo.25610808). Check that it appeared there.
5. Approve the waiting `pypi` job.

Steps 3 to 5 cannot be undone. The tag cannot be moved, a published Zenodo record cannot be deleted,
and PyPI never accepts the same file name twice, so a wrong wheel costs a version number.

## Zenodo

The repository is switched on in Zenodo's GitHub settings, so every GitHub release is published there at
once, with the metadata of `.zenodo.json` and the source as a zip. There is no draft to review: check
`.zenodo.json` before the tag.

The `zenodo` workflow is the fallback for a release that Zenodo missed. **Do not run it for a release that
is already there**: it would add the same version a second time.

## One-time setup

| Where | What |
|---|---|
| GitHub environment `pypi` | required reviewer; deployment tags `v*` |
| GitHub environment `pypi-dev` | deployment tags `dev-build-*` |
| GitHub environment `zenodo` | required reviewer; deployment branch `main`; secret `ZENODO_TOKEN_IO` |
| pypi.org | trusted publishers for `spectramr-io`: `release.yml` with `pypi`, `dev-publish.yml` with `pypi-dev` |
| GitHub variable | `PUBLISH_PYPI` = `true`, set last |

Create the environments before the first run. GitHub creates a missing environment without a
reviewer, and the job then runs without asking.
