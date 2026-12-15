# Responsibility map

One row per **responsibility** (`responsibilities.csv`) and one row per **file** (`files.csv`). Agents read these
before writing code: if the capability you are about to add already has an ID, **reuse or extend its
`canonical_file`**; do not create a second owner.

## Protocol for agents

1. `grep -i <keyword> responsibilities.csv` (name, definition, keywords) for the capability you need.
2. Hit with `status=owned`: extend `canonical_file` (or call it). Never reimplement.
3. Hit with `status=split`: the responsibility is deliberately split by backend (`cpu`/`cuda`) or stage;
   add your code to the file whose `backend` matches, behind the same contract.
4. Hit with `status=duplicate`: two owners exist. Do not add a third; open/continue the consolidation.
5. No hit: add a new ID row **in the same change** as the file, then add the file row. Run `python check_map.py`.
6. Moving, splitting or deleting a file: update `files.csv` in the same commit.

## `responsibilities.csv`

| column | meaning |
|---|---|
| `id` | `R-<AREA>-<NNN>`, stable, never reused or renumbered |
| `area` | the directory group that owns it |
| `name` | short capability name (backend-agnostic: "centred FFT", not "CUDA FFT") |
| `definition` | one sentence: what it does, and what it explicitly does not |
| `keywords` | `;`-separated search terms, including synonyms and the spellings used in code |
| `canonical_file` | the one file to extend for this responsibility |
| `status` | `owned` · `split` (by backend/stage on purpose) · `duplicate` (two owners; to consolidate) |
| `notes` | contract, invariants, or the other owner for `split`/`duplicate` |

## `files.csv`

| column | meaning |
|---|---|
| `path` | repo-relative path |
| `loc` | line count when the row was written |
| `backend` | `cpu` · `cuda` · `py` · `shared` · `build` |
| `role` | `owner` (is the canonical file of its primary ID) · `impl` (part of an owner's implementation) · `shim` (thin PyO3/re-export layer) · `glue` (wiring, `mod.rs`) · `test-support` · `build` |
| `ids` | `;`-separated responsibility IDs; the **first is primary**, the rest are secondary |
| `summary` | one line: what the file does that its neighbours do not |

`python check_map.py` validates both files against the tree: every source file has exactly one row, every
ID exists, every `owner` row is its ID's `canonical_file`, and every ID has one canonical file.
A `.cu`/`.cuh` kernel has no row of its own: it is covered by the row of the same-stem `.rs` in its directory (or that directory's `mod.rs`), and the check enforces it.
`python check_map.py --merge` rebuilds the two CSVs from `parts/`.
