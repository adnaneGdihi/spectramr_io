# PlaneSpec

The plan specification and the duplicates removed at the switch.

## PlaneSpec (`plan/`, `plan/canonical_json.rs`, `py/plane_spec.rs`, not wired)

`plane_table()` lists what the plane serves as `{area: {kind: {status, options, reason}}}`, status
`served`, `python_step`, `planned` or `refused` (a planned or refused row carries its reason).
Each area is read from the registry that already decides it; nothing is listed twice:

| Area | Read from |
|---|---|
| `collate` | `collate::STRATEGIES` |
| `dataset` | `datasets/sources.rs` `listing()` (the `SOURCES` kinds, then the old-name `ALIASES`) |
| `degrade` | `degrade/table.rs` (`listing()`, kind `<source>/<axis>`; `lookup()` shares its reason text) |
| `head` | `datasets/heads.rs`: the stages each `sources!` row declares at the head of its items, and the `head.<Stage>.<option>` options an arm may give them |
| `mask` | `masks/family.rs` `GEOMETRIES` (the binding's `match` now reads it) |
| `rule` | `plan/rules.rs` (a rule's options are the values Rust serves), from the name tables its parse sites read (`INTERLEAVED_DTYPE`, `RealInput`, `Pairing`, `Magnitude`, `ZeroStd`, `PatchDims`, `MASK_SEED`, `CastNan`); Python's `plane_spec/rules.py` holds the owner values and every shell that hands one to Rust reads it there |
| `stage` | `transforms/stage_kinds.rs`: `STAGES` (the names `py/classes/stage_args*` dispatch on, with the option lists a spec's declared options and `plane_project_check` are held to), `ALIASES` (the 9 registry names, each served by its class's row, no options of their own), `TREES` (`Compose`, `OneOf`, `TracedCompose`) and `PYTHON_STEPS` (4 rows, status `python_step`) |
| `writer` | `core/publish.rs` `FORMATS` (the plane `WriterService` registry refuses any other format); the `OUTPUT_FORMATS` rows a spec's writer (`data.modes.infer.output`) may name list `OUTPUT_OPTIONS`, the `ModeOutputSchema` fields bar `format`, and the encoder-only rows list none |

Counts, printed by this script over `spectramr_io.plane_table()` (2026-12-14, release/0.1):

```python
import collections, spectramr_io as n
for area, rows in sorted(n.plane_table().items()):
    c = collections.Counter(r["status"] for r in rows.values())
    opts = "listed" if all(r["options"] is not None for r in rows.values()) else "not yet listed"
    print(f"| `{area}` | {len(rows)} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" | {opts} |")
```

| Area | Rows | By status | Options |
|---|---|---|---|
| `collate` | 7 | served 7 | not yet listed |
| `dataset` | 29 | served 29 | listed |
| `degrade` | 92 | refused 5, served 87 | listed |
| `head` | 42 | served 42 | listed |
| `mask` | 13 | served 13 | not yet listed |
| `rule` | 8 | served 8 | listed |
| `stage` | 114 | python_step 4, served 110 | not yet listed |
| `writer` | 7 | served 7 | listed |

Not yet listed: readers (separate functions, no name table), the patch route
(`patches.plan.source` and `slice_source` are decided in Python's `patch_plan.py`; no Rust code
reads them), and the options of `collate` and `mask` rows, of the stock stages
and of the `python_step` rows (read by name at run time through `Params` and `Options`, or as Python
attributes in `stage_args*`).
A spec naming an unlisted area or option is refused.

`plane_spec_check(bytes)` accepts only the canonical text Python's `canonical.dumps` writes (a
strict parser, no re-serialisation: whitespace, unsorted or duplicate keys, a non-`ensure_ascii`
escape or a float that is not Python's `repr` is refused; at most 4 MiB), version 1, exactly the
keys of the sections Rust reads (datasets, chain, collate, rules, writers; the loader, patches,
precision and seeds sections are Python owner records and need only be objects), then returns
blake2b-256 of the bytes once every kind, option and rule id is served. One walk collects the
items; `plane_spec_digest(bytes)` stops after it, so `PlaneSpec.from_bytes` decodes a spec Rust
does not yet serve. A refusal raises
`PlaneRefused(area, kind, option, reason)`. Python's `validate_plane_spec` calls the Rust check;
there is no second decision.

## Duplicates removed at the switch

`SeqPhilox` (`kernels/philox.rs`, with its device twin in `masks/poisson.cu`) is not one of them: the owner
ruled (2026-12-15) it is permanent.

Each item below exists twice today, once in the path that runs and once in the plane. The owner
ruled (2026-12-04) that each goes when production switches to the plane, not before:

- **Precision plan.** `src/spectramr/data/precision.py` and `sample/precision.rs` with
  `py/precision.rs` both decide the held and computed dtypes.
- **Seed derivation.** `spectramr.core.seeding._hash` and `rng/seed.rs::derive_seed` both derive
  stream seeds; `rng/seed_golden_tests.rs` keeps them byte-identical until one goes.
- **Writer write paths.** `data/plane/writers/` keeps its own write path beside `data/writers/`:
  `WriterService` (`write_volume`, `write_arrays`, `write_image`, `write_image_grid`), the `WRITER`
  instance, `_slice_last` (a view, where the owner copies to C order) with `_ARRANGE` bound to it,
  `_VOLUME_PAYLOADS`, `OutputWriter` (`__init__`, `_resolve_filename`,
  `_extension_for_format`), `VolumeAssembler` (`__init__`, `add`, `discard`, `file_ids`, `volume`,
  `written`) and `KSpaceVolumeExporter` (`__init__`, `finish`). The tables, `VolumeLayout`,
  `format_for`, `_array_payload`, `_require`, the encoder settings and the k-space export names
  are imported from `data/writers/` until then, so both paths share one object of each.
