/// Modes of a stage whose CUDA path exists or is planned but which that path cannot run yet:
/// `stage:<kind>[<mode>]`, with the reason. A ratchet: rows only leave.
const MISSING_MODES: &[(&str, &str)] = &[
];

/// The most rows [`MISSING_MODES`] may hold.
const MODES_CEILING: usize = 0;
