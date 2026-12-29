//! Pulseq `.seq` text files (format 1.4.x and 1.5.x, spec CC BY 4.0, M. Zaitsev et al.):
//! reader, timeline (k-space, b-value, echo and repetition times from the played events) and a
//! spin-echo writer. Written from the specification; no Pulseq code is copied.

mod design;
mod distort;
mod emit;
mod events;
mod ext;
mod lines;
mod md5;
mod moments;
mod parse;
mod played;
mod program;
mod protocol;
mod rf_adc;
mod rf_query;
mod sampled;
mod scaled;
mod shapes;
mod timeline;
mod walk;
mod wave;
mod write;

#[cfg(test)]
pub(crate) mod tests;

pub use distort::Gradients;
pub use events::{Adc, Block, Grad, Offset, Rf, RfUse};
pub use md5::md5_hex;
pub use moments::{lags, moments};
pub use parse::{Sequence, Signature, read};
pub use program::{Period, Program, Readout, Segment, program, program_full, program_with};
pub use protocol::{Axis, SpinEchoProtocol};
pub use rf_adc::{Pulses, frequency};
pub use rf_query::{PulseEvent, PulseShape, adc_frequencies, pulse_events, pulses, roles};
pub use sampled::gradients;
pub use timeline::{AdcEvent, Excitation, Timeline, timeline};
pub use write::write_spin_echo;

/// Proton gyromagnetic ratio of the Pulseq toolboxes, Hz/T.
pub const GAMMA_HZ_PER_T: f64 = 42.576e6;
