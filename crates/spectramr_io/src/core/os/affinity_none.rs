//! No thread placement off Linux: a request for it raises, it is never ignored.

use std::io;

#[derive(Clone, Copy)]
pub struct CpuSet;

fn unsupported() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "cpus=... (thread affinity) is supported on Linux only",
    )
}

impl CpuSet {
    pub const MAX: usize = 0;

    pub fn empty() -> Self {
        Self
    }

    pub fn allowed() -> io::Result<Self> {
        Err(unsupported())
    }

    pub fn contains(&self, _cpu: usize) -> bool {
        false
    }

    pub fn insert(&mut self, _cpu: usize) {}

    pub fn bind_current_thread(&self) -> io::Result<()> {
        Err(unsupported())
    }
}
