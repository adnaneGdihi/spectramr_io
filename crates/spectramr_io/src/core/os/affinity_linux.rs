//! Thread placement with `sched_setaffinity`.

use std::io;

/// A set of CPUs as the kernel takes it.
#[derive(Clone, Copy)]
pub struct CpuSet(libc::cpu_set_t);

// SAFETY: `cpu_set_t` is a plain bit array; it holds no pointers.
unsafe impl Send for CpuSet {}
unsafe impl Sync for CpuSet {}

impl CpuSet {
    /// One past the largest CPU number a set can hold.
    pub const MAX: usize = 8 * size_of::<libc::cpu_set_t>();

    pub fn empty() -> Self {
        // SAFETY: `cpu_set_t` is plain data, all-zero is the empty set.
        Self(unsafe { std::mem::zeroed() })
    }

    /// The CPUs the calling thread may run on.
    pub fn allowed() -> io::Result<Self> {
        let mut set = Self::empty();
        // SAFETY: the set is writable for its own size; pid 0 is the calling thread.
        let rc = unsafe { libc::sched_getaffinity(0, size_of_val(&set.0), &mut set.0) };
        match rc {
            0 => Ok(set),
            _ => Err(named("sched_getaffinity")),
        }
    }

    pub fn contains(&self, cpu: usize) -> bool {
        // SAFETY: `cpu < MAX` keeps CPU_ISSET inside the set.
        cpu < Self::MAX && unsafe { libc::CPU_ISSET(cpu, &self.0) }
    }

    pub fn insert(&mut self, cpu: usize) {
        if cpu < Self::MAX {
            // SAFETY: `cpu < MAX` keeps CPU_SET inside the set.
            unsafe { libc::CPU_SET(cpu, &mut self.0) };
        }
    }

    /// Restricts the calling thread to the set.
    pub fn bind_current_thread(&self) -> io::Result<()> {
        // SAFETY: `self.0` is a valid set of its own size; pid 0 is the calling thread.
        let rc = unsafe { libc::sched_setaffinity(0, size_of_val(&self.0), &self.0) };
        match rc {
            0 => Ok(()),
            _ => Err(named("sched_setaffinity")),
        }
    }
}

fn named(call: &str) -> io::Error {
    let e = io::Error::last_os_error();
    io::Error::new(e.kind(), format!("{call}: {e}"))
}
