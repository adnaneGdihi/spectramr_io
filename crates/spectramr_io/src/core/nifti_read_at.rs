//! Bytes at an offset of the (inflated) file an [`Opened`] holds, read from the source it already
//! has: the open file, the compressed file inflated forward, or the cached inflated stream.

use super::error::{Error, Result};
use super::nifti_data::{Opened, Source};
use super::nifti_gzip::Stream;
use std::io::ErrorKind;
use std::os::unix::fs::FileExt;

impl Opened {
    /// Fills `buf` from byte `at`; `false` when the file ends first.
    pub fn read_exact_at(&self, at: u64, buf: &mut [u8]) -> Result<bool> {
        match &self.source {
            Source::File(f) => match f.read_exact_at(buf, at) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
                Err(e) => Err(e.into()),
            },
            Source::Gz(gz) => {
                let (mut s, at) = (Stream::of_file(gz), at as usize);
                Ok(s.skip(at)? == at && s.read_up_to(buf)? == buf.len())
            }
            Source::Shared(block) => {
                let bytes: &[u8] = block;
                let end = usize::try_from(at)
                    .ok()
                    .and_then(|s| Some((s, s.checked_add(buf.len())?)))
                    .filter(|&(_, e)| e <= bytes.len());
                Ok(end.is_some_and(|(s, e)| {
                    buf.copy_from_slice(&bytes[s..e]);
                    true
                }))
            }
            Source::Caller => Err(Error::Value("this plan has no source to read".into())),
        }
    }
}
