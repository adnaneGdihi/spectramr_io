//! Decoding an opened NIfTI selection into the caller's buffer: the straight read, or the raw
//! range then a gather, a float conversion or the scale. Split from `nifti_data.rs`.

use super::convert::{scale_into, swap_in_place};
use super::dtype::cast_mut;
use super::limits::try_zeroed;
use super::nifti::{Result, fmt_err};
use super::nifti_complex::scale_complex_into;
use super::nifti_data::{Opened, Source, check_extent};
use super::nifti_float::{Want, convert};
use super::nifti_gzip::Stream;
use super::nifti_gzip_index as gz_index;
use super::uninit::read_exact_at_par;
use std::fs::File;

impl Opened {
    pub fn byte_range(&self) -> std::ops::Range<usize> {
        self.byte_start..self.byte_end()
    }

    /// Whether the stored byte order differs from this machine's.
    pub fn swap_needed(&self) -> bool {
        self.header.big_endian == cfg!(target_endian = "little") && self.header.dtype.size() > 1
    }

    /// The stored values are returned as they are (no scale, no float request).
    pub fn stored_values(&self) -> bool {
        self.scaling.is_none() && self.want == Want::Native
    }

    /// The range read from the file is the output, byte for byte, up to the swap.
    fn direct(&self) -> bool {
        self.stored_values() && self.gather.is_none()
    }

    fn swap_out(&self, out: &mut [u8]) {
        if self.swap_needed() {
            swap_in_place(out, self.header.dtype.swap_unit());
        }
    }

    /// Write the selection into `out`: `n_elems` values of `out_dtype()`. The caller has checked
    /// dtype and length.
    pub fn fill(self, out: &mut [u8]) -> Result<()> {
        let len = self.byte_range().len();
        match &self.source {
            Source::Caller => fmt_err("this plan has no source; decode it with fill_from"),
            Source::Shared(m) => self.fill_from(m, out),
            Source::Gz(gz) if self.direct() => {
                self.inflate_selection(gz, &mut out[..len])?;
                self.swap_out(&mut out[..len]);
                Ok(())
            }
            Source::File(f) if self.direct() => {
                read_exact_at_par(f, &mut out[..len], self.byte_start as u64)?;
                self.swap_out(&mut out[..len]);
                Ok(())
            }
            Source::Gz(gz) => {
                let mut raw = try_zeroed::<u8>(len, "the covering voxels")?;
                self.inflate_selection(gz, &mut raw)?;
                self.decode(&raw, out)
            }
            Source::File(f) => self.read_runs(f, out),
        }
    }

    /// The selection's stored values from a raw file (a gathered one run by run), swapped or converted.
    fn read_runs(&self, f: &File, out: &mut [u8]) -> Result<()> {
        let size = self.header.dtype.size();
        let bytes = self.n_elems * size;
        let read = |dst: &mut [u8]| match &self.gather {
            Some(g) => g.read_file(f, self.header.vox_offset, size, dst),
            None => Ok(read_exact_at_par(f, dst, self.byte_start as u64)?),
        };
        if self.stored_values() {
            read(&mut out[..bytes])?;
            self.swap_out(&mut out[..bytes]);
            return Ok(());
        }
        let mut picked = try_zeroed::<u8>(bytes, "the gathered voxels")?;
        read(&mut picked)?;
        self.convert(&picked, out)
    }

    /// The range's stored bytes into `raw`: skip to its start, read it, stop. Peak memory is the
    /// inflater's window, whatever the volume or the stream holds beyond the range.
    fn inflate_selection(&self, gz: &File, raw: &mut [u8]) -> Result<()> {
        let whole = self.ends_volume && self.byte_start as u64 == self.header.vox_offset;
        if let Some(got) = gz_index::read_part(gz, whole, self.byte_start as u64, raw)? {
            return check_extent(self, (self.byte_start + got) as u64, "inflated stream");
        }
        let mut s = Stream::of_file(gz);
        if s.skip(self.byte_start)? == self.byte_start {
            s.read_up_to(raw)?;
        }
        check_extent(self, s.pos as u64, "inflated stream")?;
        // A read to the volume's end checks every CRC left in the stream; others stop early.
        match self.ends_volume {
            true => s.verify_to_end(),
            false => s.verify_if_ended(),
        }
    }

    /// [`Opened::fill`] from an inflated stream that starts at the header.
    pub fn fill_from(&self, stream: &[u8], out: &mut [u8]) -> Result<()> {
        let src = &stream[self.byte_range()];
        if self.direct() {
            out[..src.len()].copy_from_slice(src);
            self.swap_out(&mut out[..src.len()]);
            return Ok(());
        }
        self.decode(src, out)
    }

    /// `cover` (the range's stored bytes) into `out`, gathering the selection first when needed.
    fn decode(&self, cover: &[u8], out: &mut [u8]) -> Result<()> {
        let Some(g) = &self.gather else {
            return self.convert(cover, out);
        };
        let size = self.header.dtype.size();
        let bytes = self.n_elems * size;
        if self.stored_values() {
            g.copy(cover, size, &mut out[..bytes]);
            self.swap_out(&mut out[..bytes]);
            return Ok(());
        }
        let mut picked = try_zeroed::<u8>(bytes, "the gathered voxels")?;
        g.copy(cover, size, &mut picked);
        self.convert(&picked, out)
    }

    /// `src` (the selection's stored values, in order) into `out`: scaled, or as float32/float64.
    fn convert(&self, src: &[u8], out: &mut [u8]) -> Result<()> {
        let swap = self.header.big_endian == cfg!(target_endian = "little");
        if self.want != Want::Native {
            let dt = self.header.dtype;
            return convert(dt, src, swap, self.scaling, self.want, self.n_elems, out);
        }
        let (slope, inter) = self
            .scaling
            .expect("a native conversion is the scaled path");
        if self.header.dtype.is_complex() {
            let dst = cast_mut::<[f64; 2]>(out, self.n_elems)?;
            return scale_complex_into(self.header.dtype, src, swap, slope, inter, dst);
        }
        let dst = cast_mut::<f32>(out, self.n_elems)?;
        scale_into(self.header.dtype, src, swap, slope, inter, dst)
    }
}
