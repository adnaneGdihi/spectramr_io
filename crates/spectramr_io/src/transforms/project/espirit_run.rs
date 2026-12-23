//! The [`EspiritSensitivity`] stage's run: source selection, the cache, the owner's ACS refusals
//! (`coil_sensitivity.py:714-735`), the per-slice estimate and the stamps.

use super::super::super::coils::espirit::{Espirit, espirit_threads};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::centred;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::Array;
use super::super::super::sample::cast::magnitude;
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, Warning};
use super::coils::MAPS;
use super::espirit_disk::Disk;
use super::espirit_stage::{EspiritSensitivity, IDENTITY, Key, py_str};
use num_complex::{Complex, Complex32};

impl EspiritSensitivity {
    pub(crate) fn refuse_acs(
        &self,
        c: usize,
        (h, w): (usize, usize),
        (ah, aw): (usize, usize),
    ) -> Result<()> {
        let k = self.kernel_size;
        if ah < k || aw < k {
            return Err(Error::Value(format!(
                "ESPIRiT ACS region ({ah}x{aw}) must be >= kernel_size ({k}) in both dimensions; \
                 increase acs_size or reduce kernel_size."
            )));
        }
        let (patches, unknowns) = ((ah - k + 1) * (aw - k + 1), k * k * c);
        if patches < unknowns {
            let side = k - 1 + (1.5 * unknowns as f64).sqrt().ceil() as usize;
            let viable = side.min(h.min(w));
            return Err(Error::Value(format!(
                "ESPIRiT calibration is rank-deficient: {patches} ACS patches ({ah}x{aw}, kernel \
                 {k}) < {unknowns} unknowns (kernel²·coils = {k}²·{c}). Reduce kernel_size or \
                 raise acs_size to at least {viable} (espirit_min_acs_size for {c} coils at \
                 kernel {k}). Only widen the ACS over a FULLY SAMPLED region -- growing it past \
                 an undersampling mask pulls zero-filled lines into the calibration."
            )));
        }
        Ok(())
    }

    fn recipe(&self) -> Espirit {
        Espirit {
            kernel_size: self.kernel_size,
            sigma_threshold: 0.02,
            eigen_threshold: self.eigen_threshold,
            phase_ref_coil: 0,
            max_n_keep: None,
        }
    }

    /// `(C, H, W, D)` maps of the `(D, C, H, W)` slices, in the source's complex width.
    fn estimate(
        &self,
        z: &[Complex32],
        dims: [usize; 4],
        wide: bool,
        t: usize,
    ) -> Result<Array<'static>> {
        let [d, c, h, w] = dims;
        let (rows, cols) = (centred(h, self.acs_size), centred(w, self.acs_size));
        self.refuse_acs(c, (h, w), (rows.len(), cols.len()))?;
        let e = self.recipe();
        let mut m = vec![Complex32::default(); z.len()];
        for (zi, mi) in z.chunks_exact(c * h * w).zip(m.chunks_exact_mut(c * h * w)) {
            espirit_threads(zi, (c, h, w), rows.clone(), cols.clone(), &e, mi, t)?;
        }
        let mut out = m.clone();
        permute_threads(&m, &[d, c, h, w], &[1, 2, 3, 0], &mut out, t)?;
        if wide {
            let z64 = out
                .iter()
                .map(|z| Complex::new(f64::from(z.re), f64::from(z.im)));
            return Array::owned(&[c, h, w, d], z64.collect::<Vec<_>>());
        }
        Array::owned(&[c, h, w, d], out)
    }
}

impl Stage for EspiritSensitivity {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let t = ctx.threads;
        let published = !matches!(
            s.get("coil_maps_source"),
            None | Some(Entry::Meta(Meta::None))
        );
        if published && s.contains(MAPS) {
            return self.check_published(s);
        }
        let Some(source) = self.keys.iter().find(|k| s.contains(k)).cloned() else {
            if !self.strict {
                return Ok(());
            }
            let keys: Vec<String> = s.sorted_keys().into_iter().map(str::to_string).collect();
            return Err(Error::Value(format!(
                "espirit_sensitivity found no k-space to calibrate from (looked for {}, subject \
                 has {}). Returning the subject unchanged would leave a consumer's maps absent \
                 with no error, so this raises; pass strict=False to opt out deliberately.",
                pyrepr::list(&self.keys),
                pyrepr::list(&keys)
            )));
        };
        let img = s.image(&source)?;
        let (x, affine) = (img.data(), *img.affine());
        let sh = x.shape().to_vec();
        let (z, c, wide) = Self::slices(x, t)?;
        let (h, w, d) = (sh[1], sh[2], sh[3]);
        let (rows, cols) = (centred(h, self.acs_size), centred(w, self.acs_size));
        let (mut acs, mut acquired, mut total) = (Vec::new(), 0usize, 0usize);
        for plane in z.chunks_exact(h * w) {
            for row in plane.chunks_exact(w).skip(rows.start).take(rows.len()) {
                for v in &row[cols.clone()] {
                    acquired += usize::from(v.re != 0.0 || v.im != 0.0);
                    total += 1;
                    acs.extend_from_slice(&v.re.to_le_bytes());
                    acs.extend_from_slice(&v.im.to_le_bytes());
                }
            }
        }
        let estimate = || self.estimate(&z, [d, c, h, w], wide, t);
        let maps = if let Some(cache) = &self.cache {
            let id: Vec<String> = (IDENTITY.iter().filter(|n| s.contains(n)))
                .map(|n| format!("{n}={}", py_str(s.get(n))))
                .collect();
            let key: Key = (
                id.join("\u{1f}"),
                source.clone(),
                sh.clone(),
                x.dtype().name().to_string(),
                acs,
            );
            let out = ([c, h, w, d], if wide { DType::C128 } else { DType::C64 });
            let maps = cache.get_or(key, (self.acs_size, &self.recipe()), out, estimate)?;
            let stopped = cache.disk.as_ref().and_then(Disk::write_warning);
            (ctx.warnings).extend(stopped.map(|message| Warning { message }));
            maps
        } else {
            estimate()?
        };
        let sensitivity = magnitude(&maps, t)?;
        let fraction = acquired as f32 / total.max(1) as f32;
        s.insert(
            "espirit_calibration_source".into(),
            Entry::Meta(Meta::Str(source)),
        );
        s.insert_array(
            "espirit_acs_sampled_fraction",
            Array::owned(&[], vec![fraction])?,
            false,
        );
        let image = |a| Image::new(a, Some(affine), Kind::Scalar, Domain::Image).map(Entry::Image);
        s.insert(MAPS.into(), image(maps)?);
        s.insert("sensitivity".into(), image(sensitivity)?);
        Ok(())
    }
}
