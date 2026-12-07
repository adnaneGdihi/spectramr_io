//! The `synthetic` route (`DatasetInstantiator._create_synthetic_dataset`): item `i` is draw `j`
//! (the entry's `slice`, the owner's subject index) of `input = 0.5 z + 0.5`,
//! `target = input + 0.1 z'` (`z`, `z'` standard normals of shape `(1, H, W, D)`, float64 under a
//! float64 plan, else float32) held as `plan.as_float`, `mri` a second image over the target's
//! tensor, `physics` float32 `(1, 4)` uniforms in `[0, 1)`, then the entry's `file_id`.
//!
//! The owner draws every subject once, from torch's global generator; here draw `j` is
//! `StageCtx::run_stream("synthetic", j)`, keyed on the draw scope's root alone, so an item is
//! the same on every pass and worker of a run, as the owner's, and differs between items. A draw
//! outside a draw scope raises. Values equal the owner's in distribution only (Philox normals and
//! uniforms, `rng::Stream`). Peak memory: the item plus `2 H W D` draws.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::math::Real;
use super::super::rng::Stream;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot};
use super::super::transforms::stage::StageCtx;
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::pde_item::{arrays, pde_item_with};

/// The stream name of the subjects' draws.
pub const OP: &str = "synthetic";

pub struct Synthetic {
    /// `(H, W, D)`.
    patch: [usize; 3],
    plan: PrecisionPlan,
}

impl Family for Synthetic {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let p = o.ints("patch")?;
        let patch: [i64; 3] = p
            .as_slice()
            .try_into()
            .map_err(|_| Error::Value(format!("synthetic option patch: {p:?} is not (H, W, D)")))?;
        if patch.iter().any(|&n| n < 1) {
            return Err(Error::Value(format!(
                "synthetic option patch: {p:?} must be positive"
            )));
        }
        Ok(Synthetic {
            patch: patch.map(|n| n as usize),
            plan: o.precision()?,
        })
    }

    fn draws(&self) -> bool {
        true
    }

    fn item(&self, _i: usize, e: &Entry, key: &Key) -> Result<Item> {
        let j = e
            .slice
            .ok_or_else(|| Error::Value("synthetic entry lacks its draw index".into()))?;
        let stream = StageCtx::new(key.clone(), 0, 1).run_stream(OP, &j.to_string())?;
        self.assemble(e, &stream)
    }
}

impl Synthetic {
    /// The item of entry `e` from its draw stream.
    pub fn assemble(&self, e: &Entry, s: &Stream) -> Result<Item> {
        let [h, w, d] = self.patch;
        let n = h * w * d;
        let shape = [1, h, w, d];
        let pair = if self.plan.float_dtype(DType::F32) == DType::F64 {
            let mut z = vec![0.0f64; 2 * n];
            s.fill_normal_f64(0, &mut z)?;
            arrays(pair(&z, 0.5, 0.1), &shape)?
        } else {
            let mut z = vec![0.0f32; 2 * n];
            s.fill_normal_f32(0, &mut z)?;
            arrays(pair(&z, 0.5, 0.1), &shape)?
        };
        let mut physics = vec![0.0f32; 4];
        s.fill_uniform_f32(0, &mut physics)?;
        let physics = Slot::Array {
            data: Array::owned(&[1, 4], physics)?,
            bool: false,
        };
        pde_item_with(
            e,
            &self.plan,
            pair.0,
            pair.1,
            vec![("physics".into(), physics)],
        )
    }
}

/// `(z[..n] * a + a, input + z[n..] * b)`, in the owner's operation order.
pub fn pair<T: Real>(z: &[T], a: f64, b: f64) -> (Vec<T>, Vec<T>) {
    let (a, b) = (T::from_f64(a), T::from_f64(b));
    let (z0, z1) = z.split_at(z.len() / 2);
    let input: Vec<T> = z0.iter().map(|&v| v * a + a).collect();
    let target = input.iter().zip(z1).map(|(&x, &v)| x + v * b).collect();
    (input, target)
}
