//! The head stages that only relabel, re-index or concatenate, on a batch: `ConcatRole` and
//! `ContrastViews` here, the repetition-group ones in `heads_rep`. Each is a list of strided
//! copies (`copies`) from the batch's tensors into its outputs, described from shapes, options
//! and the items' host stamps (`meta`); the stamps a host stage removes are the plan's `drops`.
//!
//! A batch tensor is the items stacked: `(B, *item)`. Integer stamps the host stage writes come
//! out as the host collate gives them, an `int64 (B,)` tensor, uploaded into their buffer.
//!
//! Plan tables: `u64` byte length of the per-item `int64` offset table, the table, then per
//! upload a `u64` output index, a `u64` byte count and the bytes padded to 8.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::stage::concat_role::ConcatRole;
use super::super::stage::contrast_views::ContrastViews;
use super::copies::{Copy, encode, kind, strides};
use super::{Call, Output, Plan, TensorDesc, batch, build, input, meta};

/// A plan of copies under construction.
pub struct Builder<'a> {
    pub call: &'a Call<'a>,
    pub plan: Plan,
    copies: Vec<Copy>,
    tab: Vec<i64>,
    uploads: Vec<(usize, Vec<u8>)>,
}

impl<'a> Builder<'a> {
    pub fn new(call: &'a Call<'a>) -> Self {
        Builder {
            call,
            plan: Plan::default(),
            copies: Vec::new(),
            tab: Vec::new(),
            uploads: Vec::new(),
        }
    }

    /// The read index of input `key`.
    pub fn read(&mut self, key: &str) -> Result<(usize, &'a TensorDesc)> {
        let t = input(self.call, key)?;
        let i = match self.plan.reads.iter().position(|k| k == key) {
            Some(i) => i,
            None => {
                self.plan.reads.push(key.into());
                self.plan.reads.len() - 1
            }
        };
        Ok((i, t))
    }

    /// A new output; its index.
    pub fn output(&mut self, key: &str, shape: Vec<usize>, dtype: DType) -> usize {
        self.plan.outputs.push(Output {
            key: key.into(),
            shape,
            dtype,
        });
        self.plan.outputs.len() - 1
    }

    /// Copy the box `n` (in elements, axes of the source's shape order) of input `src` from
    /// element offset `so` with element strides `ss` into output `dst` at `dof`, strides `ds`.
    /// `pick` adds one source element offset per index of axis 0.
    #[allow(clippy::too_many_arguments)]
    pub fn copy(
        &mut self,
        (src, from): (usize, DType),
        (dst, to): (usize, DType),
        n: &[usize],
        (so, ss): (i64, &[i64]),
        (dof, ds): (i64, &[i64]),
        pick: Option<&[i64]>,
    ) -> Result<()> {
        let (kd, k) = kind(from, to)?;
        let ki = k as i64;
        let (mut n, mut ss, mut ds) = (n.to_vec(), ss.to_vec(), ds.to_vec());
        ss.iter_mut().chain(ds.iter_mut()).for_each(|v| *v *= ki);
        if k == 2 {
            n.push(2);
            ss.push(1);
            ds.push(1);
        }
        let tab = pick.map(|p| {
            let at = self.tab.len();
            self.tab.extend(p.iter().map(|v| v * ki));
            at
        });
        self.copies.push(Copy {
            src,
            dst,
            kind: kd,
            n,
            ss,
            ds,
            so: so * ki,
            dof: dof * ki,
            tab,
        });
        Ok(())
    }

    /// A copy already in units (each side's real parts), with its own kind.
    pub fn copy_units(&mut self, c: Copy) {
        self.copies.push(c);
    }

    /// Input `src` whole into output `dst` at channel (axis 1) offset `at`.
    pub fn place(&mut self, src: &str, dst: usize, at: usize) -> Result<()> {
        self.place_on(src, dst, 1, at)
    }

    /// Input `src` whole into output `dst` at offset `at` of axis `axis`.
    pub fn place_on(&mut self, src: &str, dst: usize, axis: usize, at: usize) -> Result<()> {
        let (i, t) = self.read(src)?;
        let o = self.plan.outputs[dst].clone();
        let ds = strides(&o.shape);
        let dof = at as i64 * ds.get(axis).copied().unwrap_or(0);
        self.copy(
            (i, t.dtype),
            (dst, o.dtype),
            &t.shape,
            (0, &strides(&t.shape)),
            (dof, &ds),
            None,
        )
    }

    /// An `int64 (B,)` output `key` holding `vals`, uploaded.
    pub fn ints(&mut self, key: &str, vals: &[i64]) {
        let o = self.output(key, vec![vals.len()], DType::I64);
        self.uploads
            .push((o, vals.iter().flat_map(|v| v.to_ne_bytes()).collect()));
    }

    pub fn drop_key(&mut self, key: &str) {
        if !self.plan.drops.iter().any(|k| k == key) {
            self.plan.drops.push(key.into());
        }
    }

    pub fn finish(mut self) -> Plan {
        let mut t = (8 * self.tab.len() as u64).to_ne_bytes().to_vec();
        t.extend(self.tab.iter().flat_map(|v| v.to_ne_bytes()));
        for (o, b) in &self.uploads {
            t.extend((*o as u64).to_ne_bytes());
            t.extend((b.len() as u64).to_ne_bytes());
            t.extend(b);
            t.resize(t.len().div_ceil(8) * 8, 0);
        }
        self.plan.tables = t;
        self.plan.params = encode(&self.copies);
        self.plan
    }
}

/// The offset table and the `(output, bytes)` uploads.
type Parts<'a> = (&'a [u8], Vec<(usize, &'a [u8])>);

/// The offset table and the uploads `(output index, bytes)` of a `Builder`'s tables.
pub fn table_parts(t: &[u8]) -> Result<Parts<'_>> {
    let bad = || Error::Value("malformed copy tables".into());
    let word = |at: usize| -> Result<usize> {
        let b: [u8; 8] = t
            .get(at..at + 8)
            .ok_or_else(bad)?
            .try_into()
            .map_err(|_| bad())?;
        Ok(u64::from_ne_bytes(b) as usize)
    };
    let n = word(0)?;
    let tab = t.get(8..8 + n).ok_or_else(bad)?;
    let (mut at, mut up) = (8 + n, Vec::new());
    while at < t.len() {
        let (o, len) = (word(at)?, word(at + 8)?);
        up.push((o, t.get(at + 16..at + 16 + len).ok_or_else(bad)?));
        at = (at + 16 + len).div_ceil(8) * 8;
    }
    Ok((tab, up))
}

/// The one option set every item shares.
pub fn shared_options<'a>(call: &'a Call) -> Result<&'a Vec<(String, Meta)>> {
    let first = call
        .items
        .first()
        .ok_or_else(|| Error::Value(format!("{}: no items", call.name)))?;
    if call.items.iter().any(|o| o != first) {
        return Err(Error::Unsupported(format!(
            "{}: the items of one device call must share the stage's options",
            call.name
        )));
    }
    Ok(first)
}

/// `ConcatRole`: each group's parts (an earlier group's `into` read as its own parts) placed on
/// the channel axis of its output, widened to the widest float part as `sample::concat`.
pub fn concat_role(call: &Call) -> Result<Plan> {
    let st: ConcatRole = build(shared_options(call)?.clone())?;
    let mut b = Builder::new(call);
    let mut made: Vec<(String, Vec<String>)> = Vec::new();
    let groups = st.groups();
    for (keys, into) in &groups {
        let mut parts = Vec::new();
        for k in keys {
            match made.iter().find(|(m, _)| m == k) {
                Some((_, p)) => parts.extend(p.iter().cloned()),
                None => parts.push(k.clone()),
            }
        }
        made.retain(|(m, _)| m != into);
        made.push((into.clone(), parts));
    }
    let n = batch(call)?;
    for (into, parts) in made
        .iter()
        .filter(|(m, _)| !super::super::stage::concat_role::private(m))
    {
        let descs: Vec<&TensorDesc> = parts
            .iter()
            .map(|p| input(call, p))
            .collect::<Result<_>>()?;
        let (first, wide) = (descs[0], widest(call, &descs)?);
        let mut shape = first.shape.clone();
        if shape.len() < 2
            || descs
                .iter()
                .any(|d| d.shape.len() != shape.len() || d.shape[2..] != shape[2..])
        {
            let got: Vec<&Vec<usize>> = descs.iter().map(|d| &d.shape).collect();
            return Err(Error::Runtime(format!(
                "ConcatRole {into:?}: torch.cat needs parts that match except in dimension 0, got \
                 {got:?} (batch {n} first)"
            )));
        }
        shape[1] = descs.iter().map(|d| d.shape[1]).sum();
        let o = b.output(into, shape, wide);
        let mut at = 0;
        for (p, d) in parts.iter().zip(&descs) {
            b.place(p, o, at)?;
            at += d.shape[1];
        }
    }
    for (keys, _) in &groups {
        for k in keys
            .iter()
            .filter(|k| super::super::stage::concat_role::private(k))
        {
            b.drop_key(k);
        }
    }
    Ok(b.finish())
}

/// `torch.cat`'s float promotion of `parts` (one dtype when they all agree).
fn widest(call: &Call, parts: &[&TensorDesc]) -> Result<DType> {
    let d0 = parts[0].dtype;
    if parts.iter().all(|p| p.dtype == d0) {
        return Ok(d0);
    }
    let rank = |d: DType| {
        [DType::F16, DType::F32, DType::F64]
            .iter()
            .position(|&x| x == d)
    };
    match parts
        .iter()
        .map(|p| rank(p.dtype))
        .collect::<Option<Vec<_>>>()
    {
        Some(r) => Ok([DType::F16, DType::F32, DType::F64][*r.iter().max().unwrap_or(&0)]),
        None => Err(Error::Type(format!(
            "{}: torch.cat promotes float16/32/64 parts only, got {:?}",
            call.name,
            parts.iter().map(|p| p.dtype.name()).collect::<Vec<_>>()
        ))),
    }
}

/// `ContrastViews`: channels `a` and `b` of `key` `(B, N, H, W, 1)` as `(B, 1, H, W)` under the
/// two `into` keys, `(a, b)` each item's `pair` stamp. No stamp on any item: the batch passes.
pub fn contrast_views(call: &Call) -> Result<Plan> {
    let st: ContrastViews = build(shared_options(call)?.clone())?;
    let (key, pair, into) = st.parts();
    let mut b = Builder::new(call);
    let stamps: Vec<Option<&Meta>> = (0..batch(call)?).map(|k| meta(call, k, pair)).collect();
    if stamps.iter().all(Option::is_none) {
        return Ok(b.finish());
    }
    let (i, t) = b.read(key)?;
    let [_, n, h, w, 1] = <[usize; 5]>::try_from(t.shape.as_slice()).unwrap_or([0; 5]) else {
        return Err(Error::Value(format!(
            "ContrastViews: {key:?} is {:?}, not (N, H, W, 1)",
            t.shape.get(1..).unwrap_or_default()
        )));
    };
    let chan = |m: &Meta| match m {
        Meta::Int(c) => usize::try_from(*c).ok().filter(|c| *c < n),
        _ => None,
    };
    let mut picks = [Vec::new(), Vec::new()];
    for (k, s) in stamps.iter().enumerate() {
        let ab = match s {
            Some(Meta::List(v)) if v.len() == 2 => chan(&v[0]).zip(chan(&v[1])),
            Some(_) => None,
            None => {
                return Err(Error::Unsupported(format!(
                    "ContrastViews: item {k} has no {pair:?} stamp and others do"
                )));
            }
        };
        let Some((x, y)) = ab else {
            return Err(Error::Index(format!(
                "ContrastViews: {pair:?} is not two channels of {key:?}'s {n}"
            )));
        };
        let base = (k * n * h * w) as i64;
        picks[0].push(base + (x * h * w) as i64);
        picks[1].push(base + (y * h * w) as i64);
    }
    for (name, p) in into.iter().zip(&picks) {
        let o = b.output(name, vec![t.shape[0], 1, h, w], t.dtype);
        let s = [0, w as i64, 1];
        let d = [(h * w) as i64, w as i64, 1];
        b.copy(
            (i, t.dtype),
            (o, t.dtype),
            &[t.shape[0], h, w],
            (0, &s),
            (0, &d),
            Some(p),
        )?;
    }
    b.drop_key(pair);
    Ok(b.finish())
}
