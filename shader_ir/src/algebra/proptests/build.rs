//! Resolves a [`RegionSpec`] into a well-formed region.
//!
//! Every read stays inside the value it reads: an index that could leave its axis is
//! guarded by a select `v < extent` that [`Region::validate`] refines. A read of an
//! empty value is a literal unless an enclosing extent is zero, where nothing runs.

use super::gen::{Axis, Layout, Order, RegionSpec, Store, TermSpec, EXTENTS, LONG, LONG_EXTENTS, POOL};
use crate::algebra::*;

pub(super) struct Built {
    pub region: Region,
    pub pos: IndexParam,
    pub rows: i64,
    pub scalars: Vec<(ScalarParam, f32)>,
    /// Elements of each parcel, by `ParcelId`.
    pub parcels: Vec<usize>,
}

pub(super) fn extent(b: u8) -> u32 {
    match b.checked_sub(LONG) {
        Some(l) => LONG_EXTENTS[l as usize % LONG_EXTENTS.len()],
        None => EXTENTS[b as usize % EXTENTS.len()],
    }
}

fn shape(spec: &[u8]) -> Vec<u32> {
    spec.iter().map(|&b| extent(b)).collect()
}

struct Builder {
    r: Region,
    pool: Vec<IndexVar>,
    pos: IndexParam,
    rows: i64,
    scalars: Vec<ScalarParam>,
    values: Vec<(ValueId, Vec<u32>)>,
    scope: Vec<(IndexVar, i64)>,
    /// Enclosing extents that are zero: their bodies never run.
    dead: usize,
}

impl Builder {
    fn var(&self, v: u8) -> Option<(IndexVar, i64)> {
        (!self.scope.is_empty()).then(|| self.scope[v as usize % self.scope.len()])
    }

    fn affine(&self, spec: &super::gen::AffineSpec) -> Affine {
        let mut a = Affine::constant(i64::from(spec.constant)) + Affine::from(self.pos) * i64::from(spec.param);
        for &(v, c) in &spec.terms {
            if let Some((x, _)) = self.var(v) {
                a = a + Affine::from(x) * i64::from(c);
            }
        }
        a
    }

    /// The index of axis `axis` of extent `e`, with any guard it needs.
    fn axis(&self, axis: &Axis, e: i64, guards: &mut Vec<(Affine, i64)>) -> Affine {
        if e == 0 {
            return Affine::constant(0);
        }
        let mut guarded = |x: IndexVar, bound: i64, ok: bool| {
            if !ok {
                guards.push((Affine::from(x), bound));
            }
        };
        match *axis {
            Axis::Const(c) => Affine::constant(i64::from(c) % e),
            Axis::Param if self.rows <= e => Affine::from(self.pos),
            Axis::Param => Affine::constant(0),
            _ if self.scope.is_empty() => Affine::constant(0),
            Axis::Var(v) => {
                let (x, n) = self.var(v).expect("scope");
                guarded(x, e, n <= e);
                Affine::from(x)
            }
            Axis::Reverse(v) => {
                let (x, n) = self.var(v).expect("scope");
                guarded(x, e, n <= e);
                Affine::constant(e - 1) - Affine::from(x)
            }
            Axis::Shift(v, s) => {
                let s = i64::from(s) % e;
                let (x, n) = self.var(v).expect("scope");
                guarded(x, e - s, n + s <= e);
                Affine::from(x) + s
            }
            Axis::Double(v) => {
                let (x, n) = self.var(v).expect("scope");
                guarded(x, (e + 1) / 2, 2 * (n - 1) < e);
                Affine::from(x) * 2
            }
            Axis::Sum(v, w) => {
                let ((x, n), (y, m)) = (self.var(v).expect("scope"), self.var(w).expect("scope"));
                if x != y && n + m - 2 < e {
                    Affine::from(x) + Affine::from(y)
                } else {
                    guarded(x, e, n <= e);
                    Affine::from(x)
                }
            }
        }
    }

    fn read(&self, value: u8, axes: &[Axis]) -> Term {
        let (id, shape) = &self.values[value as usize % self.values.len()];
        if self.dead == 0 && shape.contains(&0) {
            return Term::lit(0.0);
        }
        let mut guards = Vec::new();
        let index: Vec<Affine> = shape
            .iter()
            .enumerate()
            .map(|(a, &e)| self.axis(axes.get(a).unwrap_or(&Axis::Var(a as u8)), i64::from(e), &mut guards))
            .collect();
        let mut t = Term::read(*id, index);
        for (x, bound) in guards.into_iter().rev() {
            t = Term::select(x, CmpOp::Lt, bound, t, Term::lit(-0.0));
        }
        t
    }

    fn term(&mut self, spec: &TermSpec) -> Term {
        match spec {
            TermSpec::Lit(v) => Term::lit(*v),
            TermSpec::Scalar(s) if self.scalars.is_empty() => Term::lit(f32::from(*s) / 8.0),
            TermSpec::Scalar(s) => Term::scalar(self.scalars[*s as usize % self.scalars.len()]),
            TermSpec::Index(a) => Term::index_value(self.affine(a)),
            TermSpec::Read { value, axes } => self.read(*value, axes),
            TermSpec::Unary(op, a) => Term::unary(*op, self.term(a)),
            TermSpec::Binary(op, a, b) => {
                let a = self.term(a);
                Term::binary(*op, a, self.term(b))
            }
            TermSpec::Select {
                lhs,
                cmp,
                rhs,
                then,
                otherwise,
            } => {
                let (l, r) = (self.affine(lhs), self.affine(rhs));
                let then = self.term(then);
                Term::select(l, *cmp, r, then, self.term(otherwise))
            }
            TermSpec::Reduce {
                op,
                order,
                extent: e,
                binder,
                body,
            } => {
                let free: Vec<IndexVar> = self
                    .pool
                    .iter()
                    .copied()
                    .filter(|v| self.scope.iter().all(|(x, _)| x != v))
                    .collect();
                if free.is_empty() {
                    return self.term(body);
                }
                let (x, e) = (free[*binder as usize % free.len()], extent(*e));
                let order = match *order {
                    Order::Sequential => ReduceOrder::Sequential,
                    Order::Lanes { lanes, accumulators } => ReduceOrder::Lanes {
                        lanes: u32::from(lanes),
                        accumulators: u32::from(accumulators),
                    },
                };
                self.scope.push((x, i64::from(e)));
                self.dead += usize::from(e == 0);
                let body = self.term(body);
                self.dead -= usize::from(e == 0);
                self.scope.pop();
                Term::reduce_in(*op, order, x, e, body)
            }
        }
    }
}

fn packed_strides(shape: &[u32]) -> Vec<i64> {
    let mut strides = vec![0i64; shape.len()];
    let mut acc = 1i64;
    for (s, &e) in strides.iter_mut().zip(shape).rev() {
        *s = acc;
        acc *= i64::from(e).max(1);
    }
    strides
}

fn layout(parcel: ParcelId, shape: &[u32], layout: &Layout) -> Storage {
    let mut strides = packed_strides(shape);
    let mut offset = 0i64;
    match layout {
        Layout::Packed => {}
        Layout::Transposed if shape.len() == 2 => strides = vec![1, i64::from(shape[0]).max(1)],
        Layout::Reversed if !shape.is_empty() => {
            let last = shape.len() - 1;
            strides[last] = -1;
            offset = i64::from(shape[last]).max(1) - 1;
        }
        Layout::Padded => {
            strides.iter_mut().for_each(|s| *s *= 2);
            offset = 3;
        }
        Layout::Broadcast if !shape.is_empty() => strides[0] = 0,
        _ => {}
    }
    Storage::strided(parcel, offset, &strides)
}

/// The region `spec` describes.
pub(super) fn build(spec: &RegionSpec) -> Built {
    let mut r = Region::new();
    let pool: Vec<IndexVar> = ["i", "j", "k", "l"][..POOL].iter().map(|n| r.index(n)).collect();
    let rows = i64::from(spec.rows);
    let pos = r.index_param("pos", 0..rows);
    let scalars: Vec<(ScalarParam, f32)> = spec
        .scalars
        .iter()
        .enumerate()
        .map(|(n, &v)| (r.scalar(&format!("s{n}")), v))
        .collect();
    let mut parcels: Vec<usize> = Vec::new();
    let mut storages: Vec<(Storage, Vec<u32>)> = Vec::new();
    let mut input_parcels: Vec<(ParcelId, Vec<u32>)> = Vec::new();
    let mut values = Vec::new();
    for (n, input) in spec.inputs.iter().enumerate() {
        let shape = shape(&input.shape);
        let parcel = match input.shares {
            Some(k) if !input_parcels.is_empty() => input_parcels[k as usize % input_parcels.len()].0,
            _ => {
                parcels.push(0);
                ParcelId(parcels.len() as u32 - 1)
            }
        };
        let storage = layout(parcel, &shape, &input.layout).encoded(input.encoding);
        let id = r.input(&format!("x{n}"), &shape, storage.clone());
        storages.push((storage, shape.clone()));
        input_parcels.push((parcel, shape.clone()));
        values.push((id, shape));
    }
    let mut b = Builder {
        r,
        pool,
        pos,
        rows,
        scalars: scalars.iter().map(|&(s, _)| s).collect(),
        values,
        scope: Vec::new(),
        dead: 0,
    };
    let last = spec.values.len() - 1;
    let mut outputs = 0;
    for (n, value) in spec.values.iter().enumerate() {
        let shape = shape(&value.shape);
        let mut free = b.pool.clone();
        let domain: Vec<IndexVar> = (0..shape.len())
            .map(|a| free.remove(*value.domain.get(a).unwrap_or(&0) as usize % free.len()))
            .collect();
        b.scope = domain
            .iter()
            .copied()
            .zip(shape.iter().map(|&e| i64::from(e)))
            .collect();
        b.dead = usize::from(shape.contains(&0));
        let body = b.term(&value.body);
        let mut store = value.store.clone();
        if n == last && outputs == 0 {
            store = Store::Fresh;
        }
        let fresh = |parcels: &mut Vec<usize>| {
            parcels.push(0);
            ParcelId(parcels.len() as u32 - 1)
        };
        let storage = match store {
            Store::Temporary => None,
            Store::Fresh => Some(Storage::packed(fresh(&mut parcels), &shape)),
            Store::OverInput(k) => {
                let parcel = input_parcels[k as usize % input_parcels.len()].0;
                Some(Storage::packed(parcel, &shape))
            }
            Store::AtParam => {
                let numel: i64 = shape.iter().map(|&e| i64::from(e)).product();
                Some(Storage::strided(
                    fresh(&mut parcels),
                    Affine::from(pos) * numel,
                    &packed_strides(&shape),
                ))
            }
        };
        let name = format!("v{n}");
        let id = match storage {
            None => b.r.temporary(&name, &shape, &domain, body),
            Some(storage) => {
                outputs += 1;
                storages.push((storage.clone(), shape.clone()));
                b.r.output(&name, &shape, &domain, body, storage)
            }
        };
        b.values.push((id, shape));
    }
    for (storage, shape) in &storages {
        if let Some((_, hi)) = storage.words(shape, &|_| (0, rows - 1)) {
            let len = &mut parcels[storage.parcel.0 as usize];
            *len = (*len).max(hi as usize + 1);
        }
    }
    // Elements no access touches must come through unchanged.
    parcels.iter_mut().for_each(|len| *len += 2);
    Built {
        region: b.r,
        pos,
        rows,
        scalars,
        parcels,
    }
}
