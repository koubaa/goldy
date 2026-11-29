//! Shrinkable descriptions of random regions and their strategies.
//!
//! A spec names values, index variables and extents by small integers that the
//! builder (`build.rs`) resolves modulo what is in scope, so every shrink of a spec
//! still builds a well-formed region.

use crate::algebra::{BinaryOp, CmpOp, Encoding, ReduceOp, UnaryOp};
use proptest::prelude::*;

/// Extents values and reductions draw from: empty, unit, primes, a power of two and
/// its neighbours.
pub(super) const EXTENTS: [u32; 10] = [1, 2, 3, 5, 7, 4, 8, 13, 0, 16];

/// Index variables every definition and reduction shares, so substitution meets
/// binders that collide with its reader's indices.
pub(super) const POOL: usize = 4;

/// Extent bytes from here on select [`LONG_EXTENTS`], which only reductions under a
/// tolerance use.
pub(super) const LONG: u8 = 250;
pub(super) const LONG_EXTENTS: [u32; 6] = [31, 64, 97, 128, 200, 256];

#[derive(Debug, Clone)]
pub(super) enum Axis {
    Var(u8),
    Const(u8),
    /// `extent - 1 - v`.
    Reverse(u8),
    Shift(u8, u8),
    /// `2·v`.
    Double(u8),
    Sum(u8, u8),
    Param,
}

#[derive(Debug, Clone)]
pub(super) struct AffineSpec {
    pub terms: Vec<(u8, i8)>,
    pub constant: i8,
    pub param: i8,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Order {
    Sequential,
    Lanes { lanes: u8, accumulators: u8 },
}

#[derive(Debug, Clone)]
pub(super) enum TermSpec {
    Lit(f32),
    Scalar(u8),
    Index(AffineSpec),
    Read {
        value: u8,
        axes: Vec<Axis>,
    },
    Unary(UnaryOp, Box<TermSpec>),
    Binary(BinaryOp, Box<TermSpec>, Box<TermSpec>),
    Select {
        lhs: AffineSpec,
        cmp: CmpOp,
        rhs: AffineSpec,
        then: Box<TermSpec>,
        otherwise: Box<TermSpec>,
    },
    Reduce {
        op: ReduceOp,
        order: Order,
        extent: u8,
        binder: u8,
        body: Box<TermSpec>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum Layout {
    Packed,
    /// Rank-2 inputs read column-major.
    Transposed,
    /// The last axis read back to front.
    Reversed,
    /// Every stride doubled, from element 3.
    Padded,
    /// The first axis repeats one row.
    Broadcast,
}

#[derive(Debug, Clone)]
pub(super) struct InputSpec {
    pub shape: Vec<u8>,
    pub layout: Layout,
    pub encoding: Encoding,
    /// Some: the parcel of an earlier input, so two inputs alias.
    pub shares: Option<u8>,
}

#[derive(Debug, Clone)]
pub(super) enum Store {
    Temporary,
    Fresh,
    /// Over the parcel of an input, which reads it as of entry.
    OverInput(u8),
    /// Row `pos` of a parcel of `rows` rows.
    AtParam,
}

#[derive(Debug, Clone)]
pub(super) struct ValueSpec {
    pub shape: Vec<u8>,
    pub domain: Vec<u8>,
    pub store: Store,
    pub body: TermSpec,
}

#[derive(Debug, Clone)]
pub(super) struct RegionSpec {
    pub inputs: Vec<InputSpec>,
    pub values: Vec<ValueSpec>,
    pub scalars: Vec<f32>,
    /// Range of the index parameter `pos`.
    pub rows: u8,
}

/// Finite values in `[-2, 2]`, integers, and every special class: signed zeros,
/// infinities, NaN, subnormals and the extremes of the range.
pub(super) fn float() -> impl Strategy<Value = f32> {
    prop_oneof![
        6 => -2.0f32..2.0,
        2 => (-4i8..=4).prop_map(f32::from),
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NEG_INFINITY),
        1 => Just(f32::NAN),
        1 => Just(f32::from_bits(1)),
        1 => Just(-f32::MIN_POSITIVE / 2.0),
        1 => Just(f32::MAX),
        1 => Just(1.0e-30f32),
    ]
}

fn axis() -> impl Strategy<Value = Axis> {
    prop_oneof![
        6 => any::<u8>().prop_map(Axis::Var),
        1 => any::<u8>().prop_map(Axis::Const),
        2 => any::<u8>().prop_map(Axis::Reverse),
        2 => (any::<u8>(), 1u8..4).prop_map(|(v, s)| Axis::Shift(v, s)),
        1 => any::<u8>().prop_map(Axis::Double),
        1 => (any::<u8>(), any::<u8>()).prop_map(|(v, w)| Axis::Sum(v, w)),
        1 => Just(Axis::Param),
    ]
}

fn affine() -> impl Strategy<Value = AffineSpec> {
    (prop::collection::vec((any::<u8>(), -2i8..=2), 0..3), -6i8..=6, -1i8..=1)
        .prop_map(|(terms, constant, param)| AffineSpec { terms, constant, param })
}

pub(super) fn order() -> impl Strategy<Value = Order> {
    prop_oneof![
        2 => Just(Order::Sequential),
        1 => (0u8..4, 1u8..4).prop_map(|(l, a)| Order::Lanes { lanes: 1 << l, accumulators: a }),
    ]
}

fn unary() -> impl Strategy<Value = UnaryOp> {
    use UnaryOp::*;
    prop::sample::select(vec![Neg, Abs, Exp, Log, Sqrt, Recip, Sin, Cos, Tanh, Sigmoid, Round])
}

fn binary() -> impl Strategy<Value = BinaryOp> {
    use BinaryOp::*;
    prop::sample::select(vec![Add, Sub, Mul, Div, Min, Max])
}

pub(super) fn reduce_op() -> impl Strategy<Value = ReduceOp> {
    prop_oneof![3 => Just(ReduceOp::Sum), 1 => Just(ReduceOp::Max), 1 => Just(ReduceOp::Min)]
}

fn cmp() -> impl Strategy<Value = CmpOp> {
    prop::sample::select(vec![CmpOp::Lt, CmpOp::Le, CmpOp::Eq, CmpOp::Ne])
}

pub(super) fn read() -> impl Strategy<Value = TermSpec> {
    (any::<u8>(), prop::collection::vec(axis(), 0..3)).prop_map(|(value, axes)| TermSpec::Read { value, axes })
}

pub(super) fn term() -> impl Strategy<Value = TermSpec> {
    let leaf = prop_oneof![
        5 => read(),
        2 => float().prop_map(TermSpec::Lit),
        1 => any::<u8>().prop_map(TermSpec::Scalar),
        1 => affine().prop_map(TermSpec::Index),
    ];
    leaf.prop_recursive(4, 24, 2, |inner| {
        let boxed = || inner.clone().prop_map(Box::new);
        prop_oneof![
            2 => (unary(), boxed()).prop_map(|(op, a)| TermSpec::Unary(op, a)),
            4 => (binary(), boxed(), boxed()).prop_map(|(op, a, b)| TermSpec::Binary(op, a, b)),
            2 => (affine(), cmp(), affine(), boxed(), boxed()).prop_map(|(lhs, cmp, rhs, then, otherwise)| {
                TermSpec::Select { lhs, cmp, rhs, then, otherwise }
            }),
            2 => (reduce_op(), order(), short(), any::<u8>(), boxed()).prop_map(
                |(op, order, extent, binder, body)| TermSpec::Reduce { op, order, extent, binder, body }
            ),
            // A contraction: the product of two reads under one sum.
            2 => (order(), short(), any::<u8>(), read(), read()).prop_map(|(order, extent, binder, a, b)| {
                TermSpec::Reduce {
                    op: ReduceOp::Sum,
                    order,
                    extent,
                    binder,
                    body: Box::new(TermSpec::Binary(BinaryOp::Mul, Box::new(a), Box::new(b))),
                }
            }),
        ]
    })
}

/// An extent byte below [`LONG`].
fn short() -> impl Strategy<Value = u8> {
    0..LONG
}

pub(super) fn shape() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(short(), 0..3)
}

pub(super) fn input() -> impl Strategy<Value = InputSpec> {
    let layout = prop_oneof![
        3 => Just(Layout::Packed),
        1 => Just(Layout::Transposed),
        1 => Just(Layout::Reversed),
        1 => Just(Layout::Padded),
        1 => Just(Layout::Broadcast),
    ];
    let encoding = prop_oneof![3 => Just(Encoding::F32), 1 => Just(Encoding::Bf16)];
    (shape(), layout, encoding, prop::option::weighted(0.25, any::<u8>())).prop_map(
        |(shape, layout, encoding, shares)| InputSpec {
            shape,
            layout,
            encoding,
            shares,
        },
    )
}

fn value() -> impl Strategy<Value = ValueSpec> {
    let store = prop_oneof![
        3 => Just(Store::Temporary),
        2 => Just(Store::Fresh),
        1 => any::<u8>().prop_map(Store::OverInput),
        1 => Just(Store::AtParam),
    ];
    (shape(), prop::collection::vec(any::<u8>(), 2), store, term()).prop_map(|(shape, domain, store, body)| ValueSpec {
        shape,
        domain,
        store,
        body,
    })
}

pub(super) fn region() -> impl Strategy<Value = RegionSpec> {
    (
        prop::collection::vec(input(), 1..4),
        prop::collection::vec(value(), 1..5),
        prop::collection::vec(float(), 0..3),
        1u8..4,
    )
        .prop_map(|(inputs, values, scalars, rows)| RegionSpec {
            inputs,
            values,
            scalars,
            rows,
        })
}
