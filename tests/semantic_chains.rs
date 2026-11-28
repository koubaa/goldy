//! Random chains of tensor operations, which fuse through the semantic tier. Each case
//! records a random chain into a fusing scheme and an unfused one over identical
//! tensors and compares every tensor after every frame: byte for byte as recorded, and
//! within the rounding bound of a host model under relaxed arithmetic.
//!
//! `GOLDY_FUSION_PROPTEST_CASES` sets the cases per trial and
//! `GOLDY_FUSION_PROPTEST_SEED` the seed (`random` for a fresh one); a failure prints
//! both, with the shrunk chain.

#![cfg(all(feature = "gpu", feature = "tensor"))]

#[path = "common/fusion_proptest.rs"]
mod fusion_proptest;
#[path = "common/submission.rs"]
mod submission;

use fusion_proptest::{cases, check, fail};
use goldy::{
    ArithmeticPolicy, FusionRegionStatus, FusionTier, Instance, RequestAdapterOptions, Runtime, RuntimeDescriptor,
    Scheme, Tensor, TensorKernels, TensorRecorder, TensorShape,
};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::cell::Cell;
use std::sync::Arc;

const ROWS: [u32; 4] = [1, 3, 7, 16];
/// Columns, none a multiple of a workgroup but 64.
const COLS: [u32; 5] = [1, 5, 64, 100, 257];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Unary {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Reciprocal,
    Tanh,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Reduce {
    Sum,
    Max,
    Min,
    Mean,
}

/// One operation over earlier values, by index modulo how many there are.
#[derive(Debug, Clone)]
enum Op {
    Unary(Unary, u8),
    Binary(Binary, u8, u8),
    Scalar(Binary, u8, f32),
    /// Over the columns, into a column.
    Reduce(Reduce, u8),
    /// By the square weight.
    Product(u8),
    Copy(u8),
}

#[derive(Debug, Clone)]
struct Step {
    op: Op,
    /// An earlier value of the same shape to overwrite, rather than a fresh tensor.
    into: Option<u8>,
}

#[derive(Debug, Clone)]
struct ChainSpec {
    rows: u8,
    cols: u8,
    steps: Vec<Step>,
    seed: u64,
}

impl ChainSpec {
    fn shape(&self) -> (u32, u32) {
        (
            ROWS[self.rows as usize % ROWS.len()],
            COLS[self.cols as usize % COLS.len()],
        )
    }
}

fn scalar() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(0.5f32),
        Just(-1.0),
        Just(3.0),
        Just(-0.0),
        Just(1.0e-3),
        -4.0f32..4.0
    ]
}

/// Operations whose rounding the host model bounds: no division, no transcendentals.
fn arithmetic() -> BoxedStrategy<Op> {
    let binary = prop_oneof![
        Just(Binary::Add),
        Just(Binary::Sub),
        Just(Binary::Mul),
        Just(Binary::Min),
        Just(Binary::Max)
    ];
    let reduce = prop_oneof![
        Just(Reduce::Sum),
        Just(Reduce::Max),
        Just(Reduce::Min),
        Just(Reduce::Mean)
    ];
    prop_oneof![
        1 => (prop_oneof![Just(Unary::Neg), Just(Unary::Abs)], any::<u8>()).prop_map(|(u, a)| Op::Unary(u, a)),
        3 => (binary.clone(), any::<u8>(), any::<u8>()).prop_map(|(b, x, y)| Op::Binary(b, x, y)),
        2 => (binary, any::<u8>(), scalar()).prop_map(|(b, x, s)| Op::Scalar(b, x, s)),
        2 => (reduce, any::<u8>()).prop_map(|(r, x)| Op::Reduce(r, x)),
        1 => any::<u8>().prop_map(Op::Product),
        1 => any::<u8>().prop_map(Op::Copy),
    ]
    .boxed()
}

fn any_op() -> BoxedStrategy<Op> {
    let unary = prop_oneof![
        Just(Unary::Exp),
        Just(Unary::Log),
        Just(Unary::Sqrt),
        Just(Unary::Reciprocal),
        Just(Unary::Tanh),
        Just(Unary::Sigmoid)
    ];
    prop_oneof![
        4 => arithmetic(),
        1 => (unary, any::<u8>()).prop_map(|(u, a)| Op::Unary(u, a)),
        1 => (any::<u8>(), any::<u8>()).prop_map(|(x, y)| Op::Binary(Binary::Div, x, y)),
        1 => (any::<u8>(), scalar()).prop_map(|(x, s)| Op::Scalar(Binary::Div, x, s)),
    ]
    .boxed()
}

fn chain(op: BoxedStrategy<Op>) -> impl Strategy<Value = ChainSpec> {
    let step = (op, prop::option::weighted(0.3, any::<u8>())).prop_map(|(op, into)| Step { op, into });
    (
        any::<u8>(),
        any::<u8>(),
        prop::collection::vec(step, 1..8),
        any::<u64>(),
    )
        .prop_map(|(rows, cols, steps, seed)| ChainSpec {
            rows,
            cols,
            steps,
            seed,
        })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Full,
    Column,
}

/// A step with its operands and destination resolved to values.
#[derive(Debug, Clone)]
struct Resolved {
    op: Op,
    operands: Vec<usize>,
    dst: usize,
}

/// The values a chain defines, from `x`, `y` (full) and `c` (a column), and its steps.
/// The square weight is not a value.
fn resolve(spec: &ChainSpec) -> (Vec<Shape>, Vec<Resolved>) {
    let mut shapes = vec![Shape::Full, Shape::Full, Shape::Column];
    let mut steps = Vec::new();
    for step in &spec.steps {
        let pick = |v: u8| v as usize % shapes.len();
        let (operands, shape) = match step.op {
            Op::Unary(_, a) | Op::Scalar(_, a, _) | Op::Copy(a) => (vec![pick(a)], shapes[pick(a)]),
            Op::Binary(_, a, b) => {
                let (a, b) = (pick(a), pick(b));
                let shape = if shapes[a] == Shape::Column && shapes[b] == Shape::Column {
                    Shape::Column
                } else {
                    Shape::Full
                };
                (vec![a, b], shape)
            }
            Op::Reduce(_, a) => (vec![pick(a)], Shape::Column),
            Op::Product(a) => {
                let a = if shapes[pick(a)] == Shape::Full { pick(a) } else { 0 };
                (vec![a], Shape::Full)
            }
        };
        // Elementwise steps may overwrite an operand; a product, a reduction or a copy
        // reads other elements than it writes, or would copy onto itself.
        let elementwise = matches!(step.op, Op::Unary(..) | Op::Binary(..) | Op::Scalar(..));
        let into = step
            .into
            .map(pick)
            .filter(|&v| shapes[v] == shape && (elementwise || !operands.contains(&v)));
        let dst = into.unwrap_or_else(|| {
            shapes.push(shape);
            shapes.len() - 1
        });
        steps.push(Resolved {
            op: step.op.clone(),
            operands,
            dst,
        });
    }
    (shapes, steps)
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Every value's shape and initial contents, then the weight's.
fn init(spec: &ChainSpec, shapes: &[Shape]) -> Vec<(TensorShape, Vec<f32>)> {
    let (rows, cols) = spec.shape();
    let mut state = spec.seed;
    let mut element = || {
        let r = splitmix(&mut state);
        match r % 64 {
            0 => -0.0,
            1 => 0.0,
            2 => f32::from_bits(1 + (r >> 40) as u32 % 1000),
            3 => 30.0,
            _ => (r >> 40) as f32 / (1u64 << 22) as f32 - 2.0,
        }
    };
    let mut out: Vec<(TensorShape, Vec<f32>)> = shapes
        .iter()
        .enumerate()
        .map(|(v, &shape)| {
            let width = if shape == Shape::Full { cols } else { 1 };
            let n = (rows * width) as usize;
            let data = if v < 3 {
                (0..n).map(|_| element()).collect()
            } else {
                vec![0.0; n]
            };
            (TensorShape::matrix(rows, width), data)
        })
        .collect();
    let weight = (0..cols * cols).map(|_| element() / cols as f32).collect();
    out.push((TensorShape::matrix(cols, cols), weight));
    out
}

fn record(rec: &mut TensorRecorder<'_>, steps: &[Resolved], t: &[Tensor]) -> Result<(), goldy::GoldyError> {
    let weight = t.last().expect("the weight").view();
    for (n, step) in steps.iter().enumerate() {
        let label = format!("step{n}");
        let (a, dst) = (t[step.operands[0]].view(), t[step.dst].view());
        let b = || t[step.operands[1]].view();
        match step.op {
            Op::Unary(u, _) => match u {
                Unary::Neg => rec.neg_into(&label, a, dst),
                Unary::Abs => rec.abs_into(&label, a, dst),
                Unary::Exp => rec.exp_into(&label, a, dst),
                Unary::Log => rec.log_into(&label, a, dst),
                Unary::Sqrt => rec.sqrt_into(&label, a, dst),
                Unary::Reciprocal => rec.reciprocal_into(&label, a, dst),
                Unary::Tanh => rec.tanh_into(&label, a, dst),
                Unary::Sigmoid => rec.sigmoid_into(&label, a, dst),
            },
            Op::Binary(op, ..) => match op {
                Binary::Add => rec.add_into(&label, a, b(), dst),
                Binary::Sub => rec.sub_into(&label, a, b(), dst),
                Binary::Mul => rec.mul_into(&label, a, b(), dst),
                Binary::Div => rec.div_into(&label, a, b(), dst),
                Binary::Min => rec.min_into(&label, a, b(), dst),
                Binary::Max => rec.max_into(&label, a, b(), dst),
            },
            Op::Scalar(op, _, s) => match op {
                Binary::Add => rec.add_scalar_into(&label, a, s, dst),
                Binary::Sub => rec.sub_scalar_into(&label, a, s, dst),
                Binary::Mul => rec.mul_scalar_into(&label, a, s, dst),
                Binary::Div => rec.div_scalar_into(&label, a, s, dst),
                Binary::Min => rec.min_scalar_into(&label, a, s, dst),
                Binary::Max => rec.max_scalar_into(&label, a, s, dst),
            },
            Op::Reduce(r, _) => match r {
                Reduce::Sum => rec.sum_into(&label, a, 1, dst),
                Reduce::Max => rec.max_reduce_into(&label, a, 1, dst),
                Reduce::Min => rec.min_reduce_into(&label, a, 1, dst),
                Reduce::Mean => rec.mean_into(&label, a, 1, dst),
            },
            Op::Product(_) => rec.matmul_into(&label, a, weight, dst),
            Op::Copy(_) => rec.copy(&label, a, dst),
        }?;
    }
    Ok(())
}

/// An element as exact arithmetic gives it, and a bound on how far any rounding of the
/// chain's operations, in any order and with or without contraction, can move it.
#[derive(Clone, Copy, Default, Debug)]
struct Bounded {
    v: f64,
    e: f64,
}

/// Unit roundoff, and a margin per operation for a device that flushes subnormals.
const U: f64 = f32::EPSILON as f64 / 2.0;
const TINY: f64 = 4.0 * f32::MIN_POSITIVE as f64;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu) * (1.0 + 1.0e-9)
}

impl Bounded {
    fn exact(v: f32) -> Self {
        Self {
            v: f64::from(v),
            e: if v.is_subnormal() { f64::from(v.abs()) } else { 0.0 },
        }
    }

    fn rounded(v: f64, e: f64) -> Self {
        Self {
            v,
            e: e + gamma(1) * v.abs() + TINY,
        }
    }

    fn in_range(self) -> bool {
        self.v.abs() + self.e < f64::from(f32::MAX) / 4.0
    }
}

fn binary(op: Binary, a: Bounded, b: Bounded) -> Bounded {
    match op {
        Binary::Add => Bounded::rounded(a.v + b.v, a.e + b.e),
        Binary::Sub => Bounded::rounded(a.v - b.v, a.e + b.e),
        Binary::Mul => Bounded::rounded(a.v * b.v, a.v.abs() * b.e + b.v.abs() * a.e + a.e * b.e),
        Binary::Min => Bounded {
            v: a.v.min(b.v),
            e: a.e.max(b.e),
        },
        Binary::Max => Bounded {
            v: a.v.max(b.v),
            e: a.e.max(b.e),
        },
        Binary::Div => unreachable!("the model has no division"),
    }
}

/// A sum of `terms`, each `(value, error)`, in any order.
fn sum(terms: impl Iterator<Item = Bounded>) -> Bounded {
    let (mut v, mut e, mut magnitude, mut n) = (0.0, 0.0, 0.0, 0);
    for t in terms {
        v += t.v;
        e += t.e;
        magnitude += t.v.abs() + t.e;
        n += 1;
    }
    Bounded {
        v,
        e: e + gamma(n.max(1) - 1) * magnitude + TINY * n as f64,
    }
}

/// One frame of the chain on the host; values are row-major, columns one wide.
fn model(steps: &[Resolved], weight: &[f32], cols: usize, values: &mut [Vec<Bounded>]) {
    for step in steps {
        let a = &values[step.operands[0]];
        let rows = values[0].len() / cols;
        let width = values[step.dst].len() / rows;
        let at = |v: &[Bounded], r: usize, c: usize| if v.len() == rows { v[r] } else { v[r * cols + c] };
        let out: Vec<Bounded> = (0..rows * width)
            .map(|i| {
                let (r, c) = (i / width, i % width);
                match step.op {
                    Op::Unary(Unary::Neg, _) => Bounded {
                        v: -at(a, r, c).v,
                        ..at(a, r, c)
                    },
                    Op::Unary(Unary::Abs, _) => Bounded {
                        v: at(a, r, c).v.abs(),
                        ..at(a, r, c)
                    },
                    Op::Unary(..) => unreachable!("the model has no transcendentals"),
                    Op::Binary(op, ..) => binary(op, at(a, r, c), at(&values[step.operands[1]], r, c)),
                    Op::Scalar(op, _, s) => binary(op, at(a, r, c), Bounded::exact(s)),
                    Op::Copy(_) => at(a, r, c),
                    Op::Reduce(op, _) => {
                        let n = a.len() / rows;
                        let row = (0..n).map(|k| at(a, r, k));
                        match op {
                            Reduce::Sum => sum(row),
                            Reduce::Mean => {
                                let s = sum(row);
                                Bounded::rounded(
                                    s.v / n as f64,
                                    s.e / n as f64 + 2.0 * gamma(1) * (s.v / n as f64).abs(),
                                )
                            }
                            Reduce::Max => row.fold(
                                Bounded {
                                    v: f64::NEG_INFINITY,
                                    e: 0.0,
                                },
                                |m, t| Bounded {
                                    v: m.v.max(t.v),
                                    e: m.e.max(t.e),
                                },
                            ),
                            Reduce::Min => row.fold(
                                Bounded {
                                    v: f64::INFINITY,
                                    e: 0.0,
                                },
                                |m, t| Bounded {
                                    v: m.v.min(t.v),
                                    e: m.e.max(t.e),
                                },
                            ),
                        }
                    }
                    Op::Product(_) => sum((0..cols).map(|k| {
                        let (x, w) = (at(a, r, k), f64::from(weight[k * cols + c]));
                        Bounded::rounded(x.v * w, x.e * w.abs())
                    })),
                }
            })
            .collect();
        values[step.dst] = out;
    }
}

/// Frames each chain runs: settle, plan and compile, promote, then the fused plan.
const FRAMES: usize = 5;

/// A fusing scheme against an unfused twin over identical tensors, frame by frame:
/// byte for byte as recorded, within the host model's bound when relaxed. Returns
/// whether the planner promoted a semantic region.
fn twin_case(
    device: &Runtime,
    kernels: &TensorKernels,
    spec: &ChainSpec,
    policy: ArithmeticPolicy,
) -> Result<bool, TestCaseError> {
    let _pins = (
        goldy::test_support::SpecializationOverride::force_disabled(),
        goldy::test_support::CbReuseOverride::force_enabled(),
    );
    let (shapes, steps) = resolve(spec);
    let init = init(spec, &shapes);
    let ctx = submission::submission_context(device);
    let mut runs = Vec::new();
    for fusing in [true, false] {
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(fusing);
        scheme.set_arithmetic_policy(if fusing {
            policy
        } else {
            ArithmeticPolicy::MatchRecorded
        });
        let t: Vec<Tensor> = init
            .iter()
            .map(|(shape, data)| Tensor::from_f32(device, *shape, data).map_err(fail))
            .collect::<Result<_, _>>()?;
        record(&mut kernels.recorder(&mut scheme), &steps, &t).map_err(fail)?;
        runs.push((scheme, t));
    }
    let exact = policy == ArithmeticPolicy::MatchRecorded;
    let cols = spec.shape().1 as usize;
    let weight = &init.last().unwrap().1;
    let mut bound: Vec<Vec<Bounded>> = init[..shapes.len()]
        .iter()
        .map(|(_, d)| d.iter().copied().map(Bounded::exact).collect())
        .collect();
    for frame in 1..=FRAMES {
        let mut read = Vec::new();
        for (scheme, t) in &mut runs {
            let mut sub = scheme.submit().map_err(fail)?;
            let got: Vec<Vec<f32>> = t[..shapes.len()]
                .iter()
                .map(|t| Ok((&mut sub >> t.buffer()).take::<f32>().map_err(fail)?.to_vec()))
                .collect::<Result<_, TestCaseError>>()?;
            drop(sub);
            goldy::test_support::wait_for_fusion_compiles(scheme);
            read.push(got);
        }
        if !exact {
            model(&steps, weight, cols, &mut bound);
        }
        let (fused, unfused) = (&read[0], &read[1]);
        for (v, (f, u)) in fused.iter().zip(unfused).enumerate() {
            for (i, (&f, &u)) in f.iter().zip(u).enumerate() {
                let what = || {
                    format!(
                        "frame {frame}: value {v} element {i}: unfused {u:?} ({:#010x}), fused {f:?} ({:#010x})",
                        u.to_bits(),
                        f.to_bits()
                    )
                };
                if exact {
                    // Vulkan leaves the sign of a zero and the bits of a NaN open without
                    // `SignedZeroInfNanPreserve`.
                    let same = f.to_bits() == u.to_bits() || f == u || (f.is_nan() && u.is_nan());
                    prop_assert!(same, "{}", what());
                    continue;
                }
                let m = bound[v][i];
                if !m.in_range() {
                    continue;
                }
                prop_assert!(
                    (f64::from(u) - m.v).abs() <= m.e,
                    "{} outside the model {:?}",
                    what(),
                    m
                );
                prop_assert!(
                    (f64::from(f) - f64::from(u)).abs() <= 2.0 * m.e,
                    "{} beyond {:?}",
                    what(),
                    m
                );
            }
        }
    }
    let report = runs[0].0.fusion_report();
    for region in &report.regions {
        prop_assert!(
            region.status == FusionRegionStatus::Promoted,
            "{:?}: {:?}",
            region.labels,
            region.status
        );
    }
    Ok(report.regions.iter().any(|r| r.tier == FusionTier::Semantic))
}

/// One trial: `cases` random chains of `ops` under `policy`, a quarter of which must
/// promote a semantic region.
fn run(
    device: &Runtime,
    name: &str,
    ops: fn() -> BoxedStrategy<Op>,
    policy: ArithmeticPolicy,
    default: u32,
) -> anyhow::Result<()> {
    let kernels = TensorKernels::new(device)?;
    let semantic = Cell::new(0u32);
    check(name, default, chain(ops()), |spec| {
        semantic.set(semantic.get() + u32::from(twin_case(device, &kernels, &spec, policy)?));
        Ok(())
    })?;
    anyhow::ensure!(
        semantic.get() * 4 >= cases(default),
        "only {} chains promoted a semantic region",
        semantic.get()
    );
    Ok(())
}

fn main() {
    let mut args = libtest_mimic::Arguments::from_args();
    let instance = Instance::new().expect("instance");
    let device = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("adapter")
        .request_runtime(&RuntimeDescriptor::default())
        .expect("runtime");
    submission::clamp_test_threads(&mut args, &device);
    let device = Arc::new(device);
    let trial = |name: &'static str, ops: fn() -> BoxedStrategy<Op>, policy: ArithmeticPolicy, default: u32| {
        let device = Arc::clone(&device);
        libtest_mimic::Trial::test(name, move || Ok(run(&device, name, ops, policy, default)?))
    };
    let tests = vec![
        trial(
            "semantic_random_chains_match_unfused",
            any_op,
            ArithmeticPolicy::MatchRecorded,
            24,
        ),
        trial(
            "relaxed_semantic_chains_stay_within_rounding_bound",
            arithmetic,
            ArithmeticPolicy::Relaxed,
            16,
        ),
    ];
    libtest_mimic::run(&args, tests).exit();
}
