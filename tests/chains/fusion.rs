//! Random fused-versus-unfused chains. Each case records a random chain of pointwise
//! kernels or tensor operations, runs it unfused and fused, and compares every parcel:
//! byte for byte where the device keeps statements apart, within the rounding bound of
//! a host model elsewhere and under relaxed arithmetic. Chains with a hazard (a
//! neighbour read, a partial alias, a mismatched grid or workgroup) must be rejected
//! for the reason the composed tier states.
//!
//! `GOLDY_FUSION_PROPTEST_CASES` sets the cases per trial and
//! `GOLDY_FUSION_PROPTEST_SEED` the seed (`random` for a fresh one); a failure prints
//! both, with the shrunk chain.

#![allow(clippy::too_many_arguments)]

#[path = "../common/fusion_proptest.rs"]
mod fusion_proptest;
#[path = "../common/settle.rs"]
mod settle;
#[path = "../common/submission.rs"]
mod submission;

use fusion_proptest::{cases, check, fail};
use goldy::{
    compute, ArithmeticPolicy, FpContraction, FusedKernel, FusionError, FusionRegionStatus, FusionRejection, Instance,
    Invocation, RequestAdapterOptions, Runtime, RuntimeDescriptor, Scheme, Tensor, TensorShape,
};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::cell::Cell;
use std::sync::Arc;

/// Threads per stage; not a multiple of the workgroup.
const N: u32 = 1000;
/// Parcel length; elements past each stage's count keep what they held.
const LEN: usize = 1024;
/// Buffers a chain draws its arguments from.
const POOL: usize = 5;
/// Each stage's `count`, by index.
const COUNTS: [u32; 6] = [N, N / 2, N - 1, 1, 0, 63];

#[compute(workgroup_size = [64, 1, 1])]
fn scale(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, factor: f32) {
    let i = goldy::gpu::global_id().x;
    if i >= count {
        return;
    }
    output[i] = input[i] * factor;
}

#[compute(workgroup_size = [64, 1, 1])]
fn bias(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, bias: f32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        output[i] = input[i] + bias;
    }
}

#[compute(workgroup_size = [64, 1, 1])]
fn square(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        let v = input[i];
        output[i] = v * v;
    }
}

#[compute(workgroup_size = [64, 1, 1])]
fn add(a: &[f32], b: &[f32], output: goldy::gpu::Scattered<f32>, count: u32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        output[i] = a[i] + b[i];
    }
}

#[compute(workgroup_size = [64, 1, 1])]
fn multiply_add(a: &[f32], b: &[f32], c: &[f32], output: goldy::gpu::Scattered<f32>, count: u32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        output[i] = a[i] * b[i] + c[i];
    }
}

#[compute(workgroup_size = [64, 1, 1])]
fn scale_in_place(data: &mut [f32], count: u32, factor: f32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        data[i] = data[i] * factor;
    }
}

#[compute(workgroup_size = [64, 1, 1])]
fn clamp_in_place(data: &mut [f32], count: u32, low: f32, high: f32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        data[i] = goldy::gpu::min(goldy::gpu::max(data[i], low), high);
    }
}

/// Reads its neighbour's element.
#[compute(workgroup_size = [64, 1, 1])]
fn shift(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32) {
    let i = goldy::gpu::global_id().x;
    if i + 1 < count {
        output[i] = input[i + 1];
    }
}

#[compute(workgroup_size = [128, 1, 1])]
fn bias_wide(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, bias: f32) {
    let i = goldy::gpu::global_id().x;
    if i < count {
        output[i] = input[i] + bias;
    }
}

struct Kernels {
    scale: scale::Kernel,
    bias: bias::Kernel,
    square: square::Kernel,
    add: add::Kernel,
    multiply_add: multiply_add::Kernel,
    scale_in_place: scale_in_place::Kernel,
    clamp_in_place: clamp_in_place::Kernel,
    shift: shift::Kernel,
    bias_wide: bias_wide::Kernel,
}

impl Kernels {
    fn new(device: &Runtime) -> anyhow::Result<Self> {
        Ok(Self {
            scale: scale::Kernel::prepare(device)?,
            bias: bias::Kernel::prepare(device)?,
            square: square::Kernel::prepare(device)?,
            add: add::Kernel::prepare(device)?,
            multiply_add: multiply_add::Kernel::prepare(device)?,
            scale_in_place: scale_in_place::Kernel::prepare(device)?,
            clamp_in_place: clamp_in_place::Kernel::prepare(device)?,
            shift: shift::Kernel::prepare(device)?,
            bias_wide: bias_wide::Kernel::prepare(device)?,
        })
    }
}

/// Whether `device` rounds each statement as written, so fused and unfused programs
/// store identical bytes.
fn keeps_statements_apart(device: &Runtime) -> bool {
    matches!(
        device.capabilities().fp_contraction,
        FpContraction::Never | FpContraction::Expression
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Scale(f32),
    Bias(f32),
    Square,
    Add,
    MultiplyAdd,
    ScaleInPlace(f32),
    ClampInPlace(f32, f32),
    /// Hazards: a neighbour read, another workgroup size, half the grid.
    Shift,
    Wide(f32),
    HalfGrid(f32),
}

impl Op {
    /// Buffers read before the one written, which in-place operations also read.
    fn reads(self) -> usize {
        match self {
            Op::Add => 2,
            Op::MultiplyAdd => 3,
            Op::ScaleInPlace(_) | Op::ClampInPlace(..) => 0,
            _ => 1,
        }
    }

    fn scalars(self) -> usize {
        match self {
            Op::Square | Op::Add | Op::MultiplyAdd | Op::Shift => 1,
            Op::ClampInPlace(..) => 3,
            _ => 2,
        }
    }
}

#[derive(Debug, Clone)]
struct Stage {
    op: Op,
    reads: [u8; 3],
    write: u8,
    count: u8,
}

impl Stage {
    /// Pool buffers in formal order.
    fn resources(&self) -> Vec<usize> {
        let mut r: Vec<usize> = self.reads[..self.op.reads()]
            .iter()
            .map(|&b| b as usize % POOL)
            .collect();
        let mut write = self.write as usize % POOL;
        if self.op == Op::Shift && r[0] == write {
            // In place, a neighbour read races in the unfused dispatch too.
            write = (write + 1) % POOL;
        }
        r.push(write);
        r
    }

    fn count(&self) -> u32 {
        COUNTS[self.count as usize % COUNTS.len()]
    }
}

#[derive(Debug, Clone)]
struct ChainSpec {
    stages: Vec<Stage>,
    seed: u64,
    /// One argument, by stage and resource position, bound through a view of its
    /// buffer that starts 8 elements in. The view binds the whole buffer, so the kernel
    /// indexes it from the buffer's start; only its identity is a sub-range.
    narrowed: Option<(u8, u8)>,
}

fn factor() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(-1.0f32),
        Just(0.5),
        Just(2.0),
        Just(-0.0),
        (-3.0f32..3.0),
        Just(1.0e-3),
    ]
}

fn pointwise() -> impl Strategy<Value = Op> {
    prop_oneof![
        factor().prop_map(Op::Scale),
        factor().prop_map(Op::Bias),
        Just(Op::Square),
        Just(Op::Add),
        Just(Op::MultiplyAdd),
        factor().prop_map(Op::ScaleInPlace),
        (-2.0f32..0.0, 0.0f32..2.0).prop_map(|(l, h)| Op::ClampInPlace(l, h)),
    ]
}

fn hazard() -> impl Strategy<Value = Op> {
    prop_oneof![
        Just(Op::Shift),
        factor().prop_map(Op::Wide),
        factor().prop_map(Op::HalfGrid)
    ]
}

fn stage(op: impl Strategy<Value = Op>) -> impl Strategy<Value = Stage> {
    (op, any::<[u8; 3]>(), any::<u8>(), any::<u8>()).prop_map(|(op, reads, write, count)| Stage {
        op,
        reads,
        write,
        count,
    })
}

/// Chains every tier may fuse; `hazards` also draws hazardous stages and narrowed views.
fn chain(hazards: bool) -> impl Strategy<Value = ChainSpec> {
    let op = if hazards {
        prop_oneof![3 => pointwise(), 1 => hazard()].boxed()
    } else {
        pointwise().boxed()
    };
    let narrowed = if hazards {
        prop::option::weighted(0.3, any::<(u8, u8)>()).boxed()
    } else {
        Just(None).boxed()
    };
    (prop::collection::vec(stage(op), 2..7), any::<u64>(), narrowed).prop_map(|(stages, seed, narrowed)| ChainSpec {
        narrowed: narrowed.map(|(k, r)| (k % stages.len() as u8, r)),
        stages,
        seed,
    })
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Finite values in `[-2, 2)`, with signed zeros, subnormals and tiny values.
fn pool_data(seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..POOL)
        .map(|_| {
            (0..LEN)
                .map(|_| {
                    let r = splitmix(&mut state);
                    match r % 64 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => f32::from_bits(1 + (r >> 40) as u32 % 1000),
                        3 => 1.0e-30,
                        _ => (r >> 40) as f32 / (1u64 << 22) as f32 - 2.0,
                    }
                })
                .collect()
        })
        .collect()
}

/// An argument: a pool buffer, and whether it is bound through the narrowed view.
type Arg = (usize, bool);

fn args(spec: &ChainSpec, s: usize) -> Vec<Arg> {
    let r = spec.stages[s].resources();
    let narrowed = spec
        .narrowed
        .and_then(|(k, p)| (k as usize == s).then_some(p as usize % r.len()));
    r.iter().enumerate().map(|(p, &b)| (b, narrowed == Some(p))).collect()
}

fn threads(op: Op) -> u32 {
    match op {
        Op::HalfGrid(_) => (N / 2).div_ceil(64) * 64,
        Op::Wide(_) => N.div_ceil(128) * 128,
        _ => N.div_ceil(64) * 64,
    }
}

/// Each element as exact arithmetic gives it, and a bound on how far any rounding of
/// the chain's operations can move it.
#[derive(Clone, Copy, Default)]
struct Bounded {
    v: f64,
    e: f64,
}

impl Bounded {
    /// Whether every rounding of the element stays far from overflow.
    fn in_range(self) -> bool {
        self.v.abs() + self.e < f64::from(f32::MAX) / 4.0
    }
}

/// Unit roundoff, and a margin per operation for a device that flushes subnormals.
const U: f64 = f32::EPSILON as f64 / 2.0;
const TINY: f64 = 4.0 * f32::MIN_POSITIVE as f64;

/// A result whose rounding may overflow is out of range for every stage after it: the
/// device stores infinity, which a later scale by a small factor keeps infinite.
fn rounded(v: f64, e: f64) -> Bounded {
    let b = Bounded {
        v,
        e: e + U * v.abs() * (1.0 + 1.0e-9) + TINY,
    };
    if b.in_range() {
        b
    } else {
        Bounded { v, e: f64::INFINITY }
    }
}

/// The chain on the host, from `init`.
fn model(spec: &ChainSpec, init: &[Vec<f32>]) -> Vec<Vec<Bounded>> {
    let p = init
        .iter()
        .map(|b| {
            b.iter()
                .map(|&v| Bounded {
                    v: f64::from(v),
                    e: if v.is_subnormal() { f64::from(v.abs()) } else { 0.0 },
                })
                .collect()
        })
        .collect();
    model_from(spec, p)
}

/// The chain on the host, from `p`.
fn model_from(spec: &ChainSpec, mut p: Vec<Vec<Bounded>>) -> Vec<Vec<Bounded>> {
    for (s, stage) in spec.stages.iter().enumerate() {
        let a = args(spec, s);
        let active = stage.count().min(threads(stage.op)) as usize;
        let at = |p: &[Vec<Bounded>], (b, _): Arg, i: usize| p[b][i];
        let mut out = Vec::with_capacity(active);
        for i in 0..active {
            let x = at(&p, a[0], i);
            let y = match stage.op {
                Op::Scale(f) | Op::ScaleInPlace(f) => rounded(x.v * f64::from(f), x.e * f64::from(f).abs()),
                Op::Bias(b) | Op::Wide(b) | Op::HalfGrid(b) => rounded(x.v + f64::from(b), x.e),
                Op::Square => rounded(x.v * x.v, 2.0 * x.v.abs() * x.e + x.e * x.e),
                Op::Add => {
                    let y = at(&p, a[1], i);
                    rounded(x.v + y.v, x.e + y.e)
                }
                Op::MultiplyAdd => {
                    let (y, z) = (at(&p, a[1], i), at(&p, a[2], i));
                    let product = x.v * y.v;
                    let e = x.v.abs() * y.e + y.v.abs() * x.e + x.e * y.e + z.e + U * product.abs() + TINY;
                    rounded(product + z.v, e)
                }
                Op::ClampInPlace(l, h) => Bounded {
                    v: x.v.max(f64::from(l)).min(f64::from(h)),
                    e: x.e,
                },
                Op::Shift if i + 1 < active => at(&p, a[0], i + 1),
                Op::Shift => continue,
            };
            out.push(y);
        }
        let (b, _) = *a.last().unwrap();
        for (i, y) in out.into_iter().enumerate() {
            p[b][i] = y;
        }
    }
    p
}

/// The rejection the composed tier must report for `spec`, if any.
#[derive(Debug, Clone, PartialEq)]
enum Expected {
    WorkgroupSize(usize),
    Grid(usize),
    PartialAlias(usize),
    ScalarLimit(usize),
    NonLocalDependence,
}

fn workgroup(op: Op) -> u32 {
    if matches!(op, Op::Wide(_)) {
        128
    } else {
        64
    }
}

fn expected_rejection(spec: &ChainSpec) -> Option<Expected> {
    let first = spec.stages[0].op;
    for (k, s) in spec.stages.iter().enumerate() {
        if workgroup(s.op) != workgroup(first) {
            return Some(Expected::WorkgroupSize(k));
        }
        if threads(s.op) / workgroup(s.op) != threads(first) / workgroup(first) {
            return Some(Expected::Grid(k));
        }
    }
    // Distinct arguments in order of first use: (argument, written, first stage).
    let mut parcels: Vec<(Arg, bool, usize)> = Vec::new();
    for k in 0..spec.stages.len() {
        let a = args(spec, k);
        for (p, &arg) in a.iter().enumerate() {
            let in_place = spec.stages[k].op.reads() == 0;
            let writes = p + 1 == a.len() || in_place;
            match parcels.iter_mut().find(|q| q.0 == arg) {
                Some(q) => q.1 |= writes,
                None => parcels.push((arg, writes, k)),
            }
        }
    }
    for (x, a) in parcels.iter().enumerate() {
        if let Some(b) = parcels[x + 1..].iter().find(|b| (a.1 || b.1) && a.0 .0 == b.0 .0) {
            return Some(Expected::PartialAlias(b.2));
        }
    }
    let scalars: usize = spec.stages.iter().map(|s| s.op.scalars()).sum();
    if scalars > 8 {
        return Some(Expected::ScalarLimit(scalars));
    }
    // A neighbour read of a parcel another stage writes.
    let written = |b: Arg, except: usize| {
        (0..spec.stages.len())
            .filter(|&k| k != except)
            .any(|k| args(spec, k).last() == Some(&b) || (spec.stages[k].op.reads() == 0 && args(spec, k)[0] == b))
    };
    let neighbour = (0..spec.stages.len()).any(|k| spec.stages[k].op == Op::Shift && written(args(spec, k)[0], k));
    neighbour.then_some(Expected::NonLocalDependence)
}

fn matches_expected(r: &FusionRejection, want: &Expected) -> bool {
    match (r, want) {
        (FusionRejection::WorkgroupSize { stage, .. }, Expected::WorkgroupSize(k)) => stage == k,
        (FusionRejection::Grid { stage, .. }, Expected::Grid(k)) => stage == k,
        (FusionRejection::PartialAlias { stage, .. }, Expected::PartialAlias(k)) => stage == k,
        (FusionRejection::ScalarLimit { count, max: 8 }, Expected::ScalarLimit(n)) => count == n,
        (FusionRejection::NonLocalDependence { kernel, .. }, Expected::NonLocalDependence) => kernel == "shift",
        _ => false,
    }
}

fn pool(device: &Runtime, init: &[Vec<f32>]) -> Result<Vec<Tensor>, TestCaseError> {
    init.iter()
        .map(|d| Tensor::from_f32(device, TensorShape::vector(LEN as u32), d).map_err(fail))
        .collect()
}

/// The chain's invocations over `pool`, handed to `f`.
fn with_stages<R>(
    k: &Kernels,
    spec: &ChainSpec,
    pool: &[Tensor],
    f: impl FnOnce(&[Invocation<'_>]) -> R,
) -> Result<R, TestCaseError> {
    let views: Vec<_> = pool.iter().map(Tensor::view).collect();
    let narrowed = match spec.narrowed {
        Some((s, _)) => {
            let (b, _) = *args(spec, s as usize)
                .iter()
                .find(|a| a.1)
                .expect("a narrowed argument");
            Some(pool[b].view().narrow(0, 8, LEN as u32 - 8).map_err(fail)?)
        }
        None => None,
    };
    let stages: Vec<Invocation<'_>> = spec
        .stages
        .iter()
        .enumerate()
        .map(|(s, stage)| {
            let a = args(spec, s);
            let arg = |p: usize| {
                if a[p].1 {
                    narrowed.as_ref().unwrap()
                } else {
                    &views[a[p].0]
                }
            };
            let n = stage.count();
            let invocation = match stage.op {
                Op::Scale(f) => k.scale.invoke(arg(0), arg(1), n, f),
                Op::Bias(b) | Op::HalfGrid(b) => k.bias.invoke(arg(0), arg(1), n, b),
                Op::Square => k.square.invoke(arg(0), arg(1), n),
                Op::Add => k.add.invoke(arg(0), arg(1), arg(2), n),
                Op::MultiplyAdd => k.multiply_add.invoke(arg(0), arg(1), arg(2), arg(3), n),
                Op::ScaleInPlace(f) => k.scale_in_place.invoke(arg(0), n, f),
                Op::ClampInPlace(l, h) => k.clamp_in_place.invoke(arg(0), n, l, h),
                Op::Shift => k.shift.invoke(arg(0), arg(1), n),
                Op::Wide(b) => k.bias_wide.invoke(arg(0), arg(1), n, b),
            };
            invocation.over_1d(if matches!(stage.op, Op::HalfGrid(_)) { N / 2 } else { N })
        })
        .collect();
    Ok(f(&stages))
}

/// Every pool buffer after one submit of `scheme`.
fn read_back(scheme: &mut Scheme, pool: &[Tensor]) -> Result<Vec<Vec<f32>>, TestCaseError> {
    let mut frame = scheme.submit().map_err(fail)?;
    pool.iter()
        .map(|t| Ok((&mut frame >> t.buffer()).take::<f32>().map_err(fail)?.to_vec()))
        .collect()
}

/// `got` against `want`: bit for bit when `exact`, else within twice the model's bound.
fn compare(
    what: &str,
    want: &[Vec<f32>],
    got: &[Vec<f32>],
    model: &[Vec<Bounded>],
    exact: bool,
) -> Result<(), TestCaseError> {
    for (p, (w, g)) in want.iter().zip(got).enumerate() {
        for (i, (&w, &g)) in w.iter().zip(g).enumerate() {
            let m = model[p][i];
            let ok = if exact {
                w.to_bits() == g.to_bits()
            } else {
                !m.in_range() || (f64::from(w) - f64::from(g)).abs() <= 2.0 * m.e
            };
            if !ok {
                return Err(fail(format!(
                    "{what}: buffer {p} element {i}: {w:?} became {g:?} (model {} ± {})",
                    m.v, m.e
                )));
            }
        }
    }
    Ok(())
}

/// The unfused chain within the host model's bound, which checks the model.
fn check_model(got: &[Vec<f32>], model: &[Vec<Bounded>]) -> Result<(), TestCaseError> {
    for (p, (g, m)) in got.iter().zip(model).enumerate() {
        if let Some(i) = g
            .iter()
            .zip(m)
            .position(|(&g, m)| m.in_range() && (f64::from(g) - m.v).abs() > m.e)
        {
            return Err(fail(format!(
                "unfused buffer {p} element {i} is {:?}, the host model {} ± {}",
                g[i], m[i].v, m[i].e
            )));
        }
    }
    Ok(())
}

fn unfused(device: &Runtime, k: &Kernels, spec: &ChainSpec, init: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, TestCaseError> {
    let pool = pool(device, init)?;
    let ctx = device.create_context().map_err(fail)?;
    let mut scheme = Scheme::new(&ctx);
    scheme.set_automatic_fusion(false);
    with_stages(k, spec, &pool, |stages| {
        stages
            .iter()
            .enumerate()
            .try_for_each(|(s, stage)| stage.record(&mut scheme, format!("stage{s}")).map(drop))
    })?
    .map_err(fail)?;
    read_back(&mut scheme, &pool)
}

/// Explicit composition, with and without forwarding: rejected exactly when the model
/// says, otherwise storing what the unfused chain stores.
fn composed_case(device: &Runtime, k: &Kernels, spec: &ChainSpec) -> Result<(), TestCaseError> {
    let init = pool_data(spec.seed);
    let want = unfused(device, k, spec, &init)?;
    let model = model(spec, &init);
    check_model(&want, &model)?;
    let expected = expected_rejection(spec);
    for conservative in [false, true] {
        let what = if conservative { "conservative" } else { "forwarded" };
        let pool = pool(device, &init)?;
        let ctx = device.create_context().map_err(fail)?;
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(false);
        let prepared = with_stages(k, spec, &pool, |stages| {
            let prepared = if conservative {
                FusedKernel::prepare_conservative(device, stages)
            } else {
                FusedKernel::prepare(device, stages)
            };
            prepared.map(|fused| fused.record(&mut scheme, "fused", stages).map(drop))
        })?;
        match (prepared, &expected) {
            (Ok(recorded), None) => recorded.map_err(fail)?,
            (Ok(_), Some(e)) => return Err(fail(format!("{what}: fused, but expected {e:?}"))),
            (Err(FusionError::Rejected(r)), Some(e)) if matches_expected(&r, e) => continue,
            (Err(e), _) => return Err(fail(format!("{what}: {e}, expected {expected:?}"))),
        }
        prop_assert_eq!(scheme.ir_node_count(), 1);
        let got = read_back(&mut scheme, &pool)?;
        compare(what, &want, &got, &model, keeps_statements_apart(device))?;
    }
    Ok(())
}

/// Frames a retained chain runs at least: frame 1 settles, 2 plans and starts the
/// compiles, the first frame after they land promotes, and the rest replay the fused plan.
const FRAMES: u32 = 5;

fn record(scheme: &mut Scheme, k: &Kernels, spec: &ChainSpec, pool: &[Tensor]) -> Result<(), TestCaseError> {
    with_stages(k, spec, pool, |stages| {
        stages
            .iter()
            .enumerate()
            .try_for_each(|(s, stage)| stage.record(scheme, format!("stage{s}")).map(drop))
    })?
    .map_err(fail)
}

/// Automatic fusion of the retained chain against an unfused twin, frame by frame:
/// byte for byte as recorded, within the host model's bound when relaxed.
fn automatic_case(
    device: &Runtime,
    k: &Kernels,
    spec: &ChainSpec,
    policy: ArithmeticPolicy,
) -> Result<(), TestCaseError> {
    let _pins = (
        goldy::test_support::SpecializationOverride::force_disabled(),
        goldy::test_support::CbReuseOverride::force_enabled(),
        // CPU-emulated devices stay unfused unless a test opts in.
        goldy::test_support::FusionOverride::force_enabled(),
    );
    let init = pool_data(spec.seed);
    let ctx = device.create_context().map_err(fail)?;
    let (unfused_pool, fused_pool) = (pool(device, &init)?, pool(device, &init)?);
    let mut unfused = Scheme::new(&ctx);
    unfused.set_automatic_fusion(false);
    let mut fused = Scheme::new(&ctx);
    fused.set_automatic_fusion(true);
    fused.set_arithmetic_policy(policy);
    record(&mut unfused, k, spec, &unfused_pool)?;
    record(&mut fused, k, spec, &fused_pool)?;
    let exact = policy == ArithmeticPolicy::MatchRecorded;
    let mut bound = model(spec, &init);
    let mut frames = settle::Frames::at_least(FRAMES);
    while let Some(frame) = frames.next(fused.compiles_pending()) {
        let want = read_back(&mut unfused, &unfused_pool)?;
        let got = read_back(&mut fused, &fused_pool)?;
        check_model(&want, &bound)?;
        compare(&format!("frame {frame}"), &want, &got, &bound, exact)?;
        bound = model_from(spec, bound);
    }
    let report = fused.fusion_report();
    for region in &report.regions {
        prop_assert!(
            region.status == FusionRegionStatus::Promoted,
            "{:?}: {:?}",
            region.labels,
            region.status
        );
    }
    let fusible = expected_rejection(spec).is_none() && (!exact || keeps_statements_apart(device));
    prop_assert!(
        !fusible || fused.executed_node_count() < spec.stages.len(),
        "a fusible chain ran unfused: {:?}",
        report
    );
    Ok(())
}

/// The stages each region and each rejected run of the automatic plan cover, by label,
/// with the rejection's reason.
type Plan = (Vec<Vec<String>>, Vec<(Vec<String>, FusionRejection)>);

fn plan(device: &Runtime, k: &Kernels, spec: &ChainSpec, policy: ArithmeticPolicy) -> Result<Plan, TestCaseError> {
    let _fusion = goldy::test_support::FusionOverride::force_enabled();
    let pool = pool(device, &pool_data(spec.seed))?;
    let ctx = device.create_context().map_err(fail)?;
    let mut scheme = Scheme::new(&ctx);
    scheme.set_automatic_fusion(true);
    scheme.set_arithmetic_policy(policy);
    record(&mut scheme, k, spec, &pool)?;
    settle::settle(&mut scheme, 3);
    let report = scheme.fusion_report();
    let labels = |l: &[goldy::SchemeLabel]| l.iter().map(|l| l.as_str().to_string()).collect::<Vec<_>>();
    Ok((
        report.regions.iter().map(|r| labels(&r.labels)).collect(),
        report
            .rejected
            .iter()
            .map(|r| (labels(&r.labels), r.reason.clone()))
            .collect(),
    ))
}

/// The stages a run of labels covers.
fn span(labels: &[String]) -> std::ops::Range<usize> {
    let stage = |l: &String| l.trim_start_matches("stage").parse::<usize>().expect("a stage label");
    stage(&labels[0])..stage(labels.last().expect("a run has stages")) + 1
}

/// The first stage of `run`, counted from its start, that reads a value an earlier
/// stage of `run` writes: what a compiler contracting across statements may fuse.
fn carried(spec: &ChainSpec, run: std::ops::Range<usize>) -> Option<usize> {
    let written = |k: usize| *args(spec, k).last().expect("a stage writes");
    (run.start + 1..run.end)
        .find(|&r| {
            let a = args(spec, r);
            let read = if spec.stages[r].op.reads() == 0 {
                &a[..]
            } else {
                &a[..a.len() - 1]
            };
            read.iter().any(|x| (run.start..r).any(|w| written(w) == *x))
        })
        .map(|r| r - run.start)
}

/// The same chain planned on devices whose compilers contract at each level: what
/// matched rounding declines, and that relaxed arithmetic declines nothing for it.
/// Returns whether the levels that decline declined something.
fn contraction_case(devices: &[(FpContraction, Runtime, Kernels)], spec: &ChainSpec) -> Result<bool, TestCaseError> {
    let (_, never_device, never_kernels) = &devices[0];
    let never = plan(never_device, never_kernels, spec, ArithmeticPolicy::MatchRecorded)?;
    let contraction = |r: &FusionRejection| matches!(r, FusionRejection::Contraction { .. });
    prop_assert!(!never.1.iter().any(|(_, r)| contraction(r)), "{:?}", never);
    let mut declined = true;
    for (level, device, k) in devices {
        let relaxed = plan(device, k, spec, ArithmeticPolicy::Relaxed)?;
        prop_assert_eq!(&relaxed, &never, "{:?} relaxed", level);
        let exact = plan(device, k, spec, ArithmeticPolicy::MatchRecorded)?;
        match level {
            FpContraction::Never | FpContraction::Expression => prop_assert_eq!(&exact, &never, "{:?}", level),
            FpContraction::Unmarked => {
                for region in &exact.0 {
                    prop_assert_eq!(carried(spec, span(region)), None, "{:?} carries a float", region);
                }
                for (run, reason) in &exact.1 {
                    if let FusionRejection::Contraction { stage } = reason {
                        prop_assert_eq!(carried(spec, span(run)), Some(*stage), "{:?}", run);
                    }
                }
                let carries = never.0.iter().any(|r| carried(spec, span(r)).is_some());
                declined &= !carries || exact.1.iter().any(|(_, r)| contraction(r));
            }
            _ => {
                prop_assert!(exact.0.is_empty(), "{:?} fused {:?}", level, exact.0);
                for region in &never.0 {
                    let pair = vec![region[0].clone(), region[1].clone()];
                    let rejected = (pair, FusionRejection::Contraction { stage: 1 });
                    prop_assert!(exact.1.contains(&rejected), "{:?}: {:?}", level, exact.1);
                }
                declined &= !never.0.is_empty();
            }
        }
    }
    Ok(declined)
}

/// [`contraction_case`] on a mock device at each contraction level, so every runner
/// plans for every device.
fn contraction_trial() -> anyhow::Result<()> {
    use FpContraction::{Anywhere, Expression, Never, Unmarked};
    let devices = [Never, Expression, Unmarked, Anywhere]
        .into_iter()
        .map(|level| {
            let device = goldy::test_support::mock_runtime_contracting(level);
            let device = Arc::try_unwrap(device).map_err(|_| anyhow::anyhow!("a fresh mock is unshared"))?;
            let kernels = Kernels::new(&device)?;
            Ok((level, device, kernels))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let declined = Cell::new(0u32);
    check(
        "automatic_declines_what_the_device_may_contract",
        32,
        chain(true),
        |spec| {
            declined.set(declined.get() + u32::from(contraction_case(&devices, &spec)?));
            Ok(())
        },
    )?;
    anyhow::ensure!(
        declined.get() * 4 >= cases(32),
        "only {} chains were declined",
        declined.get()
    );
    Ok(())
}

pub(super) fn main() {
    let mut args = libtest_mimic::Arguments::from_args();
    let instance = Instance::new().expect("instance");
    let device = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("adapter")
        .request_runtime(&RuntimeDescriptor::default())
        .expect("runtime");
    submission::clamp_test_threads(&mut args, &device);
    let device = Arc::new(device);
    let kernels = Arc::new(Kernels::new(&device).expect("kernels"));
    let trial = |name: &'static str, test: fn(&Runtime, &Kernels) -> anyhow::Result<()>| {
        let (device, kernels) = (Arc::clone(&device), Arc::clone(&kernels));
        libtest_mimic::Trial::test(name, move || Ok(test(&device, &kernels)?))
    };
    let tests = vec![
        libtest_mimic::Trial::test("automatic_declines_what_the_device_may_contract", || {
            Ok(contraction_trial()?)
        }),
        trial("composed_random_chains_match_unfused", |device, k| {
            let fused = Cell::new(0u32);
            check("composed_random_chains_match_unfused", 24, chain(false), |spec| {
                fused.set(fused.get() + u32::from(expected_rejection(&spec).is_none()));
                composed_case(device, k, &spec)
            })?;
            anyhow::ensure!(fused.get() * 2 >= cases(24), "only {} chains fused", fused.get());
            Ok(())
        }),
        trial("composed_rejects_hazardous_chains", |device, k| {
            let rejected = Cell::new(0u32);
            check("composed_rejects_hazardous_chains", 24, chain(true), |spec| {
                rejected.set(rejected.get() + u32::from(expected_rejection(&spec).is_some()));
                composed_case(device, k, &spec)
            })?;
            anyhow::ensure!(
                rejected.get() * 2 >= cases(24),
                "only {} chains rejected",
                rejected.get()
            );
            Ok(())
        }),
        trial("automatic_random_chains_match_unfused", |device, k| {
            check("automatic_random_chains_match_unfused", 16, chain(true), |spec| {
                automatic_case(device, k, &spec, ArithmeticPolicy::MatchRecorded)
            })
        }),
        trial("relaxed_random_chains_stay_within_rounding_bound", |device, k| {
            check(
                "relaxed_random_chains_stay_within_rounding_bound",
                12,
                chain(false),
                |spec| automatic_case(device, k, &spec, ArithmeticPolicy::Relaxed),
            )
        }),
    ];
    libtest_mimic::run(&args, tests).exit();
}
