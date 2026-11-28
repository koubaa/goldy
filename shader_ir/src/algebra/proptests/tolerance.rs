//! Reduction orders: each order against a reference fold of the same terms, and two
//! orders of a sum against each other within the rounding bound.

use super::build::{build, Built};
use super::check;
use super::gen::{
    float, input, order, read, reduce_op, shape, term, InputSpec, Order, RegionSpec, Store, TermSpec, ValueSpec, LONG,
};
use super::laws::{data, env, Data};
use crate::algebra::*;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

/// `out[..] = reduce_k(body)` in sequential order and in `order`.
#[derive(Debug, Clone)]
struct ReductionSpec {
    inputs: Vec<InputSpec>,
    shape: Vec<u8>,
    op: ReduceOp,
    extent: u8,
    order: Order,
    body: TermSpec,
    scalars: Vec<f32>,
}

fn reduction() -> impl Strategy<Value = ReductionSpec> {
    // Mostly long sums of data in several lanes, which is where orders differ.
    let long_input = (input(), LONG..=u8::MAX).prop_map(|(mut input, e)| {
        input.shape.truncate(1);
        input.shape.resize(1, e);
        input
    });
    let lanes = (1u32..4, 1u8..4).prop_map(|(l, accumulators)| Order::Lanes {
        lanes: 1 << l,
        accumulators,
    });
    let product = (read(), read()).prop_map(|(a, b)| TermSpec::Binary(BinaryOp::Mul, Box::new(a), Box::new(b)));
    (
        prop::collection::vec(prop_oneof![input(), long_input], 1..4),
        shape().prop_map(|mut s| {
            s.truncate(1);
            s
        }),
        prop_oneof![3 => Just(ReduceOp::Sum), 1 => reduce_op()],
        prop_oneof![1 => 0..LONG, 3 => LONG..=u8::MAX],
        prop_oneof![1 => order(), 3 => lanes],
        prop_oneof![term(), read(), product],
        prop::collection::vec(float(), 0..3),
    )
        .prop_map(|(inputs, shape, op, extent, order, body, scalars)| ReductionSpec {
            inputs,
            shape,
            op,
            extent,
            order,
            body,
            scalars,
        })
}

/// `t` with every read naming one of the `n` inputs.
fn inputs_only(t: &TermSpec, n: u8) -> TermSpec {
    let f = |t: &TermSpec| Box::new(inputs_only(t, n));
    match t {
        TermSpec::Read { value, axes } => TermSpec::Read {
            value: value % n,
            axes: axes.clone(),
        },
        TermSpec::Unary(op, a) => TermSpec::Unary(*op, f(a)),
        TermSpec::Binary(op, a, b) => TermSpec::Binary(*op, f(a), f(b)),
        TermSpec::Select {
            lhs,
            cmp,
            rhs,
            then,
            otherwise,
        } => TermSpec::Select {
            lhs: lhs.clone(),
            cmp: *cmp,
            rhs: rhs.clone(),
            then: f(then),
            otherwise: f(otherwise),
        },
        TermSpec::Reduce {
            op,
            order,
            extent,
            binder,
            body,
        } => TermSpec::Reduce {
            op: *op,
            order: *order,
            extent: *extent,
            binder: *binder,
            body: f(body),
        },
        other => other.clone(),
    }
}

/// The two reductions, and their terms as a third output over `[.., k]`.
struct Reductions {
    built: Built,
    outputs: [ValueId; 3],
    extent: usize,
}

fn reductions(spec: &ReductionSpec) -> Reductions {
    let body = inputs_only(&spec.body, spec.inputs.len() as u8);
    let value = |order| ValueSpec {
        shape: spec.shape.clone(),
        domain: vec![0, 0],
        store: Store::Fresh,
        body: TermSpec::Reduce {
            op: spec.op,
            order,
            extent: spec.extent,
            binder: 0,
            body: Box::new(body.clone()),
        },
    };
    let mut built = build(&RegionSpec {
        inputs: spec.inputs.clone(),
        values: vec![value(Order::Sequential), value(spec.order)],
        scalars: spec.scalars.clone(),
        rows: 1,
    });
    let find = |r: &Region, name: &str| r.values().find(|(_, v)| v.name == name).unwrap().0;
    let (seq, lanes) = (find(&built.region, "v0"), find(&built.region, "v1"));
    let value = built.region.value(seq).unwrap().clone();
    let def = value.definition.unwrap();
    let (domain, shape, body, extent) = match def.body {
        Term::Reduce {
            index, extent, body, ..
        } => {
            let shape: Vec<u32> = value.shape.iter().copied().chain([extent]).collect();
            (
                def.domain.iter().copied().chain([index]).collect::<Vec<_>>(),
                shape,
                *body,
                extent,
            )
        }
        // With every index variable in scope the builder emits the body alone.
        body => (def.domain.clone(), value.shape.clone(), body, 1),
    };
    let parcel = ParcelId(built.parcels.len() as u32);
    built.parcels.push(shape.iter().product::<u32>() as usize);
    let terms = built
        .region
        .output("t", &shape, &domain, body, Storage::packed(parcel, &shape));
    Reductions {
        built,
        outputs: [seq, lanes, terms],
        extent: extent as usize,
    }
}

/// Each element's sequential result, `order` result and terms.
fn evaluate(r: &Reductions, data: &Data) -> Result<Vec<(f32, f32, Vec<f32>)>, TestCaseError> {
    let mut env = env(&r.built, data);
    r.built
        .region
        .evaluate(&mut env)
        .map_err(|e| TestCaseError::fail(format!("evaluate: {e}\n{}", r.built.region)))?;
    let parcel = |id: ValueId| &env.parcels[&r.built.region.value(id).unwrap().storage.as_ref().unwrap().parcel];
    let [seq, lanes, terms] = r.outputs.map(parcel);
    let elements: u32 = r.built.region.value(r.outputs[0]).unwrap().shape.iter().product();
    Ok(seq
        .iter()
        .zip(lanes)
        .take(elements as usize)
        .enumerate()
        .map(|(e, (&s, &l))| (s, l, terms[e * r.extent..(e + 1) * r.extent].to_vec()))
        .collect())
}

/// [`ReduceOrder::Lanes`] as its documentation states it.
fn lanes_reference(op: ReduceOp, terms: &[f32], lanes: usize, accumulators: usize) -> f32 {
    let mut partials: Vec<f32> = (0..lanes)
        .map(|l| {
            let mut accs = vec![op.identity(); accumulators];
            for (m, &t) in terms.iter().skip(l).step_by(lanes).enumerate() {
                accs[m % accumulators] = op.combine(accs[m % accumulators], t);
            }
            accs[1..].iter().fold(accs[0], |p, &a| op.combine(p, a))
        })
        .collect();
    let mut s = lanes / 2;
    while s > 0 {
        for l in 0..s {
            partials[l] = op.combine(partials[l], partials[l + s]);
        }
        s /= 2;
    }
    partials[0]
}

fn reference(op: ReduceOp, order: Order, terms: &[f32]) -> f32 {
    match order {
        Order::Sequential => terms.iter().fold(op.identity(), |a, &t| op.combine(a, t)),
        Order::Lanes { lanes, accumulators } => {
            lanes_reference(op, terms, usize::from(lanes), usize::from(accumulators))
        }
    }
}

/// Equal bits, both NaN, or for a max or min both zero. Rust leaves the sign and
/// payload of a NaN that arithmetic produces unspecified, and which zero `f32::max` and
/// `f32::min` return for `0.0` and `-0.0`, so an optimized build may differ there
/// between the interpreter and the host fold.
fn same(op: ReduceOp, a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) || (op != ReduceOp::Sum && a == b)
}

#[test]
fn reduction_orders_match_reference_folds() {
    check(
        "reduction_orders_match_reference_folds",
        (reduction(), data()),
        |(spec, data)| {
            let r = reductions(&spec);
            for (e, (seq, lanes, terms)) in evaluate(&r, &data)?.into_iter().enumerate() {
                let want = (
                    reference(spec.op, Order::Sequential, &terms),
                    reference(spec.op, spec.order, &terms),
                );
                prop_assert!(
                    same(spec.op, seq, want.0) && same(spec.op, lanes, want.1),
                    "element {}: {:?} and {:?} for {:?}, want {:?}\n{}",
                    e,
                    seq,
                    lanes,
                    terms,
                    want,
                    r.built.region
                );
            }
            Ok(())
        },
    );
}

/// `γ_n = n·u / (1 - n·u)` for `u = 2^-24`.
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * f64::from(f32::EPSILON) / 2.0;
    nu / (1.0 - nu)
}

#[test]
fn reordered_reductions_stay_within_rounding_bound() {
    let long_sums = std::cell::Cell::new(0u32);
    check(
        "reordered_reductions_stay_within_rounding_bound",
        (reduction(), data()),
        |(spec, data)| {
            let r = reductions(&spec);
            let mut long = false;
            for (e, (seq, lanes, terms)) in evaluate(&r, &data)?.into_iter().enumerate() {
                let what = || format!("element {e}: {seq:?} and {lanes:?} for {terms:?}\n{}", r.built.region);
                if spec.op != ReduceOp::Sum {
                    // Max and min ignore NaN terms; only the sign of a zero may differ.
                    prop_assert!(seq == lanes || (seq.is_nan() && lanes.is_nan()), "{}", what());
                    continue;
                }
                let finite: f64 = terms
                    .iter()
                    .filter(|t| t.is_finite())
                    .map(|&t| f64::from(t).abs())
                    .sum();
                if terms.iter().any(|t| t.is_nan()) || finite > f64::from(f32::MAX) / 4.0 {
                    continue;
                }
                let infinite: Vec<f32> = terms.iter().copied().filter(|t| t.is_infinite()).collect();
                if let Some(&inf) = infinite.first() {
                    if infinite.iter().all(|&t| t == inf) {
                        prop_assert!(seq == inf && lanes == inf, "{}", what());
                    }
                    continue;
                }
                // Each order is within `γ_{n-1}·Σ|t|` of the exact sum.
                let bound = 2.0 * gamma(terms.len().saturating_sub(1)) * finite * (1.0 + 1e-9);
                let diff = (f64::from(seq) - f64::from(lanes)).abs();
                prop_assert!(diff <= bound, "difference {} over bound {}: {}", diff, bound, what());
                long |= terms.len() >= 31 && seq != lanes;
            }
            long_sums.set(long_sums.get() + u32::from(long));
            Ok(())
        },
    );
    let cases = super::cases();
    assert!(
        long_sums.get() * 16 >= cases,
        "only {} cases reordered a long sum",
        long_sums.get()
    );
}
