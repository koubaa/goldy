//! Exact rewrites: every parcel bit-identical under the reference interpreter.

use super::build::{build, Built};
use super::check;
use super::gen::{region, RegionSpec};
use crate::algebra::*;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::collections::BTreeMap;

/// Parcel contents: a seed, how often an element is a special value, and `pos`.
#[derive(Debug, Clone)]
pub(super) struct Data {
    pub seed: u64,
    /// One element in 16, 8 or 4 is special; none at 0.
    pub specials: u8,
    pub pos: u8,
}

pub(super) fn data() -> impl Strategy<Value = Data> {
    (any::<u64>(), 0u8..4, any::<u8>()).prop_map(|(seed, specials, pos)| Data { seed, specials, pos })
}

const SPECIALS: [f32; 10] = [
    0.0,
    -0.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    f32::MIN_POSITIVE,
    -1.0e-40,
    f32::MAX,
    -1.0e30,
    1.0,
];

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Random contents for parcels of these lengths.
pub(super) fn parcels(lengths: &[usize], data: &Data) -> BTreeMap<ParcelId, Vec<f32>> {
    let mut state = data.seed;
    let mut element = || {
        let r = splitmix(&mut state);
        if data.specials > 0 && r.is_multiple_of(16 >> (data.specials - 1)) {
            SPECIALS[(r >> 8) as usize % SPECIALS.len()]
        } else {
            (r >> 40) as f32 / (1u64 << 22) as f32 - 2.0
        }
    };
    lengths
        .iter()
        .enumerate()
        .map(|(p, &len)| (ParcelId(p as u32), (0..len).map(|_| element()).collect()))
        .collect()
}

pub(super) fn env(built: &Built, data: &Data) -> Environment {
    let mut env = Environment::new().with_index_param(built.pos, i64::from(data.pos) % built.rows);
    env.scalars.extend(built.scalars.iter().copied());
    env.parcels = parcels(&built.parcels, data);
    env
}

/// Every parcel's bits after evaluating `region` on `env`.
pub(super) fn eval(region: &Region, env: &Environment) -> Result<Vec<Vec<u32>>, TestCaseError> {
    let mut env = env.clone();
    region
        .evaluate(&mut env)
        .map_err(|e| TestCaseError::fail(format!("evaluate: {e}\n{region}")))?;
    Ok(env
        .parcels
        .values()
        .map(|d| d.iter().map(|x| x.to_bits()).collect())
        .collect())
}

/// Requires `after` to be well formed and to store what `before` stores, bit for bit.
pub(super) fn exact(what: &str, before: &Region, after: &Region, env: &Environment) -> Result<(), TestCaseError> {
    after
        .validate()
        .map_err(|e| TestCaseError::fail(format!("{what}: {e}\nbefore:\n{before}after:\n{after}")))?;
    let (want, got) = (eval(before, env)?, eval(after, env)?);
    for (p, (w, g)) in want.iter().zip(&got).enumerate() {
        if let Some(e) = w.iter().zip(g).position(|(a, b)| a != b) {
            return Err(TestCaseError::fail(format!(
                "{what}: parcel {p} element {e}: {:?} became {:?}\nbefore:\n{before}after:\n{after}",
                f32::from_bits(w[e]),
                f32::from_bits(g[e]),
            )));
        }
    }
    Ok(())
}

pub(super) fn case() -> impl Strategy<Value = (RegionSpec, Data)> {
    (region(), data())
}

/// The built region, which must validate and evaluate.
fn setup(spec: &RegionSpec, data: &Data) -> Result<(Built, Environment), TestCaseError> {
    let built = build(spec);
    built
        .region
        .validate()
        .map_err(|e| TestCaseError::fail(format!("generated region is ill formed: {e}\n{}", built.region)))?;
    let env = env(&built, data);
    eval(&built.region, &env)?;
    Ok((built, env))
}

fn defined(region: &Region) -> Vec<ValueId> {
    region
        .values()
        .filter(|(_, v)| v.definition.is_some())
        .map(|(id, _)| id)
        .collect()
}

#[test]
fn substitution_is_exact() {
    check("substitution_is_exact", case(), |(spec, data)| {
        let (built, env) = setup(&spec, &data)?;
        for id in defined(&built.region) {
            let mut r = built.region.clone();
            let readers = r.readers(id);
            prop_assert_eq!(r.substitute(id), Ok(readers));
            prop_assert_eq!(r.readers(id), 0);
            exact(&format!("substitute {id:?}"), &built.region, &r, &env)?;
        }
        Ok(())
    });
}

#[test]
fn eliminating_dead_temporaries_is_exact() {
    check("eliminating_dead_temporaries_is_exact", case(), |(spec, data)| {
        let (built, env) = setup(&spec, &data)?;
        let mut r = built.region.clone();
        for id in defined(&r) {
            r.substitute(id).unwrap();
        }
        let substituted = r.clone();
        for id in r.eliminate_dead() {
            let value = substituted.value(id).unwrap();
            prop_assert_eq!(value.role, Role::Temporary);
            prop_assert_eq!(substituted.readers(id), 0);
        }
        exact("eliminate_dead", &built.region, &r, &env)
    });
}

#[test]
fn inlining_temporaries_is_exact() {
    check("inlining_temporaries_is_exact", case(), |(spec, data)| {
        let (built, env) = setup(&spec, &data)?;
        let mut r = built.region.clone();
        r.inline_temporaries();
        prop_assert!(r.values().all(|(_, v)| v.role != Role::Temporary));
        exact("inline_temporaries", &built.region, &r, &env)
    });
}

#[test]
fn hoisting_selects_is_exact() {
    check("hoisting_selects_is_exact", case(), |(spec, data)| {
        let (built, env) = setup(&spec, &data)?;
        prop_assert_eq!(Law::HoistSelect.exactness(), Exactness::Exact);
        let mut r = built.region.clone();
        r.inline_temporaries();
        for id in defined(&r) {
            r.apply(id, Law::HoistSelect).unwrap();
        }
        exact("HoistSelect", &built.region, &r, &env)
    });
}

#[test]
fn rounding_results_is_exact() {
    check("rounding_results_is_exact", case(), |(spec, data)| {
        let (built, env) = setup(&spec, &data)?;
        let mut r = built.region.clone();
        r.round_results();
        exact("round_results", &built.region, &r, &env)
    });
}

/// One rewrite, naming a value by its position among the defined ones.
#[derive(Debug, Clone)]
enum Step {
    Substitute(u8),
    Hoist(u8),
    EliminateDead,
    RoundResults,
    InlineTemporaries,
}

fn steps() -> impl Strategy<Value = Vec<Step>> {
    let step = prop_oneof![
        3 => any::<u8>().prop_map(Step::Substitute),
        2 => any::<u8>().prop_map(Step::Hoist),
        1 => Just(Step::EliminateDead),
        1 => Just(Step::RoundResults),
        1 => Just(Step::InlineTemporaries),
    ];
    prop::collection::vec(step, 1..8)
}

/// The most selects a sequence hoists in one value. Hoisting splits every operation
/// over each select it reads, so a body with `n` selects can grow to `2^n` branches,
/// and sequences that inline and substitute repeatedly reach dozens.
const HOISTED_SELECTS: usize = 10;

fn selects(term: &Term) -> usize {
    match term {
        Term::Unary { arg, .. } => selects(arg),
        Term::Binary { lhs, rhs, .. } => selects(lhs) + selects(rhs),
        Term::Select { then, otherwise, .. } => 1 + selects(then) + selects(otherwise),
        Term::Reduce { body, .. } => selects(body),
        Term::Lit(_) | Term::Scalar(_) | Term::IndexValue(_) | Term::Read { .. } => 0,
    }
}

#[test]
fn rewrite_sequences_are_exact() {
    check(
        "rewrite_sequences_are_exact",
        (case(), steps()),
        |((spec, data), steps)| {
            let (built, env) = setup(&spec, &data)?;
            let mut r = built.region.clone();
            for (n, step) in steps.iter().enumerate() {
                let ids = defined(&r);
                let pick = |k: u8| ids[k as usize % ids.len()];
                match *step {
                    Step::Substitute(k) => drop(r.substitute(pick(k)).unwrap()),
                    Step::Hoist(k) => {
                        let body = &r.value(pick(k)).unwrap().definition.as_ref().unwrap().body;
                        if selects(body) <= HOISTED_SELECTS {
                            r.apply(pick(k), Law::HoistSelect).unwrap();
                        }
                    }
                    Step::EliminateDead => drop(r.eliminate_dead()),
                    Step::RoundResults => drop(r.round_results()),
                    Step::InlineTemporaries => drop(r.inline_temporaries()),
                }
                exact(&format!("step {n} of {steps:?}"), &built.region, &r, &env)?;
            }
            Ok(())
        },
    );
}
