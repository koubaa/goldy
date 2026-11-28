//! Exact rewrites: every parcel bit-identical under the reference interpreter.

use super::build::{build, Built};
use super::check;
use super::gen::{region, RegionSpec};
use crate::algebra::*;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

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

pub(super) fn env(built: &Built, data: &Data) -> Environment {
    let mut state = data.seed;
    let mut env = Environment::new().with_index_param(built.pos, i64::from(data.pos) % built.rows);
    for &(s, v) in &built.scalars {
        env = env.with_scalar(s, v);
    }
    for (p, &len) in built.parcels.iter().enumerate() {
        let values = (0..len)
            .map(|_| {
                let r = splitmix(&mut state);
                if data.specials > 0 && r.is_multiple_of(16 >> (data.specials - 1)) {
                    SPECIALS[(r >> 8) as usize % SPECIALS.len()]
                } else {
                    (r >> 40) as f32 / (1u64 << 22) as f32 - 2.0
                }
            })
            .collect();
        env = env.with_parcel(ParcelId(p as u32), values);
    }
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
