//! Composition: `a.then(b)` stores what evaluating `a` and then `b` stores.

use super::build::{build, Built};
use super::check;
use super::gen::region;
use super::laws::{data, eval, exact, parcels, Data};
use crate::algebra::*;
use proptest::test_runner::TestCaseError;
use std::cell::Cell;

/// Both regions' parameters and scalars, `b`'s as `then` renumbered them.
fn bind(env: &mut Environment, built: &Built, pos: i64, params: &[IndexParam], scalars: &[ScalarParam]) {
    let param = params.first().copied().unwrap_or(built.pos);
    env.index_params.insert(param, pos % built.rows);
    for (n, &(s, v)) in built.scalars.iter().enumerate() {
        env.scalars.insert(scalars.get(n).copied().unwrap_or(s), v);
    }
}

fn sequential(a: &Built, b: &Built, data: &Data) -> Result<(Environment, Vec<Vec<u32>>), TestCaseError> {
    let lengths: Vec<usize> = (0..a.parcels.len().max(b.parcels.len()))
        .map(|p| a.parcels.get(p).max(b.parcels.get(p)).copied().unwrap_or(0))
        .collect();
    let mut entry = Environment::new();
    entry.parcels = parcels(&lengths, data);
    let pos = i64::from(data.pos);
    let mut env = entry.clone();
    bind(&mut env, a, pos, &[], &[]);
    a.region
        .evaluate(&mut env)
        .map_err(|e| TestCaseError::fail(format!("{e}")))?;
    let mut second = Environment {
        parcels: env.parcels,
        ..Environment::new()
    };
    bind(&mut second, b, pos * 7 + 3, &[], &[]);
    b.region
        .evaluate(&mut second)
        .map_err(|e| TestCaseError::fail(format!("{e}")))?;
    let bits = second
        .parcels
        .values()
        .map(|d| d.iter().map(|x| x.to_bits()).collect())
        .collect();
    Ok((entry, bits))
}

#[test]
fn composition_matches_sequential_evaluation() {
    let (composed_cases, forwarded) = (Cell::new(0u32), Cell::new(0u32));
    check(
        "composition_matches_sequential_evaluation",
        (region(), region(), data()),
        |(a, mut b, data)| {
            let a = build(&a);
            // An encoded read of what `a` stores never forwards, which
            // `an_encoded_read_of_written_storage_is_not_forwarded` covers; `b` reads
            // those parcels as f32 so the floor below measures forwarding.
            let written: Vec<ParcelId> = a
                .region
                .values()
                .filter(|(_, v)| v.role == Role::Output)
                .filter_map(|(_, v)| v.storage.as_ref().map(|s| s.parcel))
                .collect();
            let drawn = build(&b);
            for (n, input) in b.inputs.iter_mut().enumerate() {
                let name = format!("x{n}");
                let (_, read) = drawn.region.values().find(|(_, v)| v.name == name).unwrap();
                if written.contains(&read.storage.as_ref().unwrap().parcel) {
                    input.encoding = Encoding::F32;
                }
            }
            let b = build(&b);
            let (mut env, want) = sequential(&a, &b, &data)?;
            let mut composed = a.region.clone();
            let appended = match composed.then(&b.region) {
                Ok(appended) => appended,
                Err(ComposeError::Invalid(e)) => return Err(TestCaseError::fail(format!("{e}"))),
                Err(_) => return Ok(()),
            };
            composed_cases.set(composed_cases.get() + 1);
            forwarded.set(forwarded.get() + u32::from(!appended.forwards.is_empty()));
            let pos = i64::from(data.pos);
            bind(&mut env, &a, pos, &[], &[]);
            bind(&mut env, &b, pos * 7 + 3, &appended.index_params, &appended.scalars);
            let got = eval(&composed, &env)?;
            if got != want {
                return Err(TestCaseError::fail(format!(
                    "composed region differs\nfirst:\n{}second:\n{}composed:\n{composed}",
                    a.region, b.region
                )));
            }
            let mut inlined = composed.clone();
            inlined.inline_temporaries();
            exact("inline after then", &composed, &inlined, &env)
        },
    );
    let cases = super::cases();
    assert!(
        composed_cases.get() * 4 >= cases,
        "only {} of {cases} pairs composed",
        composed_cases.get()
    );
    assert!(
        forwarded.get() * 16 >= cases,
        "only {} pairs forwarded",
        forwarded.get()
    );
}
