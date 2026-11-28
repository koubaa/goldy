//! Randomized checks of the rewrite laws against the reference interpreter.
//!
//! Each property draws random regions and parcel contents, applies a rewrite, and
//! compares [`Region::evaluate`] before and after. Rewrites labelled
//! [`Exactness::Exact`] must agree bit for bit; reassociating reductions and real-number
//! identities must stay inside the error bounds stated in `tolerance.rs`.
//!
//! `GOLDY_FUSION_PROPTEST_CASES` sets the number of cases per property and
//! `GOLDY_FUSION_PROPTEST_SEED` the seed (a number, or `random`). A failure prints the
//! seed and the shrunk input, so the run can be repeated exactly.

mod build;
mod compose;
mod gen;
mod laws;
mod tolerance;

use proptest::strategy::Strategy;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestError, TestRng, TestRunner};
use std::fmt::Debug;

/// Cases per property when `GOLDY_FUSION_PROPTEST_CASES` is unset.
const DEFAULT_CASES: u32 = 256;
/// Seed when `GOLDY_FUSION_PROPTEST_SEED` is unset, so CI runs are repeatable.
const DEFAULT_SEED: u64 = 0x601d_f05e_5eed_0001;

pub(super) fn cases() -> u32 {
    std::env::var("GOLDY_FUSION_PROPTEST_CASES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_CASES)
}

fn seed() -> u64 {
    match std::env::var("GOLDY_FUSION_PROPTEST_SEED")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        None | Some("") => DEFAULT_SEED,
        Some("random") => {
            use std::hash::{BuildHasher, Hasher};
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u128(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos()),
            );
            h.finish()
        }
        Some(v) => v
            .strip_prefix("0x")
            .map_or_else(|| v.parse(), |hex| u64::from_str_radix(hex, 16))
            .unwrap_or_else(|_| panic!("GOLDY_FUSION_PROPTEST_SEED={v} is not a number or `random`")),
    }
}

/// FNV-1a, so each property draws its own stream from one seed.
fn stream(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Runs `test` on `cases()` values of `strategy`, shrinking any failure, and panics
/// with the seed that reproduces it.
pub(super) fn check<S>(name: &str, strategy: S, test: impl Fn(S::Value) -> Result<(), TestCaseError>)
where
    S: Strategy,
    S::Value: Debug,
{
    let (seed, cases) = (seed(), cases());
    let mut key = [0u8; 32];
    key[..8].copy_from_slice(&seed.to_le_bytes());
    key[8..16].copy_from_slice(&stream(name).to_le_bytes());
    let config = Config {
        cases,
        failure_persistence: None,
        rng_algorithm: RngAlgorithm::ChaCha,
        max_shrink_iters: 2048,
        ..Config::default()
    };
    let mut runner = TestRunner::new_with_rng(config, TestRng::from_seed(RngAlgorithm::ChaCha, &key));
    match runner.run(&strategy, test) {
        Ok(()) => {}
        Err(TestError::Fail(reason, value)) => panic!(
            "property `{name}` failed; rerun with GOLDY_FUSION_PROPTEST_SEED={seed:#x} \
             GOLDY_FUSION_PROPTEST_CASES={cases}\n{reason}\nshrunk input: {value:#?}"
        ),
        Err(TestError::Abort(reason)) => {
            panic!("property `{name}` aborted (GOLDY_FUSION_PROPTEST_SEED={seed:#x}): {reason}")
        }
    }
}
