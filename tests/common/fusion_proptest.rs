//! A proptest runner for GPU fusion trials: reproducible from a printed seed, with a
//! case count `GOLDY_FUSION_PROPTEST_CASES` overrides.

#![allow(dead_code)]

use proptest::strategy::Strategy;
use proptest::test_runner::{Config, RngAlgorithm, TestCaseError, TestError, TestRng, TestRunner};

pub fn cases(default: u32) -> u32 {
    std::env::var("GOLDY_FUSION_PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

pub fn seed() -> u64 {
    match std::env::var("GOLDY_FUSION_PROPTEST_SEED").ok().as_deref() {
        None | Some("") => 0x601d_f05e_5eed_0002,
        Some("random") => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64),
        Some(v) => v
            .strip_prefix("0x")
            .map_or_else(|| v.parse().ok(), |h| u64::from_str_radix(h, 16).ok())
            .expect("GOLDY_FUSION_PROPTEST_SEED is a decimal or 0x hex seed, or `random`"),
    }
}

/// Run `test` over `cases` values of `strategy` from a seed derived from `name`.
pub fn check<S: Strategy>(
    name: &str,
    default_cases: u32,
    strategy: S,
    test: impl Fn(S::Value) -> Result<(), TestCaseError>,
) -> anyhow::Result<()>
where
    S::Value: std::fmt::Debug,
{
    let (seed, cases) = (seed(), cases(default_cases));
    let stream = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut key = [0u8; 32];
    key[..8].copy_from_slice(&seed.to_le_bytes());
    key[8..16].copy_from_slice(&stream.to_le_bytes());
    let config = Config {
        cases,
        failure_persistence: None,
        rng_algorithm: RngAlgorithm::ChaCha,
        max_shrink_iters: 64,
        ..Config::default()
    };
    let mut runner = TestRunner::new_with_rng(config, TestRng::from_seed(RngAlgorithm::ChaCha, &key));
    match runner.run(&strategy, test) {
        Ok(()) => Ok(()),
        Err(TestError::Fail(reason, value)) => anyhow::bail!(
            "`{name}` failed; rerun with GOLDY_FUSION_PROPTEST_SEED={seed:#x} GOLDY_FUSION_PROPTEST_CASES={cases}\n\
             {reason}\nshrunk input: {value:#?}"
        ),
        Err(TestError::Abort(reason)) => anyhow::bail!("`{name}` aborted: {reason}"),
    }
}

pub fn fail(what: impl std::fmt::Display) -> TestCaseError {
    TestCaseError::fail(what.to_string())
}
