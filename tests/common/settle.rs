//! Reaching a scheme's steady state by submitting back to back.
//!
//! Submits never wait for background compiles, so a scheme reaches its steady state after
//! a number of submits that depends on how fast they run. These loops submit until
//! [`Scheme::compiles_pending`] is `false`, without sleeping.

use goldy::Scheme;
use std::time::{Duration, Instant};

/// Turns a compile that never lands into a failure instead of a hang.
const LIMIT: Duration = Duration::from_secs(300);

/// Paces a loop of back-to-back submits: at least `min` of them, then until nothing is
/// pending.
#[allow(dead_code)]
pub struct Frames {
    min: u32,
    done: u32,
    deadline: Instant,
}

#[allow(dead_code)]
impl Frames {
    pub fn at_least(min: u32) -> Self {
        Self {
            min,
            done: 0,
            deadline: Instant::now() + LIMIT,
        }
    }

    /// The next frame's number from 1, or `None` once `min` frames are done and nothing
    /// is `pending`.
    pub fn next(&mut self, pending: bool) -> Option<u32> {
        if self.done >= self.min && !pending {
            return None;
        }
        assert!(Instant::now() < self.deadline, "background compiles never settled");
        self.done += 1;
        Some(self.done)
    }
}

/// Submit `scheme` at least `min` times, then until nothing is pending; returns how many
/// submits that took.
#[allow(dead_code)]
pub fn settle(scheme: &mut Scheme, min: u32) -> u32 {
    let mut frames = Frames::at_least(min);
    while frames.next(scheme.compiles_pending()).is_some() {
        drop(scheme.submit().expect("submit"));
    }
    frames.done
}
