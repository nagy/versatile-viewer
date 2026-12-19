//! Hold-driven velocity ramps for continuous motion (pan and zoom).
//!
//! A key press is an edge and a held key is a state, so this module reacts to
//! the state only and ignores every press event, the auto-repeat rate with it.
//! Stepping a continuous motion on that rate makes it pulse ([`crate::keyrepeat`]
//! does this for the discrete moves), so a held key becomes a cruise velocity
//! instead: it ramps in when the key goes down, holds at cruise while the key
//! stays down, and ramps out when the key releases.
//!
//! The ramp is linear, because a curved ramp holds the speed near zero too long
//! and then jumps, which reads as a step. The caller multiplies its cruise speed
//! by the weight, and opposite keys get one [`Ramp`] each, so reversing
//! direction eases out of the old motion and into the new one.

use std::time::Duration;

/// One linear velocity ramp for one held key, fed once per frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct Ramp {
    /// Progress toward the cruise speed, 0.0 to 1.0.
    level: f32,
}

impl Ramp {
    /// Whether the ramp carries any speed left, whether it is still easing in
    /// or out.
    #[must_use]
    pub fn is_active(self) -> bool {
        self.level > 0.0
    }

    /// Advance one frame and return this frame's speed weight, 0.0 to 1.0.
    ///
    /// `dt` is the frame time in seconds and `ramp` the time a full ease-in or
    /// ease-out takes. The weight is the progress itself, so the speed changes
    /// at an even rate in and out. The function starts from the level of the
    /// last frame, so a release halfway into the ramp-out continues from there.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use vv_core::tween::Ramp;
    /// let mut r = Ramp::default();
    /// let ramp = Duration::from_millis(200);
    /// // The first frame of a fresh press barely moves.
    /// assert!(r.tick(true, 0.02, ramp) < 0.11);
    /// // Half the ramp time puts the weight at a half.
    /// assert!((r.tick(true, 0.08, ramp) - 0.5).abs() < 1e-6);
    /// // The hold reaches full speed and stays there.
    /// assert!((r.tick(true, 0.4, ramp) - 1.0).abs() < 1e-6);
    /// assert!((r.tick(true, 0.1, ramp) - 1.0).abs() < 1e-6);
    /// // The release eases out over the same ramp time.
    /// assert!((r.tick(false, 0.1, ramp) - 0.5).abs() < 1e-6);
    /// assert!(r.tick(false, 0.2, ramp) < 1e-6);
    #[must_use]
    pub fn tick(&mut self, held: bool, dt: f32, ramp: Duration) -> f32 {
        let span = ramp.as_secs_f32();
        let step = if span > 0.0 { dt.max(0.0) / span } else { 1.0 };
        self.level = if held {
            (self.level + step).min(1.0)
        } else {
            (self.level - step).max(0.0)
        };
        self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramp_eases_in_and_out() {
        let mut r = Ramp::default();
        let ramp = Duration::from_millis(200);
        let w1 = r.tick(true, 0.05, ramp);
        let w2 = r.tick(true, 0.05, ramp);
        let w3 = r.tick(true, 0.05, ramp);
        assert!((w1 - 0.25).abs() < 1e-6);
        assert!((w2 - 0.5).abs() < 1e-6);
        assert!((w3 - 0.75).abs() < 1e-6);
        assert!((r.tick(true, 0.05, ramp) - 1.0).abs() < 1e-6);
        assert!((r.tick(true, 5.0, ramp) - 1.0).abs() < 1e-6);
        assert!((r.tick(false, 0.1, ramp) - 0.5).abs() < 1e-6);
        assert!(r.tick(false, 5.0, ramp) <= 0.0);
    }

    #[test]
    fn ramp_reverses_from_the_current_level() {
        let mut r = Ramp::default();
        let ramp = Duration::from_millis(200);
        assert!((r.tick(true, 0.1, ramp) - 0.5).abs() < 1e-6);
        assert!((r.tick(false, 0.025, ramp) - 0.375).abs() < 1e-6);
    }

    #[test]
    fn zero_ramp_is_a_switch() {
        let mut r = Ramp::default();
        let ramp = Duration::ZERO;
        assert!((r.tick(true, 0.016, ramp) - 1.0).abs() < 1e-6);
        assert!(r.tick(false, 0.016, ramp) <= 0.0);
    }

    #[test]
    fn idle_ramp_stays_at_rest() {
        let mut r = Ramp::default();
        let ramp = Duration::from_millis(180);
        assert!(r.tick(false, 0.016, ramp) <= 0.0);
        assert!(r.tick(false, 0.016, ramp) <= 0.0);
        assert!(!r.is_active());
    }

    #[test]
    fn a_ramp_stays_active_until_it_eases_out() {
        let mut r = Ramp::default();
        let ramp = Duration::from_millis(200);
        assert!(r.tick(true, 0.05, ramp) > 0.0);
        assert!(r.is_active());
        assert!(r.tick(false, 0.025, ramp) > 0.0);
        assert!(r.is_active());
        assert!(r.tick(false, 0.2, ramp) <= 0.0);
        assert!(!r.is_active());
    }

    #[test]
    fn ramp_is_frame_rate_independent() {
        let ramp = Duration::from_millis(200);
        let mut slow = Ramp::default();
        for _ in 0..20 {
            let _ = slow.tick(true, 0.01, ramp);
        }
        let mut fast = Ramp::default();
        for _ in 0..40 {
            let _ = fast.tick(true, 0.005, ramp);
        }
        assert!((slow.tick(true, 0.0, ramp) - fast.tick(true, 0.0, ramp)).abs() < 1e-6);
    }

    proptest::proptest! {
        #[test]
        fn ramp_stays_in_range(
            held in proptest::collection::vec(proptest::bool::ANY, 1..40),
            dt in 0.0f32..0.2,
            span_ms in 0u32..1000,
        ) {
            let ramp = Duration::from_millis(u64::from(span_ms));
            let mut r = Ramp::default();
            for &down in &held {
                let w = r.tick(down, dt, ramp);
                proptest::prop_assert!((0.0..=1.0).contains(&w), "weight {w}");
            }
        }

        #[test]
        fn ramp_with_zero_span_is_a_switch(dt in 0.0f32..0.5) {
            let ramp = Duration::ZERO;
            let mut r = Ramp::default();
            proptest::prop_assert!((r.tick(true, dt, ramp) - 1.0).abs() < 1e-6);
            proptest::prop_assert!(r.tick(false, dt, ramp) < 1e-6);
        }
    }
}
