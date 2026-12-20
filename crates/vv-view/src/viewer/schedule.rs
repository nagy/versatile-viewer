//! The host-neutral frame schedule: when the host asks for the next frame.
//!
//! One state machine holds the policy both hosts share: the idle latch, the
//! next deadline, the acquire-retry pause and the frame clock. The host passes
//! wall-clock instants and the facts it reads from its window, and applies the
//! [`NextFrame`] answer to its event loop.

use std::time::{Duration, Instant};

use wgpu::PresentMode;

/// How often a hidden or obscured window polls its map state.
///
/// A hidden window paints nothing, so no frame wakes on its own; the poll is
/// what notices a window manager returning it. Twenty reads a second cost one X
/// round trip each and keep the return of the window immediate.
pub const HIDDEN_PAUSE: Duration = Duration::from_millis(50);

/// The frame interval when the monitor names no refresh rate.
pub const FALLBACK_FRAME_INTERVAL: Duration = Duration::from_millis(16);

/// What the host should do after a frame or a wake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NextFrame {
    /// Sleep until an event or a worker wake arrives.
    Idle,
    /// Wait until the instant, then ask for a frame.
    WaitUntil(Instant),
    /// Ask for another frame at once.
    RedrawNow,
}

/// The host facts the schedule reads when it picks the next frame.
#[derive(Debug, Clone, Copy)]
pub struct Conditions {
    /// The viewer has a running ease, ramp, repeat or fade.
    pub continuous: bool,
    /// The viewer's own next timer deadline, if any.
    pub deadline: Option<Instant>,
    /// The swapchain's present mode.
    pub present: PresentMode,
    /// The window is mapped and unobscured.
    pub visible: bool,
    /// The monitor refresh interval, or `None` for the fallback.
    pub monitor_interval: Option<Duration>,
}

/// The host-independent frame schedule.
#[derive(Debug, Clone)]
pub struct Schedule {
    idle: bool,
    next_frame: Option<Instant>,
    retry: Option<Duration>,
    last_frame: Instant,
    hidden: bool,
}

impl Schedule {
    /// Start with the frame clock at `now`.
    #[must_use]
    pub fn new(now: Instant) -> Self {
        Self {
            idle: false,
            next_frame: None,
            retry: None,
            last_frame: now,
            hidden: false,
        }
    }

    /// The scheduled deadline, if a timer-driven frame is pending.
    #[must_use]
    pub fn next_frame(&self) -> Option<Instant> {
        self.next_frame
    }

    /// Ask for a frame now, as an input event or a worker wake does.
    ///
    /// A frame after an idle gap starts a fresh clock, so a newly pressed key
    /// eases from where the picture stands instead of jumping by the idle
    /// seconds. Animation ticks and timers keep the running clock.
    pub fn wake(&mut self, now: Instant) -> NextFrame {
        if self.idle {
            self.last_frame = now;
            self.idle = false;
        }
        self.next_frame = None;
        NextFrame::RedrawNow
    }

    /// Ask for another frame after `delay`, for a non-fatal acquire error.
    pub fn retry(&mut self, delay: Duration) {
        self.retry = Some(delay);
    }

    /// Begin one frame and return the seconds since the previous painted frame.
    ///
    /// A hidden frame clears pending work without moving the clock. The first
    /// visible frame after a hidden span returns zero and restarts the clock, so
    /// no ease jumps by the time nothing was drawn.
    pub fn begin_frame(&mut self, now: Instant, hidden: bool) -> Duration {
        self.idle = false;
        self.next_frame = None;
        self.retry = None;
        if hidden {
            self.hidden = true;
            return Duration::ZERO;
        }
        let elapsed = if self.hidden {
            self.hidden = false;
            Duration::ZERO
        } else {
            now.duration_since(self.last_frame)
        };
        self.last_frame = now;
        elapsed
    }

    /// Pick the next frame after one just painted.
    pub fn after_frame(&mut self, now: Instant, conditions: Conditions) -> NextFrame {
        if !conditions.visible {
            let deadline = now + HIDDEN_PAUSE;
            self.idle = false;
            self.next_frame = Some(deadline);
            return NextFrame::WaitUntil(deadline);
        }
        if let Some(delay) = self.retry.take() {
            let deadline = now + delay;
            self.idle = false;
            self.next_frame = Some(deadline);
            return NextFrame::WaitUntil(deadline);
        }
        let paced = matches!(conditions.present, PresentMode::Mailbox);
        if conditions.continuous && !paced {
            self.idle = false;
            self.next_frame = None;
            return NextFrame::RedrawNow;
        }
        let mut deadline = conditions.deadline;
        if conditions.continuous {
            let interval = conditions
                .monitor_interval
                .unwrap_or(FALLBACK_FRAME_INTERVAL);
            let tick = self.last_frame + interval;
            if tick <= now {
                self.idle = false;
                self.next_frame = None;
                return NextFrame::RedrawNow;
            }
            deadline = Some(deadline.map_or(tick, |due| due.min(tick)));
        }
        if let Some(deadline) = deadline {
            self.idle = false;
            self.next_frame = Some(deadline);
            NextFrame::WaitUntil(deadline)
        } else {
            self.idle = true;
            self.next_frame = None;
            NextFrame::Idle
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_at() -> Conditions {
        Conditions {
            continuous: false,
            deadline: None,
            present: PresentMode::Mailbox,
            visible: true,
            monitor_interval: Some(Duration::from_millis(8)),
        }
    }

    fn continuous_at(present: PresentMode) -> Conditions {
        Conditions {
            continuous: true,
            deadline: None,
            present,
            visible: true,
            monitor_interval: Some(Duration::from_millis(8)),
        }
    }

    #[test]
    fn idle_gives_no_deadline() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        assert_eq!(schedule.after_frame(now, idle_at()), NextFrame::Idle);
        assert_eq!(schedule.next_frame(), None);
    }

    #[test]
    fn wake_resets_the_clock_and_requests_a_redraw() {
        let start = Instant::now();
        let mut schedule = Schedule::new(start);
        let _ = schedule.begin_frame(start, false);
        assert_eq!(schedule.after_frame(start, idle_at()), NextFrame::Idle);

        let woke = start + Duration::from_secs(5);
        assert_eq!(schedule.wake(woke), NextFrame::RedrawNow);
        assert_eq!(schedule.next_frame(), None);
        assert_eq!(schedule.begin_frame(woke, false), Duration::ZERO);
    }

    #[test]
    fn a_worker_wake_after_idle_requests_one_frame() {
        let start = Instant::now();
        let mut schedule = Schedule::new(start);
        let _ = schedule.begin_frame(start, false);
        assert_eq!(schedule.after_frame(start, idle_at()), NextFrame::Idle);

        let woke = start + Duration::from_secs(1);
        assert_eq!(schedule.wake(woke), NextFrame::RedrawNow);
        assert_eq!(schedule.next_frame(), None);
        assert_eq!(schedule.begin_frame(woke, false), Duration::ZERO);
        assert_eq!(schedule.after_frame(woke, idle_at()), NextFrame::Idle);
    }

    #[test]
    fn mailbox_continuous_waits_until_the_monitor_interval() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let expected = now + Duration::from_millis(8);
        assert_eq!(
            schedule.after_frame(now, continuous_at(PresentMode::Mailbox)),
            NextFrame::WaitUntil(expected)
        );
        assert_eq!(schedule.next_frame(), Some(expected));
    }

    #[test]
    fn a_slow_frame_does_not_push_the_next_tick_past_the_interval() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let expected = now + Duration::from_millis(8);
        assert_eq!(
            schedule.after_frame(
                now + Duration::from_millis(4),
                continuous_at(PresentMode::Mailbox),
            ),
            NextFrame::WaitUntil(expected)
        );
    }

    #[test]
    fn a_frame_longer_than_the_interval_redraws_at_once() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        assert_eq!(
            schedule.after_frame(
                now + Duration::from_millis(12),
                continuous_at(PresentMode::Mailbox),
            ),
            NextFrame::RedrawNow
        );
        assert_eq!(schedule.next_frame(), None);
    }

    #[test]
    fn unpaced_continuous_requests_a_redraw_now() {
        for present in [PresentMode::Fifo, PresentMode::Immediate] {
            let now = Instant::now();
            let mut schedule = Schedule::new(now);
            let _ = schedule.begin_frame(now, false);
            assert_eq!(
                schedule.after_frame(now, continuous_at(present)),
                NextFrame::RedrawNow
            );
            assert_eq!(schedule.next_frame(), None);
        }
    }

    #[test]
    fn viewer_deadline_wins_when_earlier() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let viewer = now + Duration::from_millis(2);
        let conditions = Conditions {
            deadline: Some(viewer),
            ..continuous_at(PresentMode::Mailbox)
        };
        assert_eq!(
            schedule.after_frame(now, conditions),
            NextFrame::WaitUntil(viewer)
        );
    }

    #[test]
    fn monitor_tick_wins_when_earlier_than_the_viewer_deadline() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let viewer = now + Duration::from_millis(20);
        let tick = now + Duration::from_millis(8);
        let conditions = Conditions {
            deadline: Some(viewer),
            ..continuous_at(PresentMode::Mailbox)
        };
        assert_eq!(
            schedule.after_frame(now, conditions),
            NextFrame::WaitUntil(tick)
        );
    }

    #[test]
    fn missing_monitor_uses_the_fallback_interval() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let conditions = Conditions {
            monitor_interval: None,
            ..continuous_at(PresentMode::Mailbox)
        };
        assert_eq!(
            schedule.after_frame(now, conditions),
            NextFrame::WaitUntil(now + FALLBACK_FRAME_INTERVAL)
        );
    }

    #[test]
    fn hidden_window_waits_the_hidden_pause() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, true);
        let conditions = Conditions {
            visible: false,
            ..continuous_at(PresentMode::Fifo)
        };
        assert_eq!(
            schedule.after_frame(now, conditions),
            NextFrame::WaitUntil(now + HIDDEN_PAUSE)
        );
        assert_eq!(schedule.next_frame(), Some(now + HIDDEN_PAUSE));
    }

    #[test]
    fn resize_and_acquire_retry_follow_ups_run() {
        let now = Instant::now();
        let mut schedule = Schedule::new(now);
        let _ = schedule.begin_frame(now, false);
        let resize = Conditions {
            deadline: Some(now),
            ..idle_at()
        };
        assert_eq!(schedule.after_frame(now, resize), NextFrame::WaitUntil(now));

        let _ = schedule.begin_frame(now, false);
        schedule.retry(Duration::from_millis(16));
        assert_eq!(
            schedule.after_frame(now, continuous_at(PresentMode::Fifo)),
            NextFrame::WaitUntil(now + Duration::from_millis(16))
        );
    }

    #[test]
    fn no_ease_jumps_after_an_idle_gap() {
        let start = Instant::now();
        let mut schedule = Schedule::new(start);
        let _ = schedule.begin_frame(start, false);
        assert_eq!(schedule.after_frame(start, idle_at()), NextFrame::Idle);

        let later = start + Duration::from_secs(30);
        assert_eq!(schedule.wake(later), NextFrame::RedrawNow);
        assert_eq!(schedule.begin_frame(later, false), Duration::ZERO);
    }

    #[test]
    fn no_ease_jumps_after_a_hidden_span() {
        let start = Instant::now();
        let mut schedule = Schedule::new(start);
        let _ = schedule.begin_frame(start, false);
        let hidden = start + Duration::from_secs(1);
        assert_eq!(schedule.begin_frame(hidden, true), Duration::ZERO);
        let shown = hidden + Duration::from_secs(30);
        assert_eq!(schedule.begin_frame(shown, false), Duration::ZERO);
    }
}
