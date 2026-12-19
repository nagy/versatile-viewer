//! The callback async workers call when their result is ready.
//!
//! A worker runs outside the frame loop, so the host may be asleep waiting for
//! input when a decode, an upload or a display-list encode lands. The host
//! installs one [`Wake`] on the viewer; every worker keeps a clone of the same
//! handle and calls [`Wake::wake`] after sending its answer, which asks the
//! event loop for one frame.
//!
//! A host with no event loop, such as a test or an offscreen painter, leaves
//! the callback unset: [`Wake::wake`] is then a no-op.

use std::{
    fmt,
    sync::{Arc, OnceLock},
};

type Callback = Box<dyn Fn() + Send + Sync>;

/// One shared wake callback, cloneable into every worker.
#[derive(Clone, Default)]
pub struct Wake {
    callback: Arc<OnceLock<Callback>>,
}

impl Wake {
    /// Build a wake that calls `callback` on every [`Self::wake`].
    #[must_use]
    pub fn new(callback: impl Fn() + Send + Sync + 'static) -> Self {
        let wake = Self::default();
        wake.set(callback);
        wake
    }

    /// Install the callback, once per shared handle.
    ///
    /// A second call leaves the first callback in place, because the workers
    /// that already cloned the handle must keep pushing to the same loop.
    pub fn set(&self, callback: impl Fn() + Send + Sync + 'static) {
        let _ = self.callback.set(Box::new(callback));
    }

    /// Ask the host for a frame.
    pub fn wake(&self) {
        if let Some(callback) = self.callback.get() {
            callback();
        }
    }
}

impl fmt::Debug for Wake {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wake")
            .field("set", &self.callback.get().is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    #[test]
    fn every_clone_calls_the_one_callback() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let wake = Wake::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        let clone = wake.clone();
        wake.wake();
        clone.wake();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_second_callback_leaves_the_first() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let wake = Wake::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        let other = Arc::new(AtomicUsize::new(0));
        let other_counter = Arc::clone(&other);
        wake.set(move || {
            other_counter.fetch_add(1, Ordering::Relaxed);
        });
        wake.wake();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(other.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_wake_without_a_callback_is_a_no_op() {
        Wake::default().wake();
    }
}
