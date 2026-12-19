//! The display-list pass of the GPU layer.
//!
//! [`DisplayPass`] owns the whole path from a display list to the window: the
//! `vello` renderer, the worker or in-place encoder, the encode queue, the
//! device-limit and worker-loss fallbacks, and the composite draw. The caller hands
//! it a [`Request`] once per frame and paints its raster fallback when it answers
//! `false`.
//!
//! `scene` holds the encode and paint engine, and `pass` the coordination that
//! both the worker and the in-place adapter share.

mod pass;
mod scene;

pub use pass::DisplayPass;
pub use scene::{Fallback, Request, SceneError, ahead_band, band_for, to_window};
