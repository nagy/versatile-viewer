// Pixel and coordinate math lives in f32 (window and source units) and
// indices in usize and u32.
// The casts between them belong to that boundary.
// Every value here (window pixels, texture dimensions) stays far below
// the f32 exact-integer range.
// The pedantic cast lints are therefore noise.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

//! The two views of versatile-viewer, and the viewer that drives them.
//!
//! [`grid`] lists a directory as cells of thumbnails, the private `view` holds the image
//! view: what it shows, how it frames it, the patch that refines a settled
//! zoom, and the region selection.
//! [`viewer`] is the one value a host builds on its own device: it holds the
//! pipeline, the views, the loaders and the clock, so a host owns the window
//! and the viewer owns the picture.
//! [`loader`] streams one plane of a source off the main thread, [`input`]
//! holds the held keys, the frame edges and the pointer of one frame,
//! [`push`] is the seam a caller outside the process draws through,
//! [`pane`] names the X11 window a host hands over with `--wid`, and
//! [`screen`] reads whether the window is on screen at all.
//!
//! The module `view` stays private to this crate: [`viewer`] drives it, and no
//! caller names a `ViewState` of its own.

pub mod blurbg;
/// The test-only fixtures that more than one module of this crate reads.
#[cfg(test)]
pub(crate) mod fixtures;
pub mod grid;
pub mod input;
pub mod loader;
pub mod pane;
pub mod push;
pub mod screen;
pub(crate) mod view;
pub mod viewer;
pub mod zoomkeys;

// The layers below, named through this crate as well, so one `crate::dim` path
// serves a module of this crate and a caller of it.
pub use vv_cache as cache;
pub use vv_core::{
    DIM_LEVEL, DIM_TINT, DIM_VEIL, SHIFT_SPEED_MULTIPLIER, TAP_SLACK, dim, draw, keyrepeat, region,
    region_sel, rotate, scene, theme, tween,
};
pub use vv_gpu::{display, render, texture};
pub use vv_pixels::{
    DecodedImage, cap_texture_side, downscale_rgba, downscale_rgba_ref, error, placeholder,
    resample_rgba,
};
pub use vv_source::{
    book, convert, dot, fb_to_rgba, measure_vector, pdf, scene_file, sign, surface, svg,
};

/// The milliseconds between `start` and now, the value every timing event of
/// this crate carries under the field `ms`.
///
/// One spelling, so a filter reads one unit and a report adds no conversion.
/// The workers of this crate measure their own work, which is the number a slow
/// frame report cannot answer: a decode that took 40 ms names the worker and
/// not the frame that drained it late.
pub(crate) fn ms_since(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
