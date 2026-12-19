//! The shared camera: what part of a plane a window shows.
//!
//! A camera holds a center and a scale in [`f64`].
//! The center is in surface units, the scale is output pixels per surface unit.
//! The camera never holds a window size, so a resize changes the visible region
//! and not the camera.
//!
//! Interaction is a target plus an ease.
//! [`Camera::ease`] moves the live values toward the targets with the same
//! exponential curve the image view uses (~95% of the distance in 150 ms).
//! A caller that wants no animation sets the target and calls [`Camera::snap`]
//! instead.
//!
//! The `PMTiles` map is the camera's first user: its center is in world-zero units
//! and its scale is `2^(zoom + 1)` in `MapLibre` zoom units.
//! The image view keeps its own mapping ([`crate::region::Frame`]), because it
//! fits, pans and turns one plane in the window's `f32` units and needs no
//! origin past that range.
//!
//! # Examples
//!
//! ```
//! use vv_core::{
//!     camera::{Camera, Fit},
//!     dim::PlaneSize,
//! };
//!
//! let plane = PlaneSize::new(200.0, 100.0);
//! // A 400x300 window fits the plane twice over on both axes.
//! assert!((Camera::fit_scale(Fit::All, plane, 400.0, 300.0) - 2.0).abs() < 1e-9);
//! let mut camera = Camera::new(plane, 1.0);
//! camera.fit(Fit::All, plane, 400.0, 300.0);
//! let mapping = camera.mapping_at(400.0, 300.0, camera.scale);
//! assert_eq!(
//!     mapping.to_screen(vv_core::dim::PlanePoint::new(100.0, 50.0)),
//!     (200.0, 150.0)
//! );
//! ```

use crate::dim::{PlanePoint, PlaneSize};

/// The exponential time constant of the ease, in seconds.
///
/// The value matches the image view's zoom and pan feel, so a glide reads the
/// same in both views.
pub const EASE_TAU: f64 = 0.05;

/// How close a live value must be to its target before the ease snaps.
///
/// The residual is invisible on screen: a quarter of an output pixel for a
/// center, and a thousandth of the scale.
const CENTER_SLACK_PX: f64 = 0.25;
/// The share of the scale within which the ease snaps.
const SCALE_SLACK: f64 = 0.001;

/// The smallest and largest useful scale.
///
/// The bounds stop a runaway zoom from an extreme window size.
pub const MIN_SCALE: f64 = 0.000_1;
/// The largest useful scale, in output pixels per surface unit.
///
/// This allows map zoom 29 at the `2^(zoom + 1)` camera scale.
pub const MAX_SCALE: f64 = 1_073_741_824.0;

/// What part of a plane a window shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// The center, in surface units.
    pub center: (f64, f64),
    /// The live scale, in output pixels per surface unit.
    pub scale: f64,
    /// The scale the ease moves toward.
    pub target_scale: f64,
    /// The center the ease moves toward.
    pub target_center: (f64, f64),
}

/// Which fit a camera applies to a plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Scale down to the window, centered.
    ///
    /// The camera never upscales a small plane here.
    Down,
    /// Fit all sides, centered.
    All,
    /// Fit the window width.
    Width,
    /// Fit the window height.
    Height,
    /// Cover the window, so the larger ratio wins and the other axis
    /// overflows.
    Fill,
}

impl Camera {
    /// A camera centered on a plane of `bounds` at `scale`.
    #[must_use]
    pub fn new(bounds: PlaneSize, scale: f64) -> Self {
        let scale = scale.clamp(MIN_SCALE, MAX_SCALE);
        let center = (bounds.width / 2.0, bounds.height / 2.0);
        Self {
            center,
            scale,
            target_scale: scale,
            target_center: center,
        }
    }

    /// The scale that makes `bounds` fit a window per `fit`.
    #[must_use]
    pub fn fit_scale(fit: Fit, bounds: PlaneSize, win_w: f64, win_h: f64) -> f64 {
        let (w, h) = (bounds.width.max(1e-9), bounds.height.max(1e-9));
        let fit_all = (win_w / w).min(win_h / h);
        let scale = match fit {
            Fit::Down => fit_all.min(1.0),
            Fit::All => fit_all,
            Fit::Width => win_w / w,
            Fit::Height => win_h / h,
            Fit::Fill => (win_w / w).max(win_h / h),
        };
        scale.clamp(MIN_SCALE, MAX_SCALE)
    }

    /// Point the camera at a plane with `fit`, without an animation.
    pub fn fit(&mut self, fit: Fit, bounds: PlaneSize, win_w: f64, win_h: f64) {
        let scale = Self::fit_scale(fit, bounds, win_w, win_h);
        self.center = (bounds.width / 2.0, bounds.height / 2.0);
        self.target_center = self.center;
        self.scale = scale;
        self.target_scale = scale;
    }

    /// The window mapping at `scale`, which may differ from the live scale
    /// while a zoom animation runs.
    ///
    /// The mapping is the one conversion pair of a camera draw, so no draw path
    /// re-derives the transform from loose numbers.
    #[must_use]
    pub const fn mapping_at(&self, win_w: f64, win_h: f64, scale: f64) -> Mapping {
        Mapping {
            center: self.center,
            scale,
            win: (win_w, win_h),
        }
    }

    /// Move the surface point `point` onto the window point `anchor`, keeping
    /// the scale.
    ///
    /// `anchor` is a window point relative to the window center.
    pub fn anchor_to(&mut self, point: (f64, f64), anchor: (f64, f64)) {
        self.center = (
            point.0 - anchor.0 / self.scale,
            point.1 - anchor.1 / self.scale,
        );
        self.target_center = self.center;
    }

    /// Shift the camera by a pan delta, in output pixels.
    pub fn pan_by(&mut self, dx: f64, dy: f64) {
        self.target_center.0 -= dx / self.target_scale;
        self.target_center.1 -= dy / self.target_scale;
    }

    /// Shift the camera at once, with no ease.
    pub fn pan_by_now(&mut self, dx: f64, dy: f64) {
        self.center.0 -= dx / self.scale;
        self.center.1 -= dy / self.scale;
        self.target_center = self.center;
    }

    /// Ease toward `scale`, anchored at the surface point under `anchor`.
    ///
    /// `anchor` is a window point relative to the window center.
    pub fn zoom_to(&mut self, scale: f64, anchor: (f64, f64)) {
        let scale = scale.clamp(MIN_SCALE, MAX_SCALE);
        // Hold the anchored surface point still across the target scale.
        let point = (
            self.center.0 + anchor.0 / self.scale,
            self.center.1 + anchor.1 / self.scale,
        );
        self.target_scale = scale;
        self.target_center = (point.0 - anchor.0 / scale, point.1 - anchor.1 / scale);
    }

    /// Keep the visible region inside `bounds` where the plane is smaller than
    /// the window, and its edges inside the plane where it is larger.
    ///
    /// A plane larger than the window pans freely within its own edges.
    pub fn clamp(&mut self, bounds: PlaneSize, win_w: f64, win_h: f64) {
        let (half_w, half_h) = (win_w / (2.0 * self.scale), win_h / (2.0 * self.scale));
        clamp_axis(&mut self.center.0, half_w, bounds.width);
        clamp_axis(&mut self.center.1, half_h, bounds.height);
        let (target_w, target_h) = (
            win_w / (2.0 * self.target_scale),
            win_h / (2.0 * self.target_scale),
        );
        clamp_axis(&mut self.target_center.0, target_w, bounds.width);
        clamp_axis(&mut self.target_center.1, target_h, bounds.height);
    }

    /// Advance the ease by `frame_time` seconds.
    ///
    /// The function is a no-op once both targets are reached.
    pub fn ease(&mut self, frame_time: f64) {
        let alpha = 1.0 - (-frame_time / EASE_TAU).exp();
        self.scale += (self.target_scale - self.scale) * alpha;
        self.center.0 += (self.target_center.0 - self.center.0) * alpha;
        self.center.1 += (self.target_center.1 - self.center.1) * alpha;
        self.settle();
    }

    /// Snap the live values onto their targets.
    pub fn snap(&mut self) {
        self.scale = self.target_scale;
        self.center = self.target_center;
    }

    /// Snap when the residual is below the visible threshold.
    fn settle(&mut self) {
        if (self.target_scale - self.scale).abs() < self.target_scale * SCALE_SLACK {
            self.scale = self.target_scale;
        }
        // A sub-pixel residual is invisible and would keep the ease running.
        if (self.target_center.0 - self.center.0).abs() * self.scale < CENTER_SLACK_PX {
            self.center.0 = self.target_center.0;
        }
        if (self.target_center.1 - self.center.1).abs() * self.scale < CENTER_SLACK_PX {
            self.center.1 = self.target_center.1;
        }
    }

    /// Whether the ease has nothing left to do.
    ///
    /// The comparison is exact on purpose: the ease snaps the live value onto
    /// the target once the residual is below the visible threshold, so equality
    /// is the settled state.
    #[must_use]
    #[allow(clippy::float_cmp)]
    pub fn settled(&self) -> bool {
        self.scale == self.target_scale && self.center == self.target_center
    }
}

/// One window mapping of a camera: the center, the scale and the window.
///
/// [`Mapping::to_screen`] maps a surface point onto the window in `f64`,
/// because a deep zoom puts the center far past the `f32` exact range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mapping {
    /// The center of the view, in surface units.
    pub center: (f64, f64),
    /// Output pixels per surface unit.
    pub scale: f64,
    /// The window size, in window pixels.
    pub win: (f64, f64),
}

impl Mapping {
    /// The window position of a surface point.
    #[must_use]
    pub fn to_screen(&self, point: PlanePoint) -> (f64, f64) {
        (
            (point.x - self.center.0) * self.scale + self.win.0 / 2.0,
            (point.y - self.center.1) * self.scale + self.win.1 / 2.0,
        )
    }
}

/// Keep one axis inside `bounds` when the window half-extent is smaller than
/// the plane.
///
/// A plane larger than the window keeps its position between its own edges.
fn clamp_axis(value: &mut f64, half: f64, size: f64) {
    if size <= 2.0 * half {
        *value = size / 2.0;
    } else {
        *value = value.clamp(half, size - half);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // the asserted values are exact by construction
mod tests {
    use super::*;

    fn bounds() -> PlaneSize {
        PlaneSize::new(200.0, 100.0)
    }

    #[test]
    fn fit_scales_match_their_names() {
        // A 400x300 window around a 200x100 plane.
        let (w, h) = (400.0, 300.0);
        assert!((Camera::fit_scale(Fit::All, bounds(), w, h) - 2.0).abs() < 1e-9);
        assert!((Camera::fit_scale(Fit::Down, bounds(), w, h) - 1.0).abs() < 1e-9);
        assert!((Camera::fit_scale(Fit::Width, bounds(), w, h) - 2.0).abs() < 1e-9);
        assert!((Camera::fit_scale(Fit::Height, bounds(), w, h) - 3.0).abs() < 1e-9);
        assert!((Camera::fit_scale(Fit::Fill, bounds(), w, h) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn pan_by_now_moves_live_and_target_together() {
        let mut camera = Camera::new(bounds(), 1.0);
        camera.zoom_to(2.0, (0.0, 0.0));
        camera.scale = 1.5;
        camera.pan_by_now(30.0, -15.0);
        assert!((camera.center.0 - 80.0).abs() < 1e-9);
        assert!((camera.center.1 - 60.0).abs() < 1e-9);
        assert_eq!(camera.target_center, camera.center);
    }

    #[test]
    fn a_zoom_holds_the_anchor_still() {
        let mut camera = Camera::new(bounds(), 2.0);
        // The window corner, relative to the window center.
        let anchor = (-100.0, -50.0);
        let anchored = |center: (f64, f64), scale: f64| {
            (center.0 + anchor.0 / scale, center.1 + anchor.1 / scale)
        };
        let before = anchored(camera.center, camera.scale);
        camera.zoom_to(4.0, anchor);
        let after = anchored(camera.target_center, camera.target_scale);
        assert!((before.0 - after.0).abs() < 1e-9);
        assert!((before.1 - after.1).abs() < 1e-9);
    }

    #[test]
    fn the_clamp_centers_a_small_plane() {
        let mut camera = Camera::new(bounds(), 1.0);
        camera.center = (500.0, -500.0);
        camera.target_center = camera.center;
        camera.clamp(bounds(), 400.0, 300.0);
        assert!((camera.center.0 - 100.0).abs() < 1e-9);
        assert!((camera.center.1 - 50.0).abs() < 1e-9);
    }

    #[test]
    fn the_clamp_keeps_a_large_plane_inside_its_edges() {
        let mut camera = Camera::new(bounds(), 4.0);
        camera.center = (1000.0, -1000.0);
        camera.target_center = camera.center;
        // The window half-extent in surface units: 400 / 2 / 4 = 50 wide and
        // 300 / 2 / 4 = 37.5 tall.
        camera.clamp(bounds(), 400.0, 300.0);
        assert!((camera.center.0 - 150.0).abs() < 1e-9);
        assert!((camera.center.1 - 37.5).abs() < 1e-9);
    }

    #[test]
    fn the_ease_reaches_the_target() {
        let mut camera = Camera::new(bounds(), 1.0);
        camera.zoom_to(2.0, (0.0, 0.0));
        for _ in 0..200 {
            camera.ease(1.0 / 60.0);
        }
        assert!(camera.settled());
        assert!((camera.scale - 2.0).abs() < 1e-9);
    }

    #[test]
    fn a_mapping_round_trips_a_point() {
        let camera = Camera::new(PlaneSize::new(1000.0, 500.0), 1.0);
        let mapping = camera.mapping_at(800.0, 600.0, 2.0);
        assert_eq!(
            mapping.to_screen(PlanePoint::new(500.0, 250.0)),
            (400.0, 300.0)
        );
        assert_eq!(
            mapping.to_screen(PlanePoint::new(600.0, 250.0)),
            (600.0, 300.0)
        );
    }
}
