//! The file-backed vector map view: an `f64` camera over a `PMTiles` [`Map`],
//! drawing styled vectors through the display-list pass.
//!
//! The view keeps a local coordinate box around the camera: world-zero units
//! with an origin near the camera, so path points stay small enough for
//! `vello`'s `f32` conversion at a deep zoom. The box keeps one fixed size and
//! moves its origin only when the camera leaves the precision radius, so the
//! display pass holds one plane across pans, zooms and tile loads and paints its
//! last encode while the next list is written. The requested tile range keeps
//! one tile of margin around the window, so a small pan reuses decoded tiles.
//! The scene list holds the tiles the window reaches plus a small lead, so a pan
//! enters a tile that is already painted; a missing tile falls back to a cached
//! ancestor tile until the exact one lands. A discrete zoom eases toward its
//! target with the anchored point held under the cursor, builds one list at the
//! target level and scales that list through the frame transform until it lands.
//! The scene list itself is styled and assembled on a worker, so the frame keeps
//! moving the old list while new tiles decode and the sharper one is written.
//! Geometry and labels travel as two display lists, so a map turn can rotate the
//! geometry while the label list counter-rotates its glyphs and paints after it.
//! A fixed corner credit paints in its own screen-space pass, unless
//! `VV_MAP_ATTRIBUTION=0` turns it off. `VV_MAP_LABEL_SCALE` multiplies label
//! pixel metrics on top of the window scale factor. No texture per tile exists.

use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

use vv_core::{
    camera::Camera,
    dim::{PlaneSize, SurfaceSize, WindowSize, WindowVector},
    region,
    wake::Wake,
};
use vv_source::map::{ATTRIBUTION_TEXT, Map, TileKey, screen_label};
use winit::keyboard::KeyCode;

use crate::{
    dim,
    display::{DisplayPass, Fallback, Request},
    draw::{Color, Vec2},
    input::Input,
    render::Renderer,
    scene::Primitive,
};

/// The pan speed, as a share of the window's long side per second.
const PAN_RATE: f64 = 1.8;

/// How many extra tiles around the visible ones the view preloads.
const TILE_MARGIN: i64 = 1;

/// How far past the window edge, as a share of each window axis, the visible
/// list reaches so a pan or zoom enters a tile that is already painted.
const LIST_LEAD: f64 = 0.25;

/// The largest lead into a neighbouring tile, in tile spans, so the list stays
/// inside the one-tile preload margin.
const LIST_LEAD_TILES: f64 = 0.5;

/// The side of the local coordinate plane, in world-zero units.
///
/// The frame's pan places the camera wherever it is, so the box only has to be a
/// stable plane handle for the display pass; the origin keeps it near the camera.
const LOCAL_SIZE: f64 = 1.0;

/// How much `f32` rounding a local coordinate may cost at the current scale, in
/// screen pixels, before the origin moves with the camera.
const ANCHOR_SLACK_PX: f64 = 0.25;

/// The map credit painted in the window's lower-left corner.
const CREDIT_ENV: &str = "VV_MAP_ATTRIBUTION";
const LABEL_SCALE_ENV: &str = "VV_MAP_LABEL_SCALE";
const LABEL_SCALE_DEFAULT: f64 = 1.0;
const LABEL_SCALE_RANGE: std::ops::RangeInclusive<f64> = 0.25..=8.0;
const CREDIT_SIZE_PX: f64 = 11.0;
const CREDIT_HALO_PX: f64 = 1.0;
const CREDIT_MARGIN_PX: f64 = 8.0;
const CREDIT_COLOR: Color = Color::new(35, 35, 35, 235);
const CREDIT_HALO_COLOR: Color = Color::new(255, 255, 255, 220);
const CREDIT_DARK_COLOR: Color = Color::new(0xd1, 0xb8, 0x97, 235);
const CREDIT_DARK_HALO_COLOR: Color = Color::new(0x06, 0x23, 0x29, 220);

fn map_attribution(value: Option<&str>) -> bool {
    value != Some("0")
}

fn parse_label_scale(value: Option<&str>) -> f64 {
    value
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .map_or(LABEL_SCALE_DEFAULT, |value| {
            value.clamp(*LABEL_SCALE_RANGE.start(), *LABEL_SCALE_RANGE.end())
        })
}

fn map_label_scale() -> f64 {
    parse_label_scale(std::env::var(LABEL_SCALE_ENV).ok().as_deref())
}

fn credit_label(scale_factor: f64, dark: bool) -> Option<Arc<[Primitive]>> {
    let (color, halo) = if dark {
        (CREDIT_DARK_COLOR, CREDIT_DARK_HALO_COLOR)
    } else {
        (CREDIT_COLOR, CREDIT_HALO_COLOR)
    };
    screen_label(
        ATTRIBUTION_TEXT,
        CREDIT_SIZE_PX * scale_factor,
        color,
        Some((halo, CREDIT_HALO_PX * scale_factor)),
    )
}

/// One tile-aligned range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    z: u8,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
}

impl Range {
    fn keys(self) -> Vec<TileKey> {
        let mut keys = Vec::new();
        for y in self.y0..=self.y1 {
            for x in self.x0..=self.x1 {
                keys.push(TileKey { z: self.z, x, y });
            }
        }
        keys
    }

    fn contains(self, other: Self) -> bool {
        self.z == other.z
            && self.x0 <= other.x0
            && self.x1 >= other.x1
            && self.y0 <= other.y0
            && self.y1 >= other.y1
    }

    /// This range with `margin` extra tiles on every side, clamped to the
    /// zoom's tile grid.
    fn expanded(self, margin: i64) -> Self {
        let last = i64::from((1_u32 << self.z) - 1);
        let clamp = |value: i64| u32::try_from(value.clamp(0, last)).unwrap_or(0);
        Self {
            z: self.z,
            x0: clamp(i64::from(self.x0) - margin),
            x1: clamp(i64::from(self.x1) + margin),
            y0: clamp(i64::from(self.y0) - margin),
            y1: clamp(i64::from(self.y1) + margin),
        }
    }
}

/// The local coordinate box every scene list is rebased into.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    origin: (f64, f64),
    size: (f64, f64),
}

/// The world point a zoom ease holds under its window offset.
#[derive(Debug, Clone, Copy)]
struct ZoomAnchor {
    offset: (f64, f64),
    point: (f64, f64),
}

/// The world point a `Shift+r` hold keeps under its window offset.
#[derive(Debug, Clone, Copy)]
struct RotationAnchor {
    offset: (f64, f64),
    point: (f64, f64),
}

type Bounds = (f64, f64, f64, f64);

/// What a scene build was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SceneKey {
    range: Range,
    zoom: u64,
    origin: (u64, u64),
    angle: u32,
    visible: (u64, u64, u64, u64),
    scale: u64,
}

impl SceneKey {
    fn new(
        range: Range,
        zoom: f64,
        origin: (f64, f64),
        angle: f32,
        visible: Bounds,
        scale: f64,
    ) -> Self {
        Self {
            range,
            zoom: zoom.to_bits(),
            origin: (origin.0.to_bits(), origin.1.to_bits()),
            angle: angle.to_bits(),
            visible: (
                visible.0.to_bits(),
                visible.1.to_bits(),
                visible.2.to_bits(),
                visible.3.to_bits(),
            ),
            scale: scale.to_bits(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GeometryKey {
    range: Range,
    zoom: u64,
    origin: (u64, u64),
    tiles: u64,
}

impl GeometryKey {
    fn new(ask: &SceneAsk) -> Self {
        Self {
            range: ask.range,
            zoom: ask.zoom.to_bits(),
            origin: (ask.origin.0.to_bits(), ask.origin.1.to_bits()),
            tiles: ask.tiles,
        }
    }
}

struct SceneAsk {
    epoch: u64,
    range: Range,
    keys: Vec<TileKey>,
    zoom: f64,
    origin: (f64, f64),
    tiles: u64,
    angle: f32,
    visible: Bounds,
    pixel_ratio: f64,
}

struct SceneAnswer {
    epoch: u64,
    origin: (f64, f64),
    list: Arc<[Primitive]>,
    labels: Arc<[Primitive]>,
}

struct SceneWorker {
    asks: Sender<SceneAsk>,
    answers: Receiver<SceneAnswer>,
}

/// One scene list and the local origin it was built against.
struct Displayed {
    list: Arc<[Primitive]>,
    origin: (f64, f64),
}

/// One live map: camera, local anchor and the display list it built.
#[allow(clippy::struct_excessive_bools)]
pub struct MapView {
    map: Map,
    camera: Camera,
    quit: bool,
    anchor: Anchor,
    zoom_anchor: Option<ZoomAnchor>,
    ease_bounds: Option<Bounds>,
    loaded: Option<Range>,
    visible: Option<Range>,
    tiles_rev: u64,
    scale_factor: f64,
    label_scale: f64,
    /// Whether the bundled map style is in its dark variant.
    dark: bool,
    angle: f32,
    rotation_anchor: Option<RotationAnchor>,
    list: Option<Displayed>,
    labels: Option<Displayed>,
    label_pass: DisplayPass,
    credit: Option<Arc<[Primitive]>>,
    credit_pass: DisplayPass,
    scene_worker: Option<SceneWorker>,
    epoch: u64,
    asked: Option<SceneKey>,
    dirty: bool,
    reset_pass: bool,
    last_size: (u32, u32),
}

impl MapView {
    /// Open a view over `map` at its archive center.
    #[must_use]
    pub fn new(map: Map) -> Self {
        Self::new_with_wake(map, Wake::default())
    }

    /// Open a view whose workers wake the host through `wake`.
    #[must_use]
    pub fn new_with_wake(map: Map, wake: Wake) -> Self {
        let home = map.home();
        let scale = 2_f64.powf(home.zoom + 1.0);
        let mut camera = Camera::new(PlaneSize::new(256.0, 256.0), scale);
        camera.center = home.center;
        camera.target_center = home.center;
        camera.scale = scale;
        camera.target_scale = camera.scale;
        let scene_worker = spawn_scene_worker(map.clone(), wake.clone());
        map.preload_low_zoom();
        let credit_enabled = map_attribution(std::env::var(CREDIT_ENV).ok().as_deref());
        let credit = if credit_enabled {
            credit_label(1.0, false)
        } else {
            None
        };
        Self {
            map,
            camera,
            quit: false,
            anchor: Anchor {
                origin: home.center,
                size: (LOCAL_SIZE, LOCAL_SIZE),
            },
            zoom_anchor: None,
            ease_bounds: None,
            loaded: None,
            visible: None,
            tiles_rev: 0,
            scale_factor: 1.0,
            label_scale: map_label_scale(),
            dark: false,
            angle: 0.0,
            rotation_anchor: None,
            list: None,
            labels: None,
            label_pass: DisplayPass::with_wake(wake.clone()),
            credit,
            credit_pass: DisplayPass::with_wake(wake),
            scene_worker,
            epoch: 0,
            asked: None,
            dirty: true,
            reset_pass: true,
            last_size: (1024, 768),
        }
    }

    /// Whether `q` asked the viewer to quit.
    #[must_use]
    pub const fn quit(&self) -> bool {
        self.quit
    }

    /// Whether the bundled map style is in its dark variant.
    #[must_use]
    pub const fn is_dark(&self) -> bool {
        self.dark
    }

    /// Whether the camera ease or a held pan key still moves the map.
    #[must_use]
    pub fn is_animating(&self, input: &Input) -> bool {
        !self.camera.settled()
            || self.zoom_anchor.is_some()
            || self.ease_bounds.is_some()
            || held(
                input,
                &[
                    KeyCode::KeyH,
                    KeyCode::KeyL,
                    KeyCode::KeyK,
                    KeyCode::KeyJ,
                    KeyCode::ArrowLeft,
                    KeyCode::ArrowRight,
                    KeyCode::ArrowUp,
                    KeyCode::ArrowDown,
                ],
            )
    }

    /// Record the current window size for input anchors.
    pub(super) const fn set_window_size(&mut self, size: (u32, u32)) {
        self.last_size = size;
    }

    /// Set the host window scale factor, in physical pixels per logical pixel.
    ///
    /// Label pixel metrics scale by it; values below 1.0 stay at the style's
    /// logical size. A change asks for a new label list, while the geometry
    /// list stays cached because it has no pixel-size choices.
    pub fn set_scale_factor(&mut self, factor: f64) {
        let factor = if factor.is_finite() {
            factor.max(1.0)
        } else {
            1.0
        };
        if factor.to_bits() == self.scale_factor.to_bits() {
            return;
        }
        self.scale_factor = factor;
        if self.credit.is_some() {
            self.credit = credit_label(factor, self.dark);
        }
        self.invalidate_scene();
        self.dirty = true;
    }

    /// Switch the bundled map style and its credit to the dark variant, or back.
    ///
    /// An explicit or sidecar style is left untouched, so the call answers
    /// whether the view changed. A real switch drops the displayed lists so the
    /// old light geometry never paints over the dark background while the worker
    /// rebuilds them.
    pub fn set_dark(&mut self, dark: bool) -> bool {
        if !self.map.set_dark(dark) {
            return false;
        }
        self.dark = dark;
        if self.credit.is_some() {
            self.credit = credit_label(self.scale_factor, dark);
        }
        self.list = None;
        self.labels = None;
        self.reset_pass = true;
        self.invalidate_scene();
        self.tiles_rev = self.tiles_rev.wrapping_add(1);
        self.dirty = true;
        true
    }

    /// The camera zoom in style levels, where a tile spans 512 screen pixels at
    /// its own level (the `MapLibre` convention).
    fn zoom(&self) -> f64 {
        self.camera.scale.log2() - 1.0
    }

    /// The zoom an ease is walking toward, which picks the style scale and tile
    /// level for the whole glide.
    fn target_zoom(&self) -> f64 {
        self.camera.target_scale.log2() - 1.0
    }

    /// The window title: zoom and geographic center, because the viewer carries
    /// no text layer.
    #[must_use]
    pub fn title(&self) -> String {
        let (lat, lon) = Map::latlon(self.camera.center);
        format!("z{:.2} {lat:.4}, {lon:.4}", self.zoom())
    }

    /// `g`: return to the archive home without animation.
    fn go_home(&mut self) {
        let home = self.map.home();
        let scale = 2_f64.powf(home.zoom + 1.0);
        self.camera.center = home.center;
        self.camera.target_center = home.center;
        self.camera.scale = scale;
        self.camera.target_scale = scale;
        self.anchor.origin = home.center;
        self.zoom_anchor = None;
        self.ease_bounds = None;
        self.angle = 0.0;
        self.rotation_anchor = None;
        self.labels = None;
        self.label_pass.forget();
        self.invalidate_scene();
        self.loaded = None;
        self.visible = None;
        self.dirty = true;
    }

    /// Start a new anchor epoch, so answers built against the previous local
    /// origin drop while its list keeps drawing until the new one lands.
    fn invalidate_scene(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.asked = None;
    }

    /// Show a scene list built against `origin`, forgetting the display passes
    /// when that origin differs from the list on screen.
    fn install_scene(
        &mut self,
        list: Arc<[Primitive]>,
        labels: Arc<[Primitive]>,
        origin: (f64, f64),
    ) {
        let origin_changed = self.list.as_ref().is_some_and(|shown| {
            shown.origin.0.to_bits() != origin.0.to_bits()
                || shown.origin.1.to_bits() != origin.1.to_bits()
        });
        if origin_changed {
            self.reset_pass = true;
        }
        let no_labels = labels.is_empty();
        self.list = Some(Displayed { list, origin });
        self.labels = Some(Displayed {
            list: labels,
            origin,
        });
        if no_labels {
            self.label_pass.forget();
        }
    }

    /// A window point relative to the window center, in pixels.
    fn anchor_point(&self, cursor: Vec2) -> (f64, f64) {
        let (win_w, win_h) = (f64::from(self.last_size.0), f64::from(self.last_size.1));
        (
            f64::from(cursor.x) - win_w / 2.0,
            f64::from(cursor.y) - win_h / 2.0,
        )
    }

    /// The world point under a window offset at `scale` and the current angle.
    fn world_at_offset(&self, offset: (f64, f64), scale: f64, angle: f32) -> (f64, f64) {
        let (dx, dy) = unrotate_vec(offset.0, offset.1, angle);
        (
            self.camera.center.0 + dx / scale,
            self.camera.center.1 + dy / scale,
        )
    }

    /// The camera center that puts `point` under `offset` at `scale` and `angle`.
    fn center_for_offset(
        point: (f64, f64),
        offset: (f64, f64),
        scale: f64,
        angle: f32,
    ) -> (f64, f64) {
        let (dx, dy) = unrotate_vec(offset.0, offset.1, angle);
        (point.0 - dx / scale, point.1 - dy / scale)
    }

    /// Aim the camera at `scale` around a window point, leaving the ease to walk
    /// the live scale there while the world point stays under the cursor.
    fn zoom_aim(&mut self, scale: f64, cursor: Vec2) {
        let offset = self.anchor_point(cursor);
        let point = self.world_at_offset(offset, self.camera.scale, self.angle);
        self.camera.target_scale = scale;
        self.camera.target_center = Self::center_for_offset(point, offset, scale, self.angle);
        self.zoom_anchor = Some(ZoomAnchor { offset, point });
        self.ease_bounds = Some(self.frozen_bounds(self.last_size));
        self.dirty = true;
    }

    /// Zoom by `delta` levels around a window point, easing toward the target.
    pub(super) fn zoom_by(&mut self, delta: f64, cursor: Vec2) {
        let (min_zoom, max_zoom) = self.map.zoom_range();
        let target_zoom = (self.camera.target_scale.log2() - 1.0 + delta).clamp(min_zoom, max_zoom);
        self.zoom_aim(2_f64.powf(target_zoom + 1.0), cursor);
    }

    /// Zoom by `delta` levels around a window point at once, for a continuous
    /// pointer hold whose target moves every frame.
    pub(super) fn zoom_now(&mut self, delta: f64, cursor: Vec2) {
        let (min_zoom, max_zoom) = self.map.zoom_range();
        let zoom = (self.zoom() + delta).clamp(min_zoom, max_zoom);
        let old_scale = self.camera.scale;
        let new_scale = 2_f64.powf(zoom + 1.0);
        let anchor = self.anchor_point(cursor);
        let point = self.world_at_offset(anchor, old_scale, self.angle);
        self.camera.center = Self::center_for_offset(point, anchor, new_scale, self.angle);
        self.camera.target_center = self.camera.center;
        self.camera.scale = new_scale;
        self.camera.target_scale = new_scale;
        self.zoom_anchor = None;
        self.ease_bounds = None;
        self.dirty = true;
    }

    /// Pan by a window-pixel delta, keeping the map under the pointer.
    pub(super) fn pan_by_screen(&mut self, dx: f32, dy: f32) {
        let (dx, dy) = unrotate_vec(f64::from(dx), f64::from(dy), self.angle);
        let step = (dx / self.camera.scale, dy / self.camera.scale);
        self.camera.center.0 -= step.0;
        self.camera.center.1 -= step.1;
        self.camera.target_center.0 -= step.0;
        self.camera.target_center.1 -= step.1;
        self.zoom_anchor = None;
        self.ease_bounds = None;
    }

    /// Start an `r` hold: `pivot` turns around that window point, or around the
    /// view center when `None`.
    pub(super) fn begin_rotation(&mut self, pivot: Option<Vec2>) {
        self.rotation_anchor = pivot.map(|cursor| {
            let offset = self.anchor_point(cursor);
            let point = self.world_at_offset(offset, self.camera.scale, self.angle);
            RotationAnchor { offset, point }
        });
        self.zoom_anchor = None;
        self.ease_bounds = None;
    }

    fn set_angle(&mut self, angle: f32) {
        let angle = crate::rotate::normalize_deg(angle);
        let old_center = self.camera.center;
        self.angle = angle;
        if let Some(anchor) = self.rotation_anchor {
            let center =
                Self::center_for_offset(anchor.point, anchor.offset, self.camera.scale, self.angle);
            let delta = (center.0 - old_center.0, center.1 - old_center.1);
            self.camera.center = center;
            self.camera.target_center.0 += delta.0;
            self.camera.target_center.1 += delta.1;
        }
        self.zoom_anchor = None;
        self.ease_bounds = None;
        self.dirty = true;
    }

    /// Add `delta_deg` degrees to the map turn.
    pub(super) fn rotate_by(&mut self, delta_deg: f32) {
        self.set_angle(self.angle + delta_deg);
    }

    /// Snap a near quarter turn on `r` release.
    pub(super) fn snap_rotation(&mut self) {
        let snapped = crate::rotate::snap_deg(self.angle);
        if (snapped - self.angle).abs() > f32::EPSILON {
            self.set_angle(snapped);
        }
        self.rotation_anchor = None;
    }

    /// `f` tap: fill the window at `cursor` when the archive does not cover it.
    ///
    /// A covered archive stays put, so a tap never zooms out.
    pub(super) fn toggle_fill(&mut self, cursor: Vec2, size: Vec2) {
        let (x0, y0, x1, y1) = self.map.bounds();
        let (bounds_w, bounds_h) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
        let (win_w, win_h) = (f64::from(size.x).max(1.0), f64::from(size.y).max(1.0));
        let (sin, cos) = f64::from(self.angle).to_radians().sin_cos();
        let map_w = bounds_w * cos.abs() + bounds_h * sin.abs();
        let map_h = bounds_w * sin.abs() + bounds_h * cos.abs();
        let covered = map_w * self.camera.scale >= win_w && map_h * self.camera.scale >= win_h;
        if covered {
            return;
        }
        let fill_scale = (win_w / map_w).max(win_h / map_h);
        let (min_zoom, max_zoom) = self.map.zoom_range();
        let zoom = (fill_scale.log2() - 1.0).clamp(min_zoom, max_zoom);
        self.zoom_aim(2_f64.powf(zoom + 1.0), cursor);
    }

    /// Read the keys and wheel of one frame.
    ///
    /// `q` quits, `g` returns home, arrows and `h j k l` pan, and `+`/`-`,
    /// Space and the wheel zoom. `ESC` stays inert.
    pub fn handle_input(&mut self, input: &Input) {
        for key in input.pressed_keys() {
            #[allow(
                clippy::wildcard_enum_match_arm,
                reason = "KeyCode lists 170+ foreign keys and winit adds more"
            )]
            match key {
                KeyCode::KeyQ => self.quit = true,
                KeyCode::KeyG => self.go_home(),
                KeyCode::NumpadAdd | KeyCode::Equal => {
                    self.zoom_by(1.0, input.cursor_position());
                }
                KeyCode::NumpadSubtract | KeyCode::Minus => {
                    self.zoom_by(-1.0, input.cursor_position());
                }
                KeyCode::Space => {
                    self.zoom_by(
                        if shift(input) { -1.0 } else { 1.0 },
                        input.cursor_position(),
                    );
                }
                _ => {}
            }
        }
        for typed in input.typed() {
            if matches!(
                typed.key,
                KeyCode::Equal | KeyCode::NumpadAdd | KeyCode::Minus | KeyCode::NumpadSubtract
            ) {
                continue;
            }
            match typed.text {
                '+' => self.zoom_by(1.0, input.cursor_position()),
                '-' => self.zoom_by(-1.0, input.cursor_position()),
                _ => {}
            }
        }
        let wheel = input.wheel_move();
        if wheel != 0.0 {
            self.zoom_by(f64::from(wheel), input.cursor_position());
        }
    }

    /// Drain decoded tiles, pan, ease and choose the tile range to load.
    pub fn update(&mut self, input: &Input, size: (u32, u32), dt: f64) {
        self.last_size = size;
        if self.map.poll() {
            self.tiles_rev = self.tiles_rev.wrapping_add(1);
            self.dirty = true;
        }
        let (win_w, win_h) = (f64::from(size.0), f64::from(size.1));

        let shift_speed = if shift(input) {
            f64::from(crate::SHIFT_SPEED_MULTIPLIER)
        } else {
            1.0
        };
        let speed = win_w.max(win_h).max(1.0) * PAN_RATE * dt * shift_speed;
        let mut step = (0.0, 0.0);
        if held(input, &[KeyCode::KeyH, KeyCode::ArrowLeft]) {
            step.0 -= speed;
        }
        if held(input, &[KeyCode::KeyL, KeyCode::ArrowRight]) {
            step.0 += speed;
        }
        if held(input, &[KeyCode::KeyK, KeyCode::ArrowUp]) {
            step.1 -= speed;
        }
        if held(input, &[KeyCode::KeyJ, KeyCode::ArrowDown]) {
            step.1 += speed;
        }
        if step.0 != 0.0 || step.1 != 0.0 {
            self.zoom_anchor = None;
            self.ease_bounds = None;
            let (dx, dy) = unrotate_vec(step.0, step.1, self.angle);
            let scale = self.camera.target_scale;
            self.camera.target_center.0 += dx / scale;
            self.camera.target_center.1 += dy / scale;
        }
        self.camera.ease(dt);
        self.hold_zoom_anchor();
        self.recenter_if_needed(size);
        self.ensure_tiles(size);
    }

    /// Keep the anchored world point under its cursor offset through the ease,
    /// and drop the ease's frozen ranges when the camera lands.
    fn hold_zoom_anchor(&mut self) {
        if let Some(anchor) = self.zoom_anchor {
            let scale = self.camera.scale;
            let target = self.camera.target_scale;
            if (scale - target).abs() <= f64::EPSILON * target.abs().max(1.0) {
                self.camera.center = self.camera.target_center;
                self.zoom_anchor = None;
                self.ease_bounds = None;
            } else {
                self.camera.center =
                    Self::center_for_offset(anchor.point, anchor.offset, scale, self.angle);
            }
        } else if self.camera.settled() {
            self.ease_bounds = None;
        }
    }

    /// Move the local origin back to the camera when its coordinates would cost
    /// more than a fraction of a pixel in `f32`.
    fn recenter_if_needed(&mut self, size: (u32, u32)) {
        let scale = self.camera.scale;
        if !(scale.is_finite() && scale > 0.0) {
            return;
        }
        let (sin, cos) = f64::from(self.angle).to_radians().sin_cos();
        let half_w = f64::from(size.0) / (2.0 * scale);
        let half_h = f64::from(size.1) / (2.0 * scale);
        let reach_x = (self.camera.center.0 - self.anchor.origin.0).abs()
            + half_w * cos.abs()
            + half_h * sin.abs();
        let reach_y = (self.camera.center.1 - self.anchor.origin.1).abs()
            + half_w * sin.abs()
            + half_h * cos.abs();
        let error_px = reach_x.max(reach_y) * scale * f64::from(f32::EPSILON);
        if error_px > ANCHOR_SLACK_PX {
            self.anchor.origin = self.camera.center;
            self.invalidate_scene();
            self.dirty = true;
        }
    }

    /// The world rectangle a view at `center`, `scale` and `angle` reaches.
    fn view_bounds(center: (f64, f64), scale: f64, size: (u32, u32), angle: f32) -> Bounds {
        let (sin, cos) = f64::from(angle).to_radians().sin_cos();
        let half_w = f64::from(size.0) / (2.0 * scale);
        let half_h = f64::from(size.1) / (2.0 * scale);
        let half_x = half_w * cos.abs() + half_h * sin.abs();
        let half_y = half_w * sin.abs() + half_h * cos.abs();
        (
            center.0 - half_x,
            center.1 - half_y,
            center.0 + half_x,
            center.1 + half_y,
        )
    }

    /// The world rectangle the live camera and the ease's target reach together.
    fn frozen_bounds(&self, size: (u32, u32)) -> Bounds {
        let live = Self::view_bounds(self.camera.center, self.camera.scale, size, self.angle);
        let target = Self::view_bounds(
            self.camera.target_center,
            self.camera.target_scale,
            size,
            self.angle,
        );
        (
            live.0.min(target.0),
            live.1.min(target.1),
            live.2.max(target.2),
            live.3.max(target.3),
        )
    }

    /// The world rectangle the frame works over: frozen for a zoom glide, live
    /// otherwise.
    fn active_bounds(&self, size: (u32, u32)) -> Bounds {
        self.ease_bounds.unwrap_or_else(|| {
            Self::view_bounds(self.camera.center, self.camera.scale, size, self.angle)
        })
    }

    /// Compute the tile range the window reaches, plus an optional lead past
    /// each window edge.
    fn range_at(&self, size: (u32, u32), lead: f64) -> Range {
        let tile_zoom = self.map.tile_zoom(self.target_zoom());
        let n = 1_u32 << tile_zoom;
        let tile_span = 256.0 / 2_f64.powi(i32::from(tile_zoom));
        let (win_w, win_h) = (f64::from(size.0), f64::from(size.1));
        let scale = self.camera.target_scale;
        let pad_x = (lead * win_w / scale).min(LIST_LEAD_TILES * tile_span);
        let pad_y = (lead * win_h / scale).min(LIST_LEAD_TILES * tile_span);
        let bounds = self.active_bounds(size);
        let to_tile =
            |value: f64| -> i64 { (value / tile_span).floor().clamp(0.0, f64::from(n - 1)) as i64 };
        Range {
            z: tile_zoom,
            x0: u32::try_from(to_tile(bounds.0 - pad_x)).unwrap_or(0),
            x1: u32::try_from(to_tile(bounds.2 + pad_x)).unwrap_or(n - 1),
            y0: u32::try_from(to_tile(bounds.1 - pad_y)).unwrap_or(0),
            y1: u32::try_from(to_tile(bounds.3 + pad_y)).unwrap_or(n - 1),
        }
    }

    /// Compute the visible tile range at the current camera.
    fn visible_range(&self, size: (u32, u32)) -> Range {
        self.range_at(size, 0.0)
    }

    /// Choose the loaded tile range and request its tiles when the visible
    /// range leaves it or the tile zoom changes.
    fn ensure_tiles(&mut self, size: (u32, u32)) {
        let visible = self.visible_range(size);
        if self.visible != Some(visible) {
            self.visible = Some(visible);
            self.dirty = true;
        }
        if self.loaded.is_some_and(|loaded| loaded.contains(visible)) {
            return;
        }
        let loaded = visible.expanded(TILE_MARGIN);
        self.map.request(&loaded.keys());
        self.loaded = Some(loaded);
    }

    /// Rebuild the local display list when the visible range, zoom, anchor or a
    /// tile changed.
    ///
    /// The style and tile level follow the ease's target, so one glide asks for
    /// one list; the frame transform moves and scales the old list until the
    /// worker answers, and the display pass keeps its own last paint until that
    /// list encodes.
    fn rebuild(&mut self) {
        self.poll_scene();
        let zoom = self.target_zoom();
        let range = self.range_at(self.last_size, LIST_LEAD);
        let visible = self.active_bounds(self.last_size);
        let pixel_ratio = self.scale_factor * self.label_scale;
        let key = SceneKey::new(
            range,
            zoom,
            self.anchor.origin,
            self.angle,
            visible,
            pixel_ratio,
        );
        if !self.dirty && self.asked == Some(key) {
            return;
        }
        if let Some(worker) = &self.scene_worker {
            let ask = SceneAsk {
                epoch: self.epoch,
                range,
                keys: range.keys(),
                zoom,
                origin: self.anchor.origin,
                tiles: self.tiles_rev,
                angle: self.angle,
                visible,
                pixel_ratio,
            };
            if worker.asks.send(ask).is_ok() {
                self.asked = Some(key);
                self.dirty = false;
                return;
            }
            tracing::warn!("map scene worker gone");
            self.scene_worker = None;
        }
        let keys = range.keys();
        let list = self.map.scene(&keys, zoom, self.anchor.origin, pixel_ratio);
        let labels = self.map.labels(
            &keys,
            zoom,
            self.anchor.origin,
            self.angle,
            visible,
            pixel_ratio,
        );
        self.install_scene(list, labels, self.anchor.origin);
        self.asked = Some(key);
        self.dirty = false;
    }

    /// Install the newest scene list the worker finished in this anchor epoch.
    fn poll_scene(&mut self) {
        let Some(worker) = self.scene_worker.as_ref() else {
            return;
        };
        let mut answers = Vec::new();
        let mut disconnected = false;
        loop {
            match worker.answers.try_recv() {
                Ok(answer) => answers.push(answer),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            tracing::warn!("map scene worker gone");
            self.scene_worker = None;
            self.asked = None;
            return;
        }
        if let Some(answer) = answers
            .into_iter()
            .rev()
            .find(|answer| answer.epoch == self.epoch)
        {
            self.install_scene(answer.list, answer.labels, answer.origin);
        }
    }

    /// Draw the map: its background, then the held local display list.
    pub fn draw(
        &mut self,
        r: &mut Renderer,
        scene_pass: &mut crate::display::DisplayPass,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
    ) {
        let (win_w, win_h) = (f64::from(size.0), f64::from(size.1));
        let zoom = self.zoom();
        r.fill_rect(
            dim::rect(0.0, 0.0, win_w as f32, win_h as f32),
            self.map.background(zoom),
        );
        self.last_size = size;
        self.ensure_tiles(size);
        self.rebuild();
        if self.reset_pass {
            scene_pass.forget();
            self.label_pass.forget();
            self.reset_pass = false;
        }
        if let Some(displayed) = self.list.as_ref() {
            let list = Arc::clone(&displayed.list);
            let origin = displayed.origin;
            let frame = self.frame_for(origin, win_w, win_h);
            let _ = scene_pass.draw(
                r,
                device,
                queue,
                &list,
                Request {
                    frame: &frame,
                    size,
                    fallback: Fallback::LastPaint,
                    ahead: [None, None],
                    list_box: None,
                    picture: false,
                },
            );
            if let Some(displayed) = self.labels.as_ref()
                && !displayed.list.is_empty()
            {
                let labels = Arc::clone(&displayed.list);
                let labels_frame = self.frame_for(displayed.origin, win_w, win_h);
                let _ = self.label_pass.draw(
                    r,
                    device,
                    queue,
                    &labels,
                    Request {
                        frame: &labels_frame,
                        size,
                        fallback: Fallback::LastPaint,
                        ahead: [None, None],
                        list_box: None,
                        picture: false,
                    },
                );
            }
        }
        self.draw_credit(r, device, queue, size, win_w, win_h);
    }

    fn draw_credit(
        &mut self,
        r: &mut Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
        win_w: f64,
        win_h: f64,
    ) {
        let Some(credit) = self.credit.as_ref() else {
            return;
        };
        let credit = Arc::clone(credit);
        let margin = (CREDIT_MARGIN_PX * self.scale_factor) as f32;
        let frame = region::Frame {
            img: SurfaceSize::new(win_w as f32, win_h as f32),
            win: WindowSize::new(win_w as f32, win_h as f32),
            pan: WindowVector::new(margin, win_h as f32 - margin),
            scale: region::Scale::uniform(1.0),
            angle: 0.0,
        };
        let _ = self.credit_pass.draw(
            r,
            device,
            queue,
            &credit,
            Request {
                frame: &frame,
                size,
                fallback: Fallback::Nothing,
                ahead: [None, None],
                list_box: None,
                picture: false,
            },
        );
    }

    fn frame_for(&self, origin: (f64, f64), win_w: f64, win_h: f64) -> region::Frame {
        let scale = self.camera.scale;
        let center_local = (
            origin.0 + self.anchor.size.0 / 2.0,
            origin.1 + self.anchor.size.1 / 2.0,
        );
        let offset = (
            center_local.0 - self.camera.center.0,
            center_local.1 - self.camera.center.1,
        );
        let pan = rotate_vec(offset.0, offset.1, self.angle);
        region::Frame {
            img: SurfaceSize::new(self.anchor.size.0 as f32, self.anchor.size.1 as f32),
            win: WindowSize::new(win_w as f32, win_h as f32),
            pan: WindowVector::new((pan.0 * scale) as f32, (pan.1 * scale) as f32),
            scale: region::Scale::uniform(scale as f32),
            angle: self.angle,
        }
    }
}

/// Start the worker that styles and assembles map scene lists off the frame
/// thread.
///
/// It coalesces queued requests down to the newest one, so a fast wheel or pan
/// never builds lists the view has already left.
fn spawn_scene_worker(map: Map, wake: Wake) -> Option<SceneWorker> {
    let (ask_tx, ask_rx) = mpsc::channel::<SceneAsk>();
    let (answer_tx, answer_rx) = mpsc::channel::<SceneAnswer>();
    let spawned = thread::Builder::new()
        .name("vv-map-scene".to_owned())
        .spawn(move || {
            let mut held_key: Option<GeometryKey> = None;
            let mut held_list: Option<Arc<[Primitive]>> = None;
            while let Ok(mut ask) = ask_rx.recv() {
                while let Ok(newer) = ask_rx.try_recv() {
                    ask = newer;
                }
                let key = GeometryKey::new(&ask);
                let list = if held_key.as_ref() == Some(&key) {
                    held_list.as_ref().map_or_else(
                        || map.scene(&ask.keys, ask.zoom, ask.origin, ask.pixel_ratio),
                        Arc::clone,
                    )
                } else {
                    map.scene(&ask.keys, ask.zoom, ask.origin, ask.pixel_ratio)
                };
                let labels = map.labels(
                    &ask.keys,
                    ask.zoom,
                    ask.origin,
                    ask.angle,
                    ask.visible,
                    ask.pixel_ratio,
                );
                held_key = Some(key);
                held_list = Some(Arc::clone(&list));
                let answer = SceneAnswer {
                    epoch: ask.epoch,
                    origin: ask.origin,
                    list,
                    labels,
                };
                if answer_tx.send(answer).is_err() {
                    break;
                }
                wake.wake();
            }
        });
    match spawned {
        Ok(_) => Some(SceneWorker {
            asks: ask_tx,
            answers: answer_rx,
        }),
        Err(err) => {
            tracing::warn!(err = %err, "map scene worker");
            None
        }
    }
}

fn rotate_vec(x: f64, y: f64, angle: f32) -> (f64, f64) {
    let (sin, cos) = f64::from(angle).to_radians().sin_cos();
    (x * cos - y * sin, x * sin + y * cos)
}

fn unrotate_vec(x: f64, y: f64, angle: f32) -> (f64, f64) {
    let (sin, cos) = f64::from(angle).to_radians().sin_cos();
    (x * cos + y * sin, -x * sin + y * cos)
}

fn shift(input: &Input) -> bool {
    held(input, &[KeyCode::ShiftLeft, KeyCode::ShiftRight])
}

fn held(input: &Input, keys: &[KeyCode]) -> bool {
    keys.iter().any(|key| input.is_key_down(*key))
}

#[cfg(test)]
mod tests {
    use std::{fs, io::Write as _};

    use super::*;

    fn test_map() -> (tempfile::TempDir, Map) {
        fn varint(out: &mut Vec<u8>, mut value: u64) {
            while value >= 0x80 {
                out.push((value as u8 & 0x7f) | 0x80);
                value >>= 7;
            }
            out.push(value as u8);
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let mut root = Vec::new();
        varint(&mut root, 1);
        varint(&mut root, 0);
        varint(&mut root, 1);
        varint(&mut root, 0);
        varint(&mut root, 1);
        let mut header = [0_u8; 127];
        header[..7].copy_from_slice(b"PMTiles");
        header[7] = 3;
        header[8..16].copy_from_slice(&127_u64.to_le_bytes());
        header[16..24].copy_from_slice(&(root.len() as u64).to_le_bytes());
        header[56..64].copy_from_slice(&((127 + root.len()) as u64).to_le_bytes());
        header[64..72].copy_from_slice(&0_u64.to_le_bytes());
        header[96] = 1;
        header[97] = 1;
        header[98] = 1;
        header[99] = 1;
        header[100] = 0;
        header[101] = 2;
        header[102..106].copy_from_slice(&(-1_800_000_000_i32).to_le_bytes());
        header[106..110].copy_from_slice(&(-850_000_000_i32).to_le_bytes());
        header[110..114].copy_from_slice(&1_800_000_000_i32.to_le_bytes());
        header[114..118].copy_from_slice(&850_000_000_i32.to_le_bytes());
        header[118] = 1;
        let mut archive = header.to_vec();
        archive.extend_from_slice(&root);
        let path = dir.path().join("test.pmtiles");
        let mut file = fs::File::create(&path).expect("create archive");
        file.write_all(&archive).expect("write archive");
        let style = dir.path().join("test.style.json");
        fs::write(
            &style,
            r##"{"layers":[{"id":"bg","type":"background","paint":{"background-color":"#102030"}}]}"##,
        )
        .expect("write style");
        let map = Map::open(&path, Some(&style)).expect("map opens");
        (dir, map)
    }

    #[test]
    fn the_map_credit_is_on_unless_disabled() {
        assert!(map_attribution(None));
        assert!(map_attribution(Some("1")));
        assert!(!map_attribution(Some("0")));
    }

    #[test]
    fn the_map_label_scale_is_defaulted_and_clamped() {
        assert_eq!(parse_label_scale(None), LABEL_SCALE_DEFAULT);
        assert_eq!(parse_label_scale(Some("2")), 2.0);
        assert_eq!(parse_label_scale(Some("0")), *LABEL_SCALE_RANGE.start());
        assert_eq!(parse_label_scale(Some("99")), *LABEL_SCALE_RANGE.end());
        assert_eq!(parse_label_scale(Some("nonsense")), LABEL_SCALE_DEFAULT);
        assert_eq!(parse_label_scale(Some("NaN")), LABEL_SCALE_DEFAULT);
    }

    #[test]
    fn the_map_credit_follows_the_window_scale() {
        let Some(one) = credit_label(1.0, false) else {
            eprintln!("no font resolves, so the credit scale is skipped");
            return;
        };
        let two = credit_label(2.0, false).expect("the credit scales");
        let size = |list: &Arc<[Primitive]>| match list.last() {
            Some(Primitive::Glyphs { run, .. }) => run.size,
            _ => panic!("a credit run lands"),
        };
        assert!(
            size(&two) > size(&one),
            "the credit text scales with the window"
        );
    }

    #[test]
    fn the_map_credit_follows_the_dark_style() {
        let Some(light) = credit_label(1.0, false) else {
            eprintln!("no font resolves, so the credit colors are skipped");
            return;
        };
        let dark = credit_label(1.0, true).expect("the dark credit lays out");
        let color = |list: &Arc<[Primitive]>| match list.last() {
            Some(Primitive::Glyphs {
                paint: crate::scene::Paint::Solid(color),
                ..
            }) => *color,
            _ => panic!("a credit run lands"),
        };
        assert_eq!(color(&light), CREDIT_COLOR);
        assert_eq!(color(&dark), CREDIT_DARK_COLOR);
        assert_ne!(color(&light), color(&dark));
    }

    #[test]
    fn an_explicit_map_style_ignores_the_dark_switch() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        assert!(!view.set_dark(true));
        assert!(!view.is_dark());
    }

    #[test]
    fn a_wheel_notch_eases_toward_its_target() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let mut input = Input::default();
        input.cursor(Vec2::new(400.0, 300.0));
        input.wheel_lines(1.0);
        view.handle_input(&input);
        let before = view.camera.scale;
        let target = view.camera.target_scale;
        assert!(target > before);
        assert_eq!(view.camera.scale, before);
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        assert!(view.camera.scale > before);
        assert!(view.camera.scale < target);
        for _ in 0..300 {
            view.update(&idle, (800, 600), 0.016);
        }
        assert!(view.camera.settled());
        assert!((view.camera.scale - target).abs() < 1e-9);
    }

    #[test]
    fn a_wheel_holds_the_anchor_under_the_cursor() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let cursor = Vec2::new(600.0, 300.0);
        let point = |view: &MapView| {
            let anchor = view.anchor_point(cursor);
            (
                view.camera.center.0 + anchor.0 / view.camera.scale,
                view.camera.center.1 + anchor.1 / view.camera.scale,
            )
        };
        let before = point(&view);
        let mut input = Input::default();
        input.cursor(cursor);
        input.wheel_lines(1.0);
        view.handle_input(&input);
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        assert!(!view.camera.settled(), "the notch eases over frames");
        for frame in 0..300 {
            view.update(&idle, (800, 600), 0.016);
            let now = point(&view);
            assert!(
                (now.0 - before.0).abs() < 1e-9 && (now.1 - before.1).abs() < 1e-9,
                "frame {frame} moved the anchored point"
            );
        }
        assert!(view.camera.settled());
    }

    #[test]
    fn a_wheel_notch_keeps_one_list_range_through_the_ease() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let mut input = Input::default();
        input.cursor(Vec2::new(400.0, 300.0));
        input.wheel_lines(1.0);
        view.handle_input(&input);
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let asked = view.asked.expect("the glide asks for its list");
        let (frozen_range, frozen_zoom) = (asked.range, asked.zoom);
        let mut frames = 0;
        loop {
            view.update(&idle, (800, 600), 0.016);
            if view.camera.settled() {
                break;
            }
            view.rebuild();
            let asked = view.asked.expect("the glide keeps its request");
            assert_eq!(asked.range, frozen_range, "frame {frames}");
            assert_eq!(asked.zoom, frozen_zoom, "frame {frames}");
            frames += 1;
        }
        assert!(frames > 1, "the ease spans frames");
    }

    #[test]
    fn a_worker_answer_installs_the_list() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let mut installed = false;
        for _ in 0..2000 {
            view.poll_scene();
            if view.list.is_some() {
                installed = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(installed, "the worker answer installs a list");
    }

    #[test]
    fn a_stale_epoch_answer_is_ignored() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        let (asks, _ask_rx) = mpsc::channel::<SceneAsk>();
        let (answers, answer_rx) = mpsc::channel::<SceneAnswer>();
        view.scene_worker = Some(SceneWorker {
            asks,
            answers: answer_rx,
        });
        let first: Arc<[Primitive]> = Arc::from(vec![Primitive::PopClip]);
        answers
            .send(SceneAnswer {
                epoch: view.epoch,
                origin: view.anchor.origin,
                list: Arc::clone(&first),
                labels: Arc::from(Vec::new()),
            })
            .expect("send current answer");
        view.poll_scene();
        assert_eq!(view.list.as_ref().expect("installed").list.len(), 1);

        view.invalidate_scene();
        let stale: Arc<[Primitive]> = Arc::from(Vec::new());
        answers
            .send(SceneAnswer {
                epoch: view.epoch.wrapping_sub(1),
                origin: view.anchor.origin,
                list: Arc::clone(&stale),
                labels: Arc::from(Vec::new()),
            })
            .expect("send stale answer");
        view.poll_scene();
        assert_eq!(
            view.list.as_ref().expect("old list stays").list.len(),
            1,
            "the previous epoch answer drops"
        );

        let fresh: Arc<[Primitive]> = Arc::from(vec![Primitive::PopClip, Primitive::PopClip]);
        answers
            .send(SceneAnswer {
                epoch: view.epoch,
                origin: view.anchor.origin,
                list: fresh,
                labels: Arc::from(vec![Primitive::PopClip]),
            })
            .expect("send fresh answer");
        view.poll_scene();
        assert_eq!(view.list.as_ref().expect("installed").list.len(), 2);
    }

    #[test]
    fn a_scale_factor_change_reasks_the_label_list() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let first = view.asked.expect("the opening view asks for labels");
        view.set_scale_factor(5.0 / 3.0);
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let rescaled = view.asked.expect("a HiDPI factor re-asks the label list");
        assert_ne!(
            rescaled, first,
            "the label scene key carries the scale factor"
        );
        assert_eq!(rescaled.range, first.range, "the tile range stays");
    }

    #[test]
    fn a_label_scale_multiplies_the_label_pixel_ratio() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        view.set_scale_factor(2.0);
        view.label_scale = 3.0;
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let asked = view.asked.expect("the view asks for labels");
        assert_eq!(f64::from_bits(asked.scale), 6.0);
    }

    #[test]
    fn a_pan_asks_for_labels_for_the_new_view() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let idle = Input::default();
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        let first = view.asked.expect("the opening view asks for labels");
        view.pan_by_screen(120.0, 0.0);
        view.update(&idle, (800, 600), 0.016);
        view.rebuild();
        assert_ne!(view.asked, Some(first), "a pan re-asks the label view");
    }

    #[test]
    fn a_range_contains_itself_and_rejects_another_zoom() {
        let range = Range {
            z: 3,
            x0: 1,
            x1: 4,
            y0: 2,
            y1: 5,
        };
        assert!(range.contains(range));
        assert!(!range.contains(Range { z: 4, ..range }));
        assert!(!range.contains(Range { x0: 0, ..range }));
    }

    #[test]
    fn a_shift_r_turn_keeps_the_point_under_the_cursor() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let cursor = Vec2::new(610.0, 420.0);
        let offset = view.anchor_point(cursor);
        let before = view.world_at_offset(offset, view.camera.scale, view.angle);
        view.begin_rotation(Some(cursor));
        view.rotate_by(90.0);
        let after = view.world_at_offset(offset, view.camera.scale, view.angle);
        assert!((before.0 - after.0).abs() < 1e-9);
        assert!((before.1 - after.1).abs() < 1e-9);
        assert!((view.angle - 90.0).abs() < 1e-4);
        view.rotate_by(1.5);
        view.snap_rotation();
        assert!((view.angle - 90.0).abs() < 1e-4);
    }

    #[test]
    fn the_map_frame_turns_around_the_camera_center() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        view.rotate_by(90.0);
        let frame = view.frame_for(view.anchor.origin, 800.0, 600.0);
        let local = (
            view.camera.center.0 - view.anchor.origin.0 + 10.0,
            view.camera.center.1 - view.anchor.origin.1,
        );
        let screen = frame.to_screen(vv_core::dim::SurfacePoint::new(
            local.0 as f32,
            local.1 as f32,
        ));
        let scale = view.camera.scale as f32;
        assert!((screen.x - 400.0).abs() < 1e-3, "x was {}", screen.x);
        assert!(
            (screen.y - (300.0 + 10.0 * scale)).abs() < 1e-3,
            "y was {}",
            screen.y
        );
    }

    #[test]
    fn a_fill_tap_uses_the_rotated_archive_extents() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        view.rotate_by(90.0);
        view.camera.scale = 1.0;
        view.camera.target_scale = 1.0;
        view.toggle_fill(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0));
        let (x0, y0, x1, y1) = view.map.bounds();
        let (bounds_w, bounds_h) = (x1 - x0, y1 - y0);
        let (win_w, win_h) = (800.0, 600.0);
        let map_w = bounds_h;
        let map_h = bounds_w;
        let fill = (win_w / map_w).max(win_h / map_h);
        let (min_zoom, max_zoom) = view.map.zoom_range();
        let expected = 2_f64.powf((fill.log2() - 1.0).clamp(min_zoom, max_zoom) + 1.0);
        assert!(
            (view.camera.target_scale - expected).abs() < 1e-6,
            "target scale {} against rotated extents {expected}",
            view.camera.target_scale
        );
    }

    #[test]
    fn a_fill_tap_does_not_zoom_out_a_covered_archive() {
        let (_dir, map) = test_map();
        let mut view = MapView::new(map);
        view.set_window_size((800, 600));
        let center = view.camera.center;
        let scale = view.camera.scale;
        let target_center = view.camera.target_center;
        let target_scale = view.camera.target_scale;
        view.toggle_fill(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0));
        assert_eq!(view.camera.center, center);
        assert_eq!(view.camera.scale, scale);
        assert_eq!(view.camera.target_center, target_center);
        assert_eq!(view.camera.target_scale, target_scale);
        assert!(view.ease_bounds.is_none());
        assert!(view.zoom_anchor.is_none());
    }
}
