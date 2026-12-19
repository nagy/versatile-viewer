//! The file-backed vector map view: an `f64` camera over a `PMTiles` [`Map`],
//! drawing styled vectors through the display-list pass.
//!
//! The view keeps a local window around the camera: a tile-aligned box of
//! world-zero units with its own origin. The scene list holds the tiles the
//! window actually shows, while the stored box adds one tile of margin so a
//! small pan reuses decoded tiles. Panning inside that box changes only the
//! frame's `f32` pan; leaving the tile range or changing zoom rebuilds the list.
//! No texture per tile exists.

use std::sync::Arc;

use vv_core::{
    camera::Camera,
    dim::{PlaneSize, SurfaceSize, WindowSize, WindowVector},
    region,
};
use vv_source::map::{Map, TileKey};
use winit::keyboard::KeyCode;

use crate::{
    dim,
    display::{Fallback, Request},
    draw::Vec2,
    input::Input,
    render::Renderer,
    scene::Primitive,
};

/// The pan speed, as a share of the window's long side per second.
const PAN_RATE: f64 = 1.8;

/// How many extra tiles around the visible ones the stored box preloads.
const TILE_MARGIN: i64 = 1;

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
}

/// A tile-aligned local box around the camera.
#[derive(Debug, Clone, Copy)]
struct Stored {
    range: Range,
    origin: (f64, f64),
    size: (f64, f64),
}

/// One live map: camera, local tile box and the display list it built.
pub struct MapView {
    map: Map,
    camera: Camera,
    quit: bool,
    stored: Option<Stored>,
    visible: Option<Range>,
    list: Option<Arc<[Primitive]>>,
    built_zoom: Option<f64>,
    dirty: bool,
    reset_pass: bool,
    last_size: (u32, u32),
}

impl MapView {
    /// Open a view over `map` at its archive center.
    #[must_use]
    pub fn new(map: Map) -> Self {
        let home = map.home();
        let scale = 2_f64.powf(home.zoom + 1.0);
        let mut camera = Camera::new(PlaneSize::new(256.0, 256.0), scale);
        camera.center = home.center;
        camera.target_center = home.center;
        camera.scale = scale;
        camera.target_scale = camera.scale;
        Self {
            map,
            camera,
            quit: false,
            stored: None,
            visible: None,
            list: None,
            built_zoom: None,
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

    /// Record the current window size for input anchors.
    pub(super) const fn set_window_size(&mut self, size: (u32, u32)) {
        self.last_size = size;
    }

    /// The camera zoom in style levels, where a tile spans 512 screen pixels at
    /// its own level (the `MapLibre` convention).
    fn zoom(&self) -> f64 {
        self.camera.scale.log2() - 1.0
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
        self.stored = None;
        self.visible = None;
        self.dirty = true;
        self.reset_pass = true;
    }

    /// Zoom by `delta` levels around a window point.
    pub(super) fn zoom_by(&mut self, delta: f64, cursor: Vec2) {
        let (win_w, win_h) = (f64::from(self.last_size.0), f64::from(self.last_size.1));
        let (min_zoom, max_zoom) = self.map.zoom_range();
        let zoom = (self.zoom() + delta).clamp(min_zoom, max_zoom);
        let old_scale = self.camera.scale;
        let new_scale = 2_f64.powf(zoom + 1.0);
        let anchor = (
            f64::from(cursor.x) - win_w / 2.0,
            f64::from(cursor.y) - win_h / 2.0,
        );
        let point = (
            self.camera.center.0 + anchor.0 / old_scale,
            self.camera.center.1 + anchor.1 / old_scale,
        );
        self.camera.center = (
            point.0 - anchor.0 / new_scale,
            point.1 - anchor.1 / new_scale,
        );
        self.camera.target_center = self.camera.center;
        self.camera.scale = new_scale;
        self.camera.target_scale = new_scale;
        self.dirty = true;
    }

    /// Pan by a window-pixel delta, keeping the map under the pointer.
    pub(super) fn pan_by_screen(&mut self, dx: f32, dy: f32) {
        self.camera.center.0 -= f64::from(dx) / self.camera.scale;
        self.camera.center.1 -= f64::from(dy) / self.camera.scale;
        self.camera.target_center = self.camera.center;
    }

    /// `f` tap: fill the window at `cursor`, or fit the archive when it covers
    /// the window.
    pub(super) fn toggle_fill(&mut self, cursor: Vec2, size: Vec2) {
        let (x0, y0, x1, y1) = self.map.bounds();
        let (bounds_w, bounds_h) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
        let (win_w, win_h) = (f64::from(size.x).max(1.0), f64::from(size.y).max(1.0));
        let fit_scale = (win_w / bounds_w).min(win_h / bounds_h);
        let fill_scale = (win_w / bounds_w).max(win_h / bounds_h);
        let covered =
            bounds_w * self.camera.scale >= win_w && bounds_h * self.camera.scale >= win_h;
        if covered {
            let (min_zoom, max_zoom) = self.map.zoom_range();
            let zoom = (fit_scale.log2() - 1.0).clamp(min_zoom, max_zoom);
            let scale = 2_f64.powf(zoom + 1.0);
            self.camera.center = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
            self.camera.target_center = self.camera.center;
            self.camera.scale = scale;
            self.camera.target_scale = scale;
            self.dirty = true;
        } else {
            let (min_zoom, max_zoom) = self.map.zoom_range();
            let zoom = (fill_scale.log2() - 1.0).clamp(min_zoom, max_zoom);
            self.zoom_by(zoom - self.zoom(), cursor);
        }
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

    /// Drain decoded tiles, pan, and choose the local tile box.
    pub fn update(&mut self, input: &Input, size: (u32, u32), dt: f64) {
        self.last_size = size;
        if self.map.poll() {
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
        self.camera.pan_by(-step.0, -step.1);
        self.camera.ease(dt);
        self.ensure_stored(size);
    }

    /// Compute the visible tile range at the current camera.
    fn visible_range(&self, size: (u32, u32)) -> Range {
        let tile_zoom = self.map.tile_zoom(self.zoom());
        let n = 1_u32 << tile_zoom;
        let tile_span = 256.0 / 2_f64.powi(i32::from(tile_zoom));
        let (win_w, win_h) = (f64::from(size.0), f64::from(size.1));
        let scale = self.camera.scale;
        let x0_world = self.camera.center.0 - win_w / (2.0 * scale);
        let x1_world = self.camera.center.0 + win_w / (2.0 * scale);
        let y0_world = self.camera.center.1 - win_h / (2.0 * scale);
        let y1_world = self.camera.center.1 + win_h / (2.0 * scale);
        let to_tile =
            |value: f64| -> i64 { (value / tile_span).floor().clamp(0.0, f64::from(n - 1)) as i64 };
        Range {
            z: tile_zoom,
            x0: u32::try_from(to_tile(x0_world)).unwrap_or(0),
            x1: u32::try_from(to_tile(x1_world)).unwrap_or(n - 1),
            y0: u32::try_from(to_tile(y0_world)).unwrap_or(0),
            y1: u32::try_from(to_tile(y1_world)).unwrap_or(n - 1),
        }
    }

    /// Choose the stored tile box and request its tiles when the visible range
    /// leaves it or the tile zoom changes.
    fn ensure_stored(&mut self, size: (u32, u32)) {
        let visible = self.visible_range(size);
        if self.visible != Some(visible) {
            self.visible = Some(visible);
            self.dirty = true;
        }
        if self
            .stored
            .is_some_and(|stored| stored.range.contains(visible))
        {
            return;
        }
        let tile_zoom = visible.z;
        let n = 1_u32 << tile_zoom;
        let tile_span = 256.0 / 2_f64.powi(i32::from(tile_zoom));
        let last = i64::from(n - 1);
        let px0 = u32::try_from((i64::from(visible.x0) - TILE_MARGIN).clamp(0, last)).unwrap_or(0);
        let px1 = u32::try_from((i64::from(visible.x1) + TILE_MARGIN).clamp(0, last)).unwrap_or(0);
        let py0 = u32::try_from((i64::from(visible.y0) - TILE_MARGIN).clamp(0, last)).unwrap_or(0);
        let py1 = u32::try_from((i64::from(visible.y1) + TILE_MARGIN).clamp(0, last)).unwrap_or(0);
        let stored = Stored {
            range: Range {
                z: tile_zoom,
                x0: px0,
                x1: px1,
                y0: py0,
                y1: py1,
            },
            origin: (f64::from(px0) * tile_span, f64::from(py0) * tile_span),
            size: (
                f64::from(px1 - px0 + 1) * tile_span,
                f64::from(py1 - py0 + 1) * tile_span,
            ),
        };
        self.map.request(&stored.range.keys());
        self.stored = Some(stored);
        self.dirty = true;
        self.reset_pass = true;
    }

    /// Rebuild the local display list when the visible range, zoom or a tile
    /// changed.
    fn rebuild(&mut self) {
        let Some(stored) = self.stored else {
            return;
        };
        let Some(visible) = self.visible else {
            return;
        };
        let zoom = self.zoom();
        if !self.dirty && self.built_zoom == Some(zoom) {
            return;
        }
        let keys = visible.keys();
        self.list = Some(self.map.scene(&keys, zoom, stored.origin));
        self.built_zoom = Some(zoom);
        self.dirty = false;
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
        self.ensure_stored(size);
        self.rebuild();
        if self.reset_pass {
            scene_pass.forget();
            self.reset_pass = false;
        }
        let (Some(stored), Some(list)) = (self.stored, self.list.as_ref()) else {
            return;
        };
        let scale = self.camera.scale as f32;
        let center_local = (
            stored.origin.0 + stored.size.0 / 2.0,
            stored.origin.1 + stored.size.1 / 2.0,
        );
        let pan = (
            ((center_local.0 - self.camera.center.0) * self.camera.scale) as f32,
            ((center_local.1 - self.camera.center.1) * self.camera.scale) as f32,
        );
        let frame = region::Frame {
            img: SurfaceSize::new(stored.size.0 as f32, stored.size.1 as f32),
            win: WindowSize::new(win_w as f32, win_h as f32),
            pan: WindowVector::new(pan.0, pan.1),
            scale: region::Scale::uniform(scale),
            angle: 0.0,
        };
        let _ = scene_pass.draw(
            r,
            device,
            queue,
            list,
            Request {
                frame: &frame,
                size,
                fallback: Fallback::LastPaint,
                ahead: [None, None],
                list_box: None,
            },
        );
    }
}

fn shift(input: &Input) -> bool {
    held(input, &[KeyCode::ShiftLeft, KeyCode::ShiftRight])
}

fn held(input: &Input, keys: &[KeyCode]) -> bool {
    keys.iter().any(|key| input.is_key_down(*key))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
