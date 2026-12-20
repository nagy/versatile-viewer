// The casts cross the boundary between f32 window and source units and usize
// indices, and every value here stays far below the f32 exact-integer range, so
// the pedantic cast lints are noise.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // `win_w`/`win_h` and friends are natural paired names in window math.
    clippy::similar_names
)]

//! One viewer value: what it shows, how it frames it and how it draws it.
//!
//! A host owns the window, the surface and the event loop, and builds a
//! [`Viewer`] on its own device; the binary in `main.rs` and
//! `examples/embed_host.rs` are two such hosts.
//!
//! [`Viewer::new`] takes a [`Launch`], because the launch happens before a window
//! exists: a host opens the launch first, creates its window from
//! [`Launch::window_size`], and then builds the viewer on its device.
//!
//! A tiling window manager gives the freshly mapped window its own shape, so the
//! session's first frames draw the clear until the picture of the window a frame
//! measures lands (see [`OPENING_WAIT`]).
//!
//! The input vocabulary is [`Event`], one level above `input::Input`, and three
//! window actions stay with the host through the [`Host`] seam, so the viewer
//! holds no window and no surface.
//!
//! [`Viewer::render`] paints one frame into the texture view the host passes,
//! through `Renderer::render_into`.
//!
//! One frame runs four private stages in order: `open::load` drains pushed
//! content and the loader, `gesture::Gesture::run` maps input to captures and
//! intents, `open::apply_transition` performs any open or mode transition, and
//! `advance::run` moves the view. `compose::draw` then paints the frame.

use std::{
    path::Path,
    sync::mpsc::{Receiver, Sender, channel},
    time::{Duration, Instant},
};

use anyhow::Result;
use vv_core::wake::Wake;
use winit::{
    event::{ElementState, MouseButton},
    keyboard::KeyCode,
};

use crate::{
    DecodedImage,
    blurbg::BlurBg,
    dim::{WinH, WinW},
    display::DisplayPass,
    draw::Vec2,
    grid::Grid,
    input::Input,
    map::Map as MapSource,
    map_view::MapView,
    push,
    push::Push,
    render::Renderer,
    scene_file::Scene,
    surface::{Crop, Size, Surface, View, open_book_surface},
    theme,
    view::{
        Mode, OpenAlign, Prefetch, Ramps, ViewState, ZoomMode, page_glide, pan_drag_speed,
        window_background,
    },
};

mod advance;
mod compose;
mod gesture;
mod open;
mod schedule;

use gesture::Gesture;
use open::Opening;
pub use schedule::{Conditions, FALLBACK_FRAME_INTERVAL, HIDDEN_PAUSE, NextFrame, Schedule};

/// How long a session's first frame waits for the picture its window frames, in
/// seconds.
///
/// A source that lays itself out for the window (a treemap) paints that window on
/// a worker, and one paint is the whole number here: a map of a window a few
/// hundred pixels wide lands in tens of milliseconds.
/// A decode that takes longer is not worth a blank window, so the wait ends and
/// the picture lands on a later frame.
pub const OPENING_WAIT: f64 = 0.5;

/// What the viewer asks of the window its host owns.
///
/// These four calls are the whole platform wall between the viewer and a window:
/// the binary answers them from `winit`.
pub trait Host {
    /// Name the window after the open picture.
    fn set_title(&mut self, title: &str);

    /// Grab the pointer and hide it, so a drag has unbounded travel.
    fn grab_pointer(&mut self);

    /// Give the pointer back and show it again.
    fn release_pointer(&mut self);

    /// Put the pointer at a window point.
    fn place_pointer(&mut self, at: Vec2);
}

/// One input event, free of any window handle.
///
/// A repeat is not an edge: a one-shot action reads only a press that is not one.
/// A synthetic press is not an edge either: it names a key that was down before
/// this window had the focus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    /// A key went down or came up, with the character it typed, if any.
    Key {
        /// The physical key.
        key: KeyCode,
        /// Down or up.
        state: ElementState,
        /// The platform repeated the press.
        repeat: bool,
        /// The platform replayed a key that was already down.
        ///
        /// X emits such a press for every held key when the window gains the focus,
        /// so a window manager that holds its own shortcut key at the switch never
        /// starts a motion here.
        synthetic: bool,
        /// The character the press produced.
        text: Option<char>,
    },
    /// The pointer is at this window point, in physical pixels.
    Pointer(Vec2),
    /// The raw device travel since the last event, in device counts.
    Travel(Vec2),
    /// A mouse button went down or came up.
    Button {
        /// The button.
        button: MouseButton,
        /// Down or up.
        state: ElementState,
    },
    /// The wheel moved by this many notches, positive away from the user.
    Wheel(f32),
    /// The window gained or lost the keyboard focus.
    Focus(bool),
}

/// What the launch decided before a window existed.
///
/// The command line, the directory listing and, for a single file, the decode all
/// run here, and the GPU work waits for [`Viewer::new`], because a texture needs a
/// device.
pub struct Launch {
    /// The pane draws no grid, so the launch opens the image view alone.
    shows_grid: bool,
    /// The grid of a directory launch, or the one-cell grid behind a document.
    grid: Option<Grid>,
    /// The decoded picture of a single-file launch.
    decoded: Option<DecodedImage>,
    /// The plane and the list of a scene-file launch, which paints with no
    /// raster at all.
    scene: Option<Scene>,
    /// The surface of a single-file launch, kept when it can repaint a region.
    source: Option<std::sync::Arc<dyn Surface>>,
    /// The part of the plane a fresh open frames.
    open_box: Option<Size>,
    /// The tiny blurred background of a single-file launch.
    blur: Option<DecodedImage>,
    /// The launch starts in the image view.
    single_plane: bool,
    /// The window the launch asks for, in physical pixels.
    win0: (u32, u32),
    /// The title that both views start from.
    title: String,
    /// The label of what shows, for a status report: the path, or the memory
    /// label of a blank launch.
    label: String,
    /// The file-backed vector map of a `.pmtiles` launch, or `None` for a picture.
    map: Option<MapSource>,
}

impl Launch {
    /// A launch that opens no source at all.
    ///
    /// A caller that pushes its own content (`vv --mcp` with no path) starts here:
    /// the window opens at the default size, the pane clears to the session's
    /// window background, and the first [`Push`] fills it.
    #[must_use]
    pub fn blank(shows_grid: bool) -> Self {
        Self {
            shows_grid,
            grid: None,
            decoded: None,
            scene: None,
            source: None,
            open_box: None,
            blur: None,
            single_plane: false,
            win0: (1024, 768),
            title: format!("{}{SEP}{APP}", crate::push::MEMORY_LABEL),
            label: crate::push::MEMORY_LABEL.to_owned(),
            map: None,
        }
    }

    /// Open the scene document the command line names.
    ///
    /// A scene document is a plane and a display list that a producer in another
    /// process wrote (see [`crate::scene_file`]), so this launch decodes nothing
    /// and keeps no surface: the list *is* the picture, and a plane with no raster
    /// behind it has nothing to repaint.
    /// The window keeps the default size, because the extent is in the units the
    /// producer's own list is written in.
    ///
    /// # Errors
    ///
    /// Returns the read error of the document: a missing file, bytes that are not a
    /// scene, another version, or an extent no fit can frame.
    pub fn scene(path: &Path, shows_grid: bool) -> Result<Self> {
        let scene = Scene::read(path)
            .map_err(|err| anyhow::anyhow!("{path}: {err}", path = path.display()))?;
        Ok(Self {
            shows_grid,
            grid: None,
            decoded: None,
            scene: Some(scene),
            source: None,
            open_box: None,
            blur: None,
            single_plane: true,
            win0: (1024, 768),
            title: open::image_title(path),
            label: path.display().to_string(),
            map: None,
        })
    }

    /// Open the path the command line names, or a path a host names.
    ///
    /// `shows_grid` is the pane policy: a window that draws the grid keeps it behind
    /// the image view for `ESC`, and a host pane draws the image view only.
    ///
    /// # Errors
    ///
    /// The listing error of a directory, the open error of a source, or an error
    /// naming a path that is neither.
    pub fn open(path: &Path, shows_grid: bool) -> Result<Self> {
        Self::open_with_style(path, shows_grid, None)
    }

    /// Open `path`, naming the style file a `PMTiles` map should use.
    ///
    /// # Errors
    ///
    /// The same errors [`Launch::open`] answers, plus a missing or malformed
    /// style for a `PMTiles` archive.
    pub fn open_with_style(path: &Path, shows_grid: bool, style: Option<&Path>) -> Result<Self> {
        if path.is_file() && crate::pmtiles::is_pmtiles(path) {
            let map = MapSource::open(path, style)
                .map_err(|err| anyhow::anyhow!("{}: {err}", path.display()))?;
            return Ok(Self {
                shows_grid,
                grid: None,
                decoded: None,
                scene: None,
                source: None,
                open_box: None,
                blur: None,
                single_plane: false,
                win0: (1024, 768),
                title: open::image_title(path),
                label: path.display().to_string(),
                map: Some(map),
            });
        }
        // Directory launch: list the directory before opening the window, so the
        // title shows the image count. Single-file launch: open the surface now.
        // A file launch builds no grid: it would hold that one file, and a grid of
        // one cell is no place to go back to (see `open::grid_behind`), so a
        // document opens as a book (see `book.rs`) with `ESC` inert like a picture.
        let mut book = false;
        let (grid, single_surface) = if path.is_dir() {
            (Some(Grid::from_dir(path)?), None)
        } else if path.is_file() {
            // One entry opens a file, here and over MCP alike (`Push::Path`). A
            // wrapped book answers its spreads and a plain surface answers none,
            // which is the whole test the launch makes.
            let surface: std::sync::Arc<dyn Surface> = open_book_surface(path)?.into();
            book = surface.spread_count() > 0;
            (None, Some(surface))
        } else {
            anyhow::bail!("no such file or directory: {}", path.display());
        };
        let single_plane = single_surface.is_some();

        // A single-plane launch renders before the window exists, so the window can
        // be sized to the picture, and a directory launch decodes nothing here.
        // A book renders nothing: its one plane holds every page, so a scale-1.0
        // render costs one page render per page, and it keeps the default window
        // size anyway. The open stage starts a loader for it instead.
        let decoded = match (single_plane, book, single_surface.as_ref()) {
            (true, false, Some(surface)) => Some(surface.render(View::whole(0, 1.0))?),
            _ => None,
        };
        // The box the launch frames: a book names its first spread, so the cover
        // page shows whole, and every other source frames its whole plane.
        let open_box = single_surface
            .as_ref()
            .and_then(|surface| surface.open_box(0));
        // Only a source that can render a sharper picture of the same plane keeps
        // its handle.
        let source = if single_plane
            && single_surface
                .as_ref()
                .is_some_and(|surface| surface.can_refine())
        {
            single_surface
        } else {
            None
        };
        // The blur computes while the RGBA buffer still exists, so the window
        // uploads it once.
        let blur = match (&decoded, crate::blurbg::Config::from_env_if_enabled()) {
            (Some(image), Some(config)) => Some(config.blur(image)),
            _ => None,
        };
        // A book keeps the default size, because its canvas can stand taller than
        // any texture and wider than any screen.
        let win0 = decoded
            .as_ref()
            .filter(|_| !book)
            .map_or((1024, 768), |image| {
                (image.width().raw().max(1), image.height().raw().max(1))
            });
        let title = open::window_title(path, grid.as_ref().filter(|_| !single_plane));
        Ok(Self {
            shows_grid,
            grid,
            decoded,
            scene: None,
            source,
            open_box,
            blur,
            single_plane,
            win0,
            title,
            label: path.display().to_string(),
            map: None,
        })
    }

    /// The window size the picture asks for, in physical pixels.
    ///
    /// A host creates its window at this size before it builds the viewer, so a
    /// picture opens the size it is, and a directory opens at 1024x768.
    #[must_use]
    pub const fn window_size(&self) -> (u32, u32) {
        self.win0
    }

    /// The title the window starts with.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }
}

/// The window title pieces shared by both launch modes.
const SEP: &str = " \u{2013} ";
const APP: &str = "versatile-viewer";

/// The viewer: the pipeline, the two views and the latches of the frame loop.
///
/// Everything here needs a device and nothing needs a window: the host owns the
/// window, the surface and the event loop, and it answers the four [`Host`] calls.
#[allow(clippy::struct_excessive_bools)]
pub struct Viewer {
    // --- the host's device ---
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    /// The display-list pass, and the build of one a worker is running.
    ///
    /// Vello compiles its compute pipelines when the pass is built, so a run that
    /// shows only pictures never pays for it.
    scene_pass: DisplayPass,

    // --- what the viewer shows ---
    st: ViewState,
    grid: Option<Grid>,
    /// The vector map when this run opened a `PMTiles` archive.
    map: Option<MapView>,
    /// The map title on screen, so the host is renamed only when it moves.
    map_title: Option<String>,
    /// The host window's scale factor, in physical pixels per logical pixel.
    scale_factor: f64,
    /// The pane draws no grid, so `ESC` and `Enter` never leave the image view.
    shows_grid: bool,
    /// The viewer reads the keys, or the host owns them (see
    /// [`Viewer::set_keys`]).
    ///
    /// A host that drives its own input policy takes the keys, and then no key
    /// enters `input`, so every gesture a key starts stays off. The pointer, the
    /// buttons, the wheel and the focus reach the view either way.
    keys: bool,
    /// Whether `Shift+T` has recolored every picture.
    ///
    /// The theme is a shader uniform and never a pixel, so flipping this costs one
    /// uniform write and no decode (see [`vv_core::theme`]).
    recolor: bool,
    /// Whether the desktop preferred a dark appearance when the viewer opened.
    dark: bool,

    // --- input ---
    input: Input,
    /// Every gesture that holds the captured pointer and the input latches.
    gesture: Gesture,

    // --- frame-loop latches ---
    /// The grid entry whose title the window shows now.
    title_open_id: Option<u64>,
    /// The picture [`ViewState::picture_gen`] counted when the display pass last
    /// saw it, so a frame that finds another one tells the pass to drop the paint
    /// it holds (see [`DisplayPass::forget`]).
    painted_gen: u64,
    /// Set when the viewer exits entirely.
    quit: bool,
    /// The previous frame's window size, for the resize detection.
    last_win: Option<(f32, f32)>,
    /// Set while the session's first picture is still landing.
    ///
    /// The plane on screen measures the window the launch guessed, and a window
    /// manager has already moved that one (a tiling manager gives the freshly
    /// mapped window its own shape), so a frame drawn before the real picture lands
    /// shows it squashed, or shows the thumbnail of the picture that is still
    /// decoding.
    /// The latch clears on the first frame that holds a picture of the plane it
    /// frames — a list it drew or a raster paint of it (see
    /// [`ViewState::holds_plane_paint`]) — on a launch that draws its grid, and at
    /// [`OPENING_WAIT`].
    opening: bool,
    /// How far one unit of raw device travel moves the picture in a drag.
    ///
    /// `VV_PAN_DRAG_SPEED` sets it once at launch (see [`pan_drag_speed`]).
    pan_drag_speed: f32,
    /// The ease of a page step, or `None` for a step that lands at once.
    ///
    /// `VV_PAGE_GLIDE` sets it once at launch (see [`page_glide`]).
    page_glide: Option<f32>,

    /// The title the host starts its window with, which the image view falls
    /// back to.
    launch_title: String,

    // --- pushed content ---
    /// The plane count of what shows, for a status report (0 when nothing shows).
    planes: usize,
    /// The label of what shows: the path of the launch, or `mcp` for pushed bytes.
    label: String,
    /// The pictures a caller outside the process pushed, as its worker sends them.
    pushed_tx: Sender<open::Pushed>,
    /// The same channel, as the frame loop drains it.
    pushed_rx: Receiver<open::Pushed>,

    // --- clock ---
    /// The seconds since the viewer started, summed from the frame times the host
    /// reports.
    elapsed: f64,
    /// The last frame was the first at a new window size.
    ///
    /// Resize work is deferred to the next frame: `refresh_plane` waits out a
    /// drag and a display-list pass places its old paint for the moving window.
    /// The host asks for that next frame at once, even when nothing else is
    /// animating.
    resize_followup: bool,
    /// The callback every async worker calls when its answer is ready.
    wake: Wake,
}

/// The window and time facts of one frame, shared by its stages.
pub(super) struct FrameCtx {
    pub(super) size: (u32, u32),
    pub(super) win_w: f32,
    pub(super) win_h: f32,
    pub(super) debug: bool,
    pub(super) frame_started: Option<Instant>,
    pub(super) resized: bool,
    pub(super) plane_moved: bool,
}

impl FrameCtx {
    pub(super) fn win(&self) -> Vec2 {
        Vec2::new(self.win_w, self.win_h)
    }
}

impl Viewer {
    /// Build the pipeline on the host's device and upload the launch frame.
    ///
    /// `size` is the pane the host draws into, in physical pixels.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        max_texture_side: u32,
        launch: Launch,
        size: (u32, u32),
    ) -> Self {
        let renderer = Renderer::new(&device, &queue, format, max_texture_side);
        let (crop_tx, crop_rx) = channel();
        let launch_title = launch.title.clone();
        let label = launch.label.clone();
        let (pushed_tx, pushed_rx) = channel();
        let wake = Wake::default();
        let mut viewer = Self {
            device,
            queue,
            renderer,
            st: ViewState {
                mode: if launch.single_plane {
                    Mode::Image
                } else {
                    Mode::Grid
                },
                open_id: None,
                view_from_grid: None,
                view_tex: None,
                view_loading: false,
                img: Size { w: 0.0, h: 0.0 },
                zoom: ZoomMode::FitDown,
                pan: Vec2::ZERO,
                target_pan: Vec2::ZERO,
                view_scale: None,
                alt_zoom: 1.0,
                alt_zoom_target: 1.0,
                viewport: None,
                zoom_anchor: None,
                angle: 0.0,
                pivot: None,
                selection: None,
                ramps: Ramps::default(),
                pixelated: false,
                loader: None,
                blur_bg: BlurBg::from_env_if_enabled(),
                source: None,
                source_plane: 0,
                loader_plane: None,
                plane_stale: false,
                list_drawn: false,
                open_box: None,
                cell_box: None,
                open_align: OpenAlign::Free,
                spread_glide: None,
                prefetch: Prefetch::Idle,
                prefetch_seq: 0,
                crop: None,
                crop_pending: false,
                crop_gen: 0,
                picture_gen: 0,
                crop_seen: None,
                crop_quiet_at: Instant::now(),
                crop_tx,
                crop_rx,
                wake: wake.clone(),
                scene: None,
                scene_box: None,
                asked_box: None,
                scene_wanted: false,
                scene_pending: false,
            },
            scene_pass: DisplayPass::with_wake(wake.clone()),
            grid: None,
            map: None,
            map_title: None,
            scale_factor: 1.0,
            shows_grid: launch.shows_grid,
            keys: true,
            input: Input::default(),
            gesture: Gesture::new(),
            title_open_id: None,
            painted_gen: 0,
            recolor: false,
            dark: theme::system_prefers_dark(),
            quit: false,
            last_win: None,
            opening: true,
            pan_drag_speed: pan_drag_speed(),
            page_glide: page_glide(),
            launch_title,
            planes: 0,
            label,
            pushed_tx,
            pushed_rx,
            elapsed: 0.0,
            resize_followup: false,
            wake,
        };
        viewer.start_launch(launch, size);
        viewer
    }

    /// Tell the viewer the host window's scale factor, in physical pixels per
    /// logical pixel.
    ///
    /// Map label sizes and their pixel metrics scale by it, so a `HiDPI` display
    /// keeps the style's logical text size. A value below 1.0 stays at the
    /// style's logical size. A host calls this with its window's factor after
    /// construction and again when the window moves to a display of another
    /// factor.
    pub fn set_scale_factor(&mut self, factor: f64) {
        let factor = if factor.is_finite() {
            factor.max(1.0)
        } else {
            1.0
        };
        self.scale_factor = factor;
        if let Some(map) = self.map.as_mut() {
            map.set_scale_factor(factor);
        }
    }

    /// Install the callback every async worker calls when its answer is ready.
    ///
    /// The host wakes its event loop there and asks for one frame. A host with
    /// no event loop leaves the callback unset, and workers stay polled through
    /// [`Viewer::render`].
    pub fn set_wake(&self, callback: impl Fn() + Send + Sync + 'static) {
        self.wake.set(callback);
    }

    /// Whether a cursor move can change the picture.
    ///
    /// The free-pointer `v` region drag reads the pointer position each frame;
    /// the captured gestures read raw travel instead. A hover over a still
    /// window therefore asks for no frame.
    #[must_use]
    pub fn needs_pointer_moves(&self) -> bool {
        self.gesture.region_drag.is_some()
            || self.gesture.capture.pending_restore.is_some()
            || (self.st.mode == Mode::Grid && self.grid.as_ref().is_some_and(Grid::is_dragging))
    }

    /// Whether raw pointer travel can change the picture.
    #[must_use]
    pub fn needs_travel(&self) -> bool {
        self.gesture.capture.pointer_captured
    }

    /// Whether the next frame has to advance an ease, a ramp, a repeat or a
    /// fade even when no event arrives.
    #[must_use]
    pub fn needs_continuous(&self) -> bool {
        if self.quit {
            return false;
        }
        if self.st.mode != Mode::Map && self.st.blur_bg.as_ref().is_some_and(BlurBg::is_animating) {
            return true;
        }
        if self.gesture.capture.pending_restore.is_some() {
            return true;
        }
        if let Some(map) = self.map.as_ref() {
            return map.is_animating(&self.input);
        }
        if self.st.mode != Mode::Image {
            return false;
        }
        self.image_nav_held()
            || self
                .last_win
                .is_some_and(|win| self.st.is_animating(Vec2::new(win.0, win.1)))
    }

    /// Whether a held key or mouse button drives a continuous image motion.
    fn image_nav_held(&self) -> bool {
        const KEYS: [KeyCode; 16] = [
            KeyCode::KeyH,
            KeyCode::KeyJ,
            KeyCode::KeyK,
            KeyCode::KeyL,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::KeyN,
            KeyCode::KeyP,
            KeyCode::Backspace,
            KeyCode::Space,
            KeyCode::Equal,
            KeyCode::NumpadAdd,
            KeyCode::Minus,
            KeyCode::NumpadSubtract,
        ];
        KEYS.iter().any(|&key| self.input.is_key_down(key))
            || self
                .gesture
                .zoom_keys
                .zoom_in_key()
                .is_some_and(|key| self.input.is_key_down(key))
            || self
                .gesture
                .zoom_keys
                .zoom_out_key()
                .is_some_and(|key| self.input.is_key_down(key))
            || [
                MouseButton::Back,
                MouseButton::Forward,
                MouseButton::Other(8),
                MouseButton::Other(9),
            ]
            .iter()
            .any(|&button| self.input.is_button_down(button))
    }

    /// The next wall-clock instant a timer-driven frame is due, or `None` when
    /// the host can sleep until an event or a worker wake arrives.
    #[must_use]
    pub fn next_deadline(&self) -> Option<Instant> {
        let now = Instant::now();
        let mut next: Option<Instant> = self.resize_followup.then_some(now);
        if self.opening {
            let remaining = OPENING_WAIT - self.elapsed;
            if remaining > 0.0 {
                next = Some(now + Duration::from_secs_f64(remaining));
            }
        }
        if self.st.mode == Mode::Image
            && let Some((w, h)) = self.last_win
        {
            let crop = self.st.crop_deadline(now, Vec2::new(w, h));
            if let Some(crop) = crop {
                next = Some(next.map_or(crop, |deadline| deadline.min(crop)));
            }
        }
        next
    }

    /// Hand the viewer's own keys to the host, or take them back.
    ///
    /// A host that runs its own key bindings calls this once after
    /// [`Viewer::new`]: every key event is then dropped before the input layer, so
    /// the viewer's `f`, `W`, `E`, `T`, `r`, `v`, arrows and `q` start nothing,
    /// while the pointer, the buttons, the wheel and the focus keep reaching the
    /// view.
    /// A hold captured before the call stays until its release, which the viewer
    /// still reads.
    pub const fn set_keys(&mut self, on: bool) {
        self.keys = on;
    }

    /// Take one input event.
    ///
    /// The window actions a lost focus needs arrive through `host`, so a host that
    /// moves the keyboard away mid-drag cannot strand a capture.
    pub fn handle_event(&mut self, event: Event, host: &mut dyn Host) {
        match event {
            // A host that took the keys drops them before the input layer, so
            // no held state and no press edge exists for the frame to read.
            Event::Key { .. } if !self.keys => {}
            Event::Key {
                key,
                state,
                repeat,
                synthetic,
                text,
            } => self.input.key(key, state, repeat, synthetic, text),
            Event::Pointer(position) => self.input.cursor(position),
            Event::Travel(delta) => self.input.motion(delta),
            Event::Button { button, state } => self.input.button(button, state),
            Event::Wheel(notches) => self.input.wheel_lines(notches),
            Event::Focus(false) => self.forget_focus(host),
            Event::Focus(true) => {}
        }
    }

    /// Drop every held key, button and drag, and give the pointer back.
    ///
    /// A lost focus never delivers the releases, so a hold would otherwise stay on
    /// after the window came back, and a pointer restore in flight is dropped with
    /// the rest: the warp would move the pointer over the window that took the
    /// focus.
    fn forget_focus(&mut self, host: &mut dyn Host) {
        self.input.forget_held();
        self.input.capture(false);
        self.gesture.forget_focus();
        host.release_pointer();
    }

    /// Advance every ease and paint one frame into `target`.
    ///
    /// `size` is the pane the host draws into, in physical pixels, and `dt` the
    /// seconds since the previous frame. The viewer sums those into its own clock,
    /// so a host owns the clock and the viewer owns the eases.
    ///
    /// # Errors
    ///
    /// The open error of a source that failed mid-frame, which a host with a grid
    /// to fall back to handles by staying on the grid.
    pub fn render(
        &mut self,
        host: &mut dyn Host,
        target: &wgpu::TextureView,
        size: (u32, u32),
        dt: f32,
    ) -> Result<()> {
        self.elapsed += f64::from(dt);
        self.renderer.begin(&self.queue, size);
        self.renderer
            .set_clear(window_background(self.dark, self.recolor));
        // The theme is one uniform, written only when the flag moved, so a
        // frame that changed nothing costs nothing.
        self.renderer
            .set_theme(&self.queue, self.recolor.then_some(theme::THEME));
        let result = self.frame(host, size, dt);
        self.renderer.render_into(&self.device, &self.queue, target);
        // The frame edges belong to one frame: the held state and the pointer stay,
        // the pressed, released, typed and travel sets start empty.
        self.input.begin_frame();
        result
    }

    /// Open another source and show it in the pane.
    ///
    /// A host path, and later an MCP tool, calls this. The launch policy is the
    /// pane's own.
    ///
    /// # Errors
    ///
    /// The same errors [`Launch::open`] answers.
    pub fn open(&mut self, path: &Path, size: (u32, u32)) -> Result<()> {
        let launch = Launch::open(path, self.shows_grid)?;
        self.st.loader = None;
        self.st.close_crop();
        self.grid = None;
        self.st.mode = Mode::Grid;
        self.map = None;
        self.map_title = None;
        self.start_launch(launch, size);
        Ok(())
    }

    /// Take one request from a caller outside the process.
    ///
    /// A [`Push::Status`] and a [`Push::Clear`] answer on this thread, because they
    /// read or reset state the frame loop owns.
    /// A picture opens on a worker, so the frame loop never waits on a decode, and
    /// the worker owns the reply, so a caller reads the decode error of the picture
    /// it pushed.
    pub fn accept(&mut self, push: Push) {
        match push {
            Push::Status { reply } => {
                let _ = reply.send(self.status());
            }
            Push::Clear { reply } => {
                self.clear();
                let _ = reply.send(self.status());
            }
            Push::Bytes { data, reply } => {
                self.push_async(reply, Opening::Bytes(data));
            }
            Push::Path { path, reply } => self.push_async(reply, Opening::Path(path)),
            Push::Scene { scene, reply } => {
                let _ = reply.send(Ok(self.install_scene(scene)));
            }
        }
    }

    /// Install a plane and a display list a caller built outside the process.
    ///
    /// This is the push half of a scene document: the list is the picture, so
    /// nothing decodes and nothing uploads, and a picture the view held is dropped
    /// whole, which is what a pushed picture does to a list.
    /// A frame the display pass refuses keeps the paint the pass already made: a
    /// plane with no raster behind it has no fallback to paint (see
    /// `display::Fallback`).
    pub fn install_scene(&mut self, scene: Scene) -> crate::push::Shown {
        self.show_scene(scene);
        // The label names the wire, the way a pushed picture does.
        push::MEMORY_LABEL.clone_into(&mut self.label);
        crate::push::Shown {
            planes: self.planes,
            width: self.st.img.w,
            height: self.st.img.h,
        }
    }

    /// What the view holds now, for a status report.
    #[must_use]
    pub fn status(&self) -> push::Status {
        push::Status {
            grid: self.st.mode == Mode::Grid,
            planes: self.planes,
            source: self.label.clone(),
            width: self.st.img.w,
            height: self.st.img.h,
            scale: self.st.view_scale,
            visible: self.visible(),
        }
    }

    /// The box of the open plane the window shows, in surface units.
    ///
    /// One frame answers the same mapping the draw reads, so the box names what the
    /// window covers and not what a caller re-derives from a window size and a fit
    /// it computes itself.
    /// The box is not clamped into the plane, because a window may show the space
    /// past an edge of it.
    /// `None` before the first frame measures the pane, and while the view names no
    /// plane the frame can draw.
    #[must_use]
    pub fn visible(&self) -> Option<Crop> {
        let (win_w, win_h) = self.last_win?;
        Some(self.st.frame(Vec2::new(win_w, win_h))?.shown(0.0))
    }

    /// The size of the open plane, in surface units.
    ///
    /// A raster source measures its picture in pixels and a document measures its
    /// plane in its own units, so a scene document answers the extent its producer
    /// stated, which need not be a pixel count.
    #[must_use]
    pub fn image_size(&self) -> (u32, u32) {
        (
            self.st.img.w.round().max(0.0) as u32,
            self.st.img.h.round().max(0.0) as u32,
        )
    }

    /// Did the viewer ask to exit?
    #[must_use]
    pub const fn quit(&self) -> bool {
        self.quit
    }

    /// Whether the last frame drew the open source's display list.
    ///
    /// The pass that draws it is built on a worker the first time a list arrives,
    /// and a frame before it lands paints the raster instead, so a host reads this
    /// to know which of the two the last frame showed.
    #[must_use]
    pub fn listed(&self) -> bool {
        self.st.list_drawn
    }

    /// The title of the open picture, for a host that names its window.
    ///
    /// None while the grid is the open view: a host then keeps the launch title.
    #[must_use]
    pub fn title(&self) -> Option<String> {
        let id = self.st.open_id?;
        let grid = self.grid.as_ref()?;
        let entry = grid.entries.iter().find(|entry| entry.id == id)?;
        Some(open::image_title(entry.source.path()))
    }

    /// Run the frame: read the input, advance every ease and fill the batch.
    fn frame(&mut self, host: &mut dyn Host, size: (u32, u32), dt: f32) -> Result<()> {
        let debug = tracing::enabled!(tracing::Level::DEBUG);
        let (win_w, win_h) = (size.0 as f32, size.1 as f32);
        let frame_started = compose::begin(&self.input, dt, debug);
        let mut ctx = FrameCtx {
            size,
            win_w,
            win_h,
            debug,
            frame_started,
            resized: false,
            plane_moved: false,
        };
        self.load(host, &mut ctx)?;

        let shift = self.input.is_key_down(KeyCode::ShiftLeft)
            || self.input.is_key_down(KeyCode::ShiftRight);
        let win = ctx.win();
        let gesture_ctx = gesture::Context {
            win,
            elapsed: self.elapsed,
            shift,
            debug,
            pan_drag_speed: self.pan_drag_speed,
            shows_grid: self.shows_grid,
        };
        let outcome = if let Some(map) = self.map.as_mut() {
            gesture::run_map(map, &mut self.input, &mut self.gesture, host, &gesture_ctx)
        } else {
            self.gesture.run(
                &mut self.input,
                &self.st,
                &mut self.grid,
                host,
                &gesture_ctx,
            )
        };
        if outcome.recolor_toggle {
            self.recolor = !self.recolor;
            if let Some(map) = self.map.as_mut() {
                let dark = !map.is_dark();
                map.set_dark(dark);
            }
            tracing::debug!(on = self.recolor, "recolor toggled");
        }
        advance::apply_gesture(&mut self.st, &outcome, win);
        self.apply_transition(host, &outcome, (WinW::new(win_w), WinH::new(win_h)));
        if let Some(map) = self.map.as_mut() {
            advance::run_map(map, &self.input, ctx.size, dt);
            self.update_map_title(host);
        } else if outcome.was_image {
            let advance = advance::Context {
                win,
                dt,
                resized: ctx.resized,
                plane_moved: ctx.plane_moved,
                shift,
                pan_drag_speed: self.pan_drag_speed,
                page_glide: self.page_glide,
            };
            let advanced = advance::run(
                &mut self.st,
                &mut self.input,
                &mut self.gesture,
                host,
                &advance,
                &outcome,
            );
            if advanced.prefetch_spread {
                self.st.prefetch_spread(win, &self.renderer.uploader());
            }
        }
        compose::draw(self, &ctx);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Launch;

    /// The message names the file, because a reader of one failed launch has
    /// nothing else to go on.
    #[test]
    fn a_broken_scene_file_fails_the_launch() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let path = dir.path().join("scene.json");
        let later = r#"{ "version": 3, "plane": { "width": 1.0, "height": 1.0 },
                        "primitives": [] }"#;
        std::fs::write(&path, later).expect("the document writes");
        let err = Launch::scene(&path, false)
            .err()
            .expect("version 3 is not read here");
        let said = err.to_string();
        assert!(said.contains("version 3"), "{said}");
        assert!(said.contains("scene.json"), "{said}");
        // A file that is not there fails the same way, before a window exists.
        let missing = dir.path().join("nope.json");
        let err = Launch::scene(&missing, false)
            .err()
            .expect("no such document");
        assert!(err.to_string().contains("nope.json"), "{err}");
    }

    #[test]
    fn a_scene_file_launches_the_default_window() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let path = dir.path().join("scene.json");
        let document = r#"{ "version": 1, "plane": { "width": 4000.0, "height": 600.0 },
                            "primitives": [] }"#;
        std::fs::write(&path, document).expect("the document writes");
        let launch = Launch::scene(&path, false).expect("the document reads");
        assert_eq!(launch.window_size(), (1024, 768));
        assert!(
            launch.title().contains("scene.json"),
            "the title names the file: {}",
            launch.title()
        );
        assert!(
            launch.title().ends_with("versatile-viewer"),
            "and the title keeps the application name: {}",
            launch.title()
        );
    }
}
