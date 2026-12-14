// The casts cross the boundary between f32 window and source units and usize
// indices, and every value here stays far below the f32 exact-integer range, so
// the pedantic cast lints are noise.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // win_w/win_h and friends are natural paired names in window math.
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

use std::{
    borrow::Cow,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{Receiver, Sender, channel},
    },
    time::Instant,
};

use anyhow::{Result, bail};
use winit::{
    event::{ElementState, MouseButton},
    keyboard::KeyCode,
};

use crate::{
    DecodedImage, TAP_SLACK,
    blurbg::{self, BlurBg},
    dim::{self, PreviewPx, WinH, WinW},
    display::{DisplayPass, Fallback, Request},
    draw::{Color, Vec2},
    grid::{DecodeFailure, Grid, GridAction, Plan},
    input::Input,
    keyrepeat::{self, RepeatState},
    loader::{DecodeMsg, Loader},
    ms_since,
    push::{self, Push, Shown},
    region_sel,
    render::Renderer,
    rotate,
    scene_file::Scene,
    surface::{Crop, Size, Surface, View, open_book_surface, open_bytes},
    texture::Texture,
    theme,
    view::{
        ALT_ZOOM_STEP, BACKGROUND, CropState, EASE_TIME, Mode, NavKeys, OpenAlign, PAN_RATE,
        Prefetch, ROTATE_DRAG_SPAN, ROTATE_DRAG_SPEED, Ramps, ViewState, ZOOM_ANCHOR_DRIFT,
        ZOOM_DRAG_SPAN, ZOOM_DRAG_SPEED, ZOOM_IN, ZOOM_OUT, ZoomMode, aim_fill_pan, attach_blur_bg,
        draw_cell, draw_patch, draw_selection, draw_turned, keep_pivot, page_glide, pan_drag_speed,
        patch_covers, plane_drawn_at, put_back_view, read_nav_mouse, same_plane, selection_rect,
        show_entry, view_filter,
    },
    zoomkeys::TypedKeys,
};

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

/// Grab the pointer and hide it, so a drag has unbounded travel.
///
/// The grab is the host's call and the capture is the input layer's state, so the
/// two move together here and a caller cannot set one without the other.
fn grab_pointer(input: &mut Input, host: &mut dyn Host) {
    host.grab_pointer();
    input.capture(true);
}

/// Give the pointer back and show it again.
fn release_pointer(input: &mut Input, host: &mut dyn Host) {
    host.release_pointer();
    input.capture(false);
}

/// Put the pointer at a window point.
///
/// The logical pointer follows at once, so the next frame reads the spot the warp
/// sent it to.
fn place_pointer(input: &mut Input, host: &mut dyn Host, at: Vec2) {
    host.place_pointer(at);
    input.set_cursor(at);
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
    source: Option<Arc<dyn Surface>>,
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
}

impl Launch {
    /// A launch that opens no source at all.
    ///
    /// A caller that pushes its own content (`vv --mcp` with no path) starts here:
    /// the window opens at the default size, the pane clears to [`BACKGROUND`], and
    /// the first [`Push`](crate::push::Push) fills it.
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
            title: image_title(path),
            label: path.display().to_string(),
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
        // Directory launch: list the directory before opening the window, so the
        // title shows the image count. Single-file launch: open the surface now.
        // A file launch builds no grid: it would hold that one file, and a grid of
        // one cell is no place to go back to (see `Viewer::grid_behind`), so a
        // document opens as a book (see `book.rs`) with `ESC` inert like a picture.
        let mut book = false;
        let (grid, single_surface) = if path.is_dir() {
            (Some(Grid::from_dir(path)?), None)
        } else if path.is_file() {
            // One entry opens a file, here and over MCP alike (`Push::Path`). A
            // wrapped book answers its spreads and a plain surface answers none,
            // which is the whole test the launch makes.
            let surface: Arc<dyn Surface> = open_book_surface(path)?.into();
            book = surface.spread_count() > 0;
            (None, Some(surface))
        } else {
            bail!("no such file or directory: {}", path.display());
        };
        let single_plane = single_surface.is_some();

        // A single-plane launch renders before the window exists, so the window can
        // be sized to the picture, and a directory launch decodes nothing here.
        // A book renders nothing: its one plane holds every page, so a scale-1.0
        // render costs one page render per page, and it keeps the default window
        // size anyway. [`Viewer::start_launch`] starts a loader for it instead.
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
        let blur = match (&decoded, blurbg::Config::from_env_if_enabled()) {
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
        let title = window_title(path, grid.as_ref().filter(|_| !single_plane));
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

/// The entry a launch opens before the user presses anything, if any.
///
/// A window that draws the grid opens the only entry of a one-image directory and
/// shows the grid otherwise, so `ESC` has somewhere to go. That one entry has no
/// grid mode to return to, because a grid of one cell shows the picture the
/// window already shows. A host pane draws the image view only, and a document
/// launch already carries its picture.
const fn open_initial(shows_grid: bool, single_plane: bool, entries: usize) -> Option<usize> {
    if single_plane || entries == 0 {
        return None;
    }
    if shows_grid && entries != 1 {
        return None;
    }
    Some(0)
}

/// The entry a navigation step lands on, or `None` when it stays where it is.
///
/// A jump to the entry already open is no navigation: running the open path again
/// would drop its source and display list, then build both again, which reads as a
/// blink.
fn navigation_target(cur: usize, delta: i64, entries: usize) -> Option<usize> {
    let target = cur as i128 + i128::from(delta);
    (target >= 0 && target < entries as i128 && target != cur as i128).then_some(target as usize)
}

/// The window title pieces shared by both launch modes.
const SEP: &str = " \u{2013} ";
const APP: &str = "versatile-viewer";

/// A path with `$HOME` collapsed to `~`.
fn tilde_path(path: &Path) -> String {
    if let Some(home) = std::env::var_os("HOME") {
        let home = Path::new(&home);
        // Skip the pathological HOME=/ case (everything collapses) and
        // an unset-but-empty value.
        if home.as_os_str().is_empty() || home == Path::new("/") {
            return path.display().to_string();
        }
        if let Ok(rest) = path.strip_prefix(home) {
            // `strip_prefix` yields a relative remainder ("pics"), so the separator
            // goes back, and a path equal to `$HOME` maps to plain "~".
            return if rest.as_os_str().is_empty() {
                "~".to_string()
            } else {
                format!("~/{rest}", rest = rest.display())
            };
        }
    }
    path.display().to_string()
}

/// The title for the image view of a single file: name, dir, app.
fn image_title(img_path: &Path) -> String {
    let abs = fs::canonicalize(img_path).unwrap_or_else(|_| img_path.to_path_buf());
    let file = abs.file_name().map_or_else(
        || abs.display().to_string(),
        |f| f.to_string_lossy().into_owned(),
    );
    let dir = abs.parent().unwrap_or(Path::new("/"));
    format!("{file}{SEP}{}{SEP}{APP}", tilde_path(dir))
}

/// The title for the grid over a directory with `n` images.
fn grid_title(dir_path: &Path, n: usize) -> String {
    format!(
        "({n} image{plural}){SEP}{}{SEP}{APP}",
        tilde_path(dir_path),
        plural = if n == 1 { "" } else { "s" },
    )
}

/// The initial window title for the launch mode: image view or grid view.
fn window_title(path: &Path, dir_grid: Option<&Grid>) -> String {
    let abs: PathBuf = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    match dir_grid {
        Some(g) => grid_title(&abs, g.entries.len()),
        None => image_title(&abs),
    }
}

/// A picture that arrived from outside the process, ready to show.
///
/// The worker that opened it rendered the box a fresh open frames, so the main
/// thread only installs the texture and the framing.
struct Pushed {
    /// The first texture of the plane, painted at scale 1.0.
    texture: Texture,
    /// The surface, kept only when it can repaint a region.
    source: Option<Arc<dyn Surface>>,
    /// The extent of the whole plane, in surface units.
    size: Size,
    /// How many planes the source holds.
    planes: usize,
    /// The box a fresh open frames, or None for the whole plane.
    open_box: Option<Size>,
    /// The slot page 0 fills, for a source that shows pages.
    cell_box: Option<Crop>,
    /// The label a status report answers.
    label: String,
}

/// What a worker opens for a push.
///
/// The frame loop never waits on the decode, so the request arrives here as plain
/// data and the worker names the route.
enum Opening {
    /// A picture that exists only in memory.
    Bytes(Vec<u8>),
    /// A file the caller names.
    Path(PathBuf),
}

impl Opening {
    /// Open the surface of this request, as a book when it holds pages.
    ///
    /// # Errors
    ///
    /// The function errors when the sniff, the decode or the parse fails.
    fn open(&self) -> Result<Arc<dyn Surface>, String> {
        let surface: Box<dyn Surface> = match self {
            Self::Bytes(data) => open_bytes(data),
            Self::Path(path) => open_book_surface(path),
        }
        .map_err(|err| err.to_string())?;
        Ok(surface.into())
    }

    /// The label a status report answers for this request.
    fn label(&self) -> String {
        match self {
            Self::Bytes(_) => push::MEMORY_LABEL.to_owned(),
            Self::Path(path) => path.display().to_string(),
        }
    }
}

/// Every gesture that holds the captured pointer.
///
/// One grab serves all of them, so the latches live together and end through
/// [`Capture::drop_capture`]: the left button pans, `f` pans or zooms by the Shift
/// state of its press, the right button zooms, and `r` turns the image. A gesture
/// may join a running capture, and then the grab outlives it until the last hold
/// lets go.
///
/// The bools are latches rather than states a two-variant enum could name, because
/// more than one gesture is on at a time.
#[allow(clippy::struct_excessive_bools, clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default)]
struct Capture {
    /// True while an image-view drag holds the pointer.
    ///
    /// This is the view's latch; [`Input::capture`] carries the same fact to the
    /// input layer, so the raw travel moves the pointer. The two move together, and
    /// only through [`grab_pointer`], [`release_pointer`] or the lost-focus arm.
    pointer_captured: bool,
    /// The window point where the current drag grabbed the pointer.
    grab_pos: Vec2,
    /// The pointer position while captured: the grab point plus the raw travel.
    drag_virtual: Vec2,
    /// A post-drag pointer restore that waits for the warp to land.
    pending_restore: Option<Vec2>,
    /// How many warps the restore tried.
    restore_tries: u32,
    /// `f` held captures the pointer (a pan, or a free zoom with Shift).
    f_capture: bool,
    /// The running `f` hold zooms instead of panning.
    f_zoom_capture: bool,
    /// The running `f` hold ever zoomed, so its release runs no tap action.
    f_zoom_tapped: bool,
    /// The right button held captures the pointer and zooms, the way a `Shift+F`
    /// hold does.
    ///
    /// It is the second source of one zoom hold ([`Capture::zoom_hold`]), so the
    /// rate, the anchor and the drift toward the window center are the same code
    /// for both, and a left drag that is still down pans beside it.
    zoom_btn_capture: bool,
    /// The running zoom hold's on-screen anchor, from the `Shift+F` hold or from
    /// the right button.
    hold_anchor: Option<Vec2>,
    /// `r` held captures the pointer and turns the image.
    r_capture: bool,
    /// The left button drives the pan.
    ///
    /// A press latches it, whether that press grabbed the pointer or joined a
    /// right-button zoom, and the release drops it. A latch and not the button
    /// state, because a button that went down with nothing to move must not start
    /// moving the moment a hold that `f` or `r` owns lets go.
    left_drag: bool,
}

impl Capture {
    /// Does the running hold scale the picture instead of moving or turning it?
    ///
    /// Shift at the `f` press edge makes that hold a zoom, and the right button is
    /// always one.
    const fn zoom_hold(&self) -> bool {
        (self.f_capture && self.f_zoom_capture) || self.zoom_btn_capture
    }

    /// Does the left button drive a pan right now?
    ///
    /// It joins whichever capture holds the pointer, which is what lets it pan
    /// during a right-button zoom, but never a hold that `f` or `r` owns.
    const fn left_pan(&self) -> bool {
        self.left_drag
    }

    /// Does any gesture still hold the captured pointer?
    ///
    /// The capture outlives a single hold, because the gestures compose: a left
    /// drag that is still on keeps the grab a right-button zoom ends.
    const fn holds_capture(&self) -> bool {
        self.f_capture || self.r_capture || self.zoom_btn_capture || self.left_pan()
    }

    /// Let go of every gesture, and give the pointer back.
    ///
    /// A mode that reads no press and no release edge calls this, because a latch
    /// left on outlives the gesture that set it.
    fn release_all(&mut self, input: &mut Input, host: &mut dyn Host) {
        self.f_capture = false;
        self.f_zoom_capture = false;
        self.f_zoom_tapped = false;
        self.zoom_btn_capture = false;
        self.left_drag = false;
        self.hold_anchor = None;
        self.r_capture = false;
        self.drop_capture(input, host);
    }

    /// Give the pointer back and put it where the gesture grabbed it.
    ///
    /// Every end of a capture runs through here, so the restore happens once, on
    /// the frame the last hold lets go.
    fn drop_capture(&mut self, input: &mut Input, host: &mut dyn Host) {
        if !self.pointer_captured {
            return;
        }
        release_pointer(input, host);
        place_pointer(input, host, self.grab_pos);
        self.pending_restore = Some(self.grab_pos);
        self.restore_tries = 0;
        self.pointer_captured = false;
    }
}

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

    // --- input ---
    input: Input,

    // --- frame-loop latches ---
    /// The grid entry whose title the window shows now.
    title_open_id: Option<u64>,
    /// The picture [`ViewState::picture_gen`] counted when the display pass last
    /// saw it, so a frame that finds another one tells the pass to drop the paint
    /// it holds (see [`DisplayPass::forget`]).
    painted_gen: u64,
    /// Set when the viewer exits entirely.
    quit: bool,
    /// One spread step per press: a step disarms the next one, and the release
    /// of `j`/`k` arms it again.
    spread_armed: bool,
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
    /// Every gesture that holds the captured pointer.
    ///
    /// The group is one field so a method on it borrows the drag state alone: the
    /// frame holds the renderer for its whole length, and a method on the viewer
    /// may not reach past that borrow.
    capture: Capture,
    /// The `v` region drag in progress.
    region_drag: Option<region_sel::Drag>,
    /// The held state of the zoom keys on layouts where `+`/`-` sit elsewhere.
    zoom_keys: TypedKeys,
    /// The auto-repeat of the held side-button navigation.
    rep_nav_fwd: RepeatState,
    rep_nav_back: RepeatState,

    /// The title the host starts its window with, which the image view falls
    /// back to.
    launch_title: String,

    // --- pushed content ---
    /// The plane count of what shows, for a status report (0 when nothing shows).
    planes: usize,
    /// The label of what shows: the path of the launch, or `mcp` for pushed bytes.
    label: String,
    /// The pictures a caller outside the process pushed, as its worker sends them.
    pushed_tx: Sender<Pushed>,
    /// The same channel, as the frame loop drains it.
    pushed_rx: Receiver<Pushed>,

    // --- clock ---
    /// The seconds since the viewer started, summed from the frame times the host
    /// reports.
    elapsed: f64,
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
                scene: None,
                scene_box: None,
                asked_box: None,
                scene_wanted: false,
                scene_pending: false,
            },
            scene_pass: DisplayPass::default(),
            grid: None,
            shows_grid: launch.shows_grid,
            keys: true,
            input: Input::default(),
            title_open_id: None,
            painted_gen: 0,
            recolor: false,
            quit: false,
            spread_armed: true,
            last_win: None,
            opening: true,
            pan_drag_speed: pan_drag_speed(),
            page_glide: page_glide(),
            capture: Capture::default(),
            region_drag: None,
            zoom_keys: TypedKeys::default(),
            rep_nav_fwd: RepeatState::default(),
            rep_nav_back: RepeatState::default(),
            launch_title,
            planes: 0,
            label,
            pushed_tx,
            pushed_rx,
            elapsed: 0.0,
        };
        viewer.start_launch(launch, size);
        viewer
    }

    /// Upload the launch frame and start the background passes.
    ///
    /// The decode ran before a window existed, so this is the first moment a texture
    /// can exist.
    fn start_launch(&mut self, launch: Launch, size: (u32, u32)) {
        let Launch {
            grid,
            decoded,
            scene,
            source,
            open_box,
            blur,
            single_plane,
            label,
            ..
        } = launch;
        self.label = label;
        if self.grid.is_none() {
            self.grid = grid;
        }
        let mut decoded = decoded;
        let mut source = source;
        if let Some(image) = decoded.take() {
            match self.renderer.upload(&image) {
                Ok(texture) => self.st.view_tex = Some(texture),
                Err(err) => tracing::error!(err = %err, "upload"),
            }
            // The plane measures the picture before the source is adopted, because
            // adopting one asks for its display list and a list of a plane the view
            // has not measured yet would be dropped as another plane's.
            self.st.img = Size {
                w: image.width().as_f32(),
                h: image.height().as_f32(),
            };
            self.st.adopt_source(source);
            self.planes = 1;
            // A book frames its first spread, a picture frames the whole plane.
            self.st.open_box = open_box;
            self.st.reset_view();
            if let Some(data) = blur {
                attach_blur_bg(
                    &mut self.st.blur_bg,
                    &self.renderer.uploader(),
                    Some(&data),
                    None,
                );
            }
        } else if let Some(scene) = scene {
            // A scene document: the plane is the extent the producer states and
            // the list is the picture, so the launch installs it exactly as a
            // pushed list installs one.
            self.show_scene(scene);
        } else if let Some(book) = source.take() {
            // A document launch: no picture exists yet, so a loader paints the spread
            // the fit frames and then the coarse whole book (see [`crate::loader`]).
            // The plane and the page slot cost a header read, so the first frame
            // already frames the spread instead of easing from the launch's empty
            // plane.
            self.st.open_box = open_box;
            self.st.img = book.bounds(0).unwrap_or(Size { w: 0.0, h: 0.0 });
            self.planes = book.plane_count();
            self.st.cell_box = book.page_box(0);
            self.st.reset_view();
            self.st.view_loading = true;
            self.st.adopt_source(Some(book.clone()));
            self.st.loader = Some(Loader::start_plane(
                book,
                0,
                PreviewPx::new(size.0.max(size.1).max(1)),
                &Some(self.renderer.uploader()),
            ));
        }
        // The grid listed its directory before the window existed; the decodes and
        // the placeholder pass upload their own textures, so they start here.
        if let Some(grid) = self.grid.as_mut() {
            grid.start(self.renderer.uploader());
        }
        // A one-image directory skips the grid and jumps straight into that image,
        // and a host pane draws no grid at all, so it opens the first entry.
        let open = open_initial(
            self.shows_grid,
            single_plane,
            self.grid.as_ref().map_or(0, |grid| grid.entries.len()),
        );
        if let Some(index) = open {
            let win = (WinW::new(size.0 as f32), WinH::new(size.1 as f32));
            show_entry(
                &mut self.st,
                self.grid.as_mut().expect("a grid with entries"),
                index,
                &self.renderer,
                win,
                true,
            );
        }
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
        self.capture = Capture::default();
        self.region_drag = None;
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
        self.renderer.set_clear(BACKGROUND);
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
            Push::Bytes { data, reply } => self.push_async(reply, Opening::Bytes(data)),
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
    pub fn install_scene(&mut self, scene: Scene) -> Shown {
        self.show_scene(scene);
        // The label names the wire, the way a pushed picture does.
        push::MEMORY_LABEL.clone_into(&mut self.label);
        Shown {
            planes: self.planes,
            width: self.st.img.w,
            height: self.st.img.h,
        }
    }

    /// Put a plane and its list into the view, dropping whatever it held.
    ///
    /// A list has no raster, so the view adopts no source: a source is what repaints
    /// a region, and the list draws at every zoom on its own.
    /// The adopt is also what drops the list, the viewport and the patches of the
    /// plane the view held, so it runs before the new ones are set.
    fn show_scene(&mut self, scene: Scene) {
        // A caller that handed over a plane and a list asked to see it.
        self.st.mode = Mode::Image;
        self.st.open_id = None;
        self.st.view_from_grid = None;
        self.st.loader = None;
        self.st.view_loading = false;
        self.st.view_tex = None;
        self.st.cell_box = None;
        self.st.adopt_source(None);
        self.st.img = scene.plane;
        self.st.scene = Some(scene.primitives);
        // The box the producer's window shows is this view's fit: the two ratios
        // come from that box alone, so the picture arrives framed the way the
        // producer framed it and not merely whole.
        self.st.viewport = scene.viewport;
        self.st.open_box = None;
        self.st.reset_view();
        self.planes = 1;
        self.title_open_id = None;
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

    /// Open a pushed picture on a worker.
    ///
    /// The worker renders the region a fresh open frames: the whole plane for a
    /// picture, and the first spread for a document, because a whole book costs one
    /// page render per page. The upload also runs there, so the main thread only
    /// draws.
    fn push_async(&mut self, reply: Sender<std::result::Result<Shown, String>>, opening: Opening) {
        let uploader = self.renderer.uploader();
        let tx = self.pushed_tx.clone();
        let label = opening.label();
        rayon::spawn(move || {
            let surface = match opening.open() {
                Ok(surface) => surface,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            let planes = surface.plane_count();
            let opened = surface.bounds(0).map_err(|err| err.to_string());
            let size = match opened {
                Ok(size) => size,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            let open_box = surface.open_box(0);
            let region = open_box.unwrap_or(size).whole();
            let image = surface
                .render(View::region(0, region, 1.0))
                .map_err(|err| err.to_string());
            let image = match image {
                Ok(image) => image,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            let texture = match uploader.image(&image) {
                Ok(texture) => texture,
                Err(err) => {
                    let _ = reply.send(Err(err.to_string()));
                    return;
                }
            };
            let cell_box = surface.page_box(0);
            let source = surface.can_refine().then_some(Arc::clone(&surface));
            let _ = tx.send(Pushed {
                texture,
                source,
                size,
                planes,
                open_box,
                cell_box,
                label,
            });
            let _ = reply.send(Ok(Shown {
                planes,
                width: size.w,
                height: size.h,
            }));
        });
    }

    /// Install a pushed picture, dropping whatever the view held.
    fn apply_pushed(&mut self, pushed: Pushed) {
        let Pushed {
            texture,
            source,
            size,
            planes,
            open_box,
            cell_box,
            label,
        } = pushed;
        self.st.mode = Mode::Image;
        self.st.open_id = None;
        self.st.view_from_grid = None;
        self.st.loader = None;
        self.st.view_loading = false;
        self.st.view_tex = Some(texture);
        self.st.img = size;
        self.st.open_box = open_box;
        self.st.cell_box = cell_box;
        self.st.adopt_source(source);
        self.st.reset_view();
        self.planes = planes;
        self.label = label;
        self.title_open_id = None;
    }

    /// Return to the blank view, with no source and no content.
    ///
    /// The grid stays as it was, so a launch over a directory keeps its cells
    /// behind `ESC`.
    fn clear(&mut self) {
        self.st.mode = Mode::Grid;
        self.st.open_id = None;
        self.st.view_from_grid = None;
        self.st.loader = None;
        self.st.view_loading = false;
        self.st.view_tex = None;
        self.st.img = Size { w: 0.0, h: 0.0 };
        self.st.open_box = None;
        self.st.cell_box = None;
        self.st.adopt_source(None);
        self.st.reset_view();
        self.planes = 0;
        push::MEMORY_LABEL.clone_into(&mut self.label);
        self.title_open_id = None;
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
        Some(image_title(entry.source.path()))
    }

    /// Whether the image view has a grid to go back to.
    ///
    /// A grid of one cell shows the picture the window already shows, so a lone
    /// picture or a lone book keeps the image view and `ESC`, `Enter` and the
    /// background `f` tap stay inert there.
    /// The frame holds the renderer mutably, so the test takes the field and not
    /// `self`.
    fn grid_behind(grid: Option<&Grid>) -> bool {
        grid.is_some_and(|grid| grid.entries.len() > 1)
    }

    /// Run the frame: read the input, advance every ease and fill the batch.
    #[allow(clippy::too_many_lines)]
    fn frame(&mut self, host: &mut dyn Host, size: (u32, u32), dt: f32) -> Result<()> {
        // Pushed content lands before the frame reads the view, so the picture a
        // caller pushed paints in the frame that follows its worker.
        while let Ok(pushed) = self.pushed_rx.try_recv() {
            self.apply_pushed(pushed);
        }
        let r = &mut self.renderer;

        // The debug level, read once per frame: the drawing below arms its crosshair
        // on it, and the events carry their own level for the filter.
        let debug = tracing::enabled!(tracing::Level::DEBUG);
        // A long frame is reported at the end of the frame, so the start clock is
        // armed only when a filter asks for it.
        let frame_started = debug.then(std::time::Instant::now);
        // A key press is the finest event of this layer, so it rides TRACE.
        for k in self.input.pressed_keys() {
            tracing::trace!(key = ?k, "pressed");
        }
        // A frame longer than a key tap can hide the whole press, so this event
        // names the frame that swallowed it.
        if dt > 0.1 {
            tracing::debug!(dt_ms = dt * 1000.0, "slow frame start");
        }
        let win_w = size.0 as f32;
        let win_h = size.1 as f32;
        // Post-drag restore: verify the warp landed where the code sent it, and
        // snap again if a competing re-warp (the window manager, XWayland) moved it.
        // The code gives up after a few tries so a user moving the mouse is never
        // pinned.
        if let Some(target) = self.capture.pending_restore {
            let cur = self.input.cursor_position();
            let settled = (cur.x - target.x).abs() < 1.0 && (cur.y - target.y).abs() < 1.0;
            if debug && !settled {
                tracing::debug!(
                    tries = self.capture.restore_tries,
                    cur_x = cur.x,
                    cur_y = cur.y,
                    target_x = target.x,
                    target_y = target.y,
                    "pointer restore pending"
                );
            }
            if settled || self.capture.restore_tries >= 3 {
                self.capture.pending_restore = None;
            } else {
                place_pointer(&mut self.input, host, target);
                self.capture.restore_tries += 1;
            }
        }
        // `is_window_resized()` can miss a WM-reflow resize that lands around the
        // time the window becomes visible (a tiling WM shrinks the freshly spawned
        // window into its tile), so any size difference from the previous frame
        // counts as a resize frame.
        let resized = self.last_win != Some((win_w, win_h));
        self.last_win = Some((win_w, win_h));

        // A source that lays itself out for the window (a treemap) takes the frame
        // the window holds now, so the fit covers it edge to edge and the window
        // color never shows between two rectangles.
        // The call runs every frame, because a source reaches the view after the open
        // that asked for it, and its answer says whether the plane moved: this frame
        // then measures the fit again rather than easing from the plane before it.
        let mut plane_moved = false;
        if self.st.mode == Mode::Image {
            plane_moved = self.st.frame_window(Vec2::new(win_w, win_h));
            // The base picture follows the plane once the window holds still, so a
            // drag spawns one worker and not one per frame.
            if !resized {
                self.st.refresh_plane(&r.uploader());
            }
        }

        // Dynamic window title: follow the open image in image view, and go back to
        // the launch title in the grid mode.
        // A host pane owns no title: its `WM_NAME` is not a decoration that a window
        // manager reads.
        if self.shows_grid && self.st.open_id != self.title_open_id {
            self.title_open_id = self.st.open_id;
            // The grid title is the launch title already, so the borrow costs no
            // allocation.
            let title = self
                .st
                .open_id
                .and_then(|id| {
                    self.grid
                        .as_ref()?
                        .entries
                        .iter()
                        .find(|e| e.id == id)
                        .map(|e| Cow::Owned(image_title(e.source.path())))
                })
                .unwrap_or(Cow::Borrowed(self.launch_title.as_str()));
            host.set_title(&title);
        }

        // Prefetch priority: the neighbors of the selected entry in the grid mode,
        // and the previous and next entries in image mode.
        // While the image view still waits for its own decode, only the open entry
        // decodes and the rest of the queue pauses, so the visible image gets all the
        // cores.
        let (plan, priority) = if self.st.mode == Mode::Image {
            match self
                .st
                .open_id
                .and_then(|id| self.grid.as_ref().and_then(|g| g.index_of(id)))
            {
                Some(i) => {
                    let n = self.grid.as_ref().unwrap().entries.len();
                    let mut priority = Vec::new();
                    if self.st.view_loading {
                        priority.push(i);
                    } else {
                        if i > 0 {
                            priority.push(i - 1);
                        }
                        if i + 1 < n {
                            priority.push(i + 1);
                        }
                    }
                    (
                        Plan {
                            scan_start: i,
                            scan: !self.st.view_loading,
                            preload_full: true,
                        },
                        priority,
                    )
                }
                None => (
                    Plan {
                        scan: true,
                        preload_full: true,
                        ..Plan::default()
                    },
                    Vec::new(),
                ),
            }
        } else if let Some(g) = self.grid.as_ref() {
            (
                Plan {
                    scan_start: g.selected,
                    scan: true,
                    preload_full: false,
                },
                g.prefetch_neighbors(g.selected, WinW::new(win_w), WinH::new(win_h)),
            )
        } else {
            (
                Plan {
                    scan: true,
                    ..Plan::default()
                },
                Vec::new(),
            )
        };
        if let Some(g) = self.grid.as_mut() {
            g.load_pending(plan, &priority, (WinW::new(win_w), WinH::new(win_h)));
        }

        // Image mode: drain the streaming loader first, which uploads every frame on
        // its own worker, so this only takes the result.
        if self.st.mode == Mode::Image {
            let mut open_failed: Option<String> = None;
            // Waiting on a grid decode, because this open has no streaming loader:
            // the texture that lands is the view's.
            if self.st.view_tex.is_none() && self.st.loader.is_none() && self.st.open_id.is_some() {
                let id = self.st.open_id.expect("checked above");
                match self
                    .grid
                    .as_mut()
                    .and_then(|g| g.entries.iter().position(|e| e.id == id).map(|i| (g, i)))
                {
                    Some((g, i)) => {
                        // A document keeps no full-res texture, so a finished decode
                        // re-enters here and starts the spread loader, while a failed
                        // entry never re-enters, because its loader would fail the
                        // same way and spin.
                        let ready = !g.entries[i].cell.is_failed()
                            && (g.entries[i].full.is_some()
                                || (g.entries[i].no_full && !g.entries[i].queued));
                        if ready {
                            // The keep set holds the full-res texture of the open
                            // entry, and `show_entry` takes it over.
                            show_entry(
                                &mut self.st,
                                g,
                                i,
                                r,
                                (WinW::new(win_w), WinH::new(win_h)),
                                false,
                            );
                        }
                        // The thumb placeholder otherwise covers the wait, and the
                        // decode-landed takeover swaps it in.
                    }
                    None => open_failed = Some("the image is no longer in the grid".to_string()),
                }
            }
            // One message at a time: the borrow of the loader field ends before the
            // body touches the view, so a refit may borrow it.
            while let Some(msg) = self.st.loader.as_ref().and_then(Loader::try_recv) {
                match msg {
                    Ok(DecodeMsg::Header { width, height }) => {
                        let announced = Size {
                            w: width.as_f32(),
                            h: height.as_f32(),
                        };
                        self.st.loader_plane = Some(announced);
                        // A worker reads the plane when it starts, so the source is
                        // the authority on one that follows the window: a treemap that
                        // laid itself out again since the start keeps the plane on
                        // screen (see `ViewState::refresh_plane`).
                        let current = self
                            .st
                            .source
                            .as_ref()
                            .and_then(|source| source.bounds(self.st.source_plane).ok());
                        if current.is_some_and(|now| !same_plane(now, announced)) {
                            self.st.plane_stale = true;
                            continue;
                        }
                        // Dimensions known: fit down at once (the ease
                        // block only runs from the next frame on).
                        self.st.img = announced;
                        self.st.refit_open();
                    }
                    Ok(DecodeMsg::Preview { frame, blur, patch }) => {
                        let texture = frame.upload(&r.uploader())?;
                        match patch {
                            // The loader painted one region of the plane: a book
                            // paints the spread its fit frames.
                            // A paint in flight keeps its own patch, because one patch
                            // lives at a time and a paint cannot be cancelled.
                            Some(patch) if !self.st.crop_pending => {
                                // A fresh open holds no level of its own, so the
                                // loader's paint answers the level the view holds now.
                                let level = self.st.alt_zoom;
                                self.st.crop = Some(CropState {
                                    texture,
                                    patch,
                                    level,
                                });
                                // The window moved against a patch it never saw, so
                                // the debounce starts again from here.
                                self.st.crop_seen = None;
                                self.st.crop_quiet_at = std::time::Instant::now();
                            }
                            Some(_) => {}
                            None => self.st.view_tex = Some(texture),
                        }
                        attach_blur_bg(
                            &mut self.st.blur_bg,
                            &r.uploader(),
                            blur.as_ref(),
                            self.st.open_id,
                        );
                    }
                    Ok(DecodeMsg::Done {
                        frame,
                        blur,
                        ms,
                        previews,
                    }) => {
                        // Non-JXL formats only learn dimensions here.
                        if self.st.img.w == 0.0 {
                            let (width, height) = frame.dims();
                            self.st.img = Size {
                                w: width as f32,
                                h: height as f32,
                            };
                            self.st.refit_open();
                        }
                        // The worker rendered the plane the header named, so a plane
                        // the source laid out again since then keeps the texture it has
                        // (a treemap, see `ViewState::refresh_plane`).
                        let measures = self
                            .st
                            .loader_plane
                            .is_none_or(|plane| same_plane(plane, self.st.img));
                        if measures {
                            self.st.view_tex = Some(frame.upload(&r.uploader())?);
                        } else {
                            self.st.plane_stale = true;
                        }
                        attach_blur_bg(
                            &mut self.st.blur_bg,
                            &r.uploader(),
                            blur.as_ref(),
                            self.st.open_id,
                        );
                        // The one number an open costs: the worker measured it, so a
                        // report separates a slow decode from a slow frame that
                        // drained it late.
                        tracing::debug!(
                            ms,
                            w = self.st.img.w,
                            h = self.st.img.h,
                            plane = self.st.source_plane,
                            previews,
                            "decoded"
                        );
                        self.st.view_loading = false;
                    }
                    Err(err) => {
                        tracing::warn!(err = %err, "open failed");
                        open_failed = Some(err.to_string());
                    }
                }
            }
            if let Some(reason) = open_failed {
                // A host pane has no grid to fall back to, and neither has a grid of
                // one cell, so the picture is the whole contract and the process
                // stops with the reason.
                if !self.shows_grid || !Self::grid_behind(self.grid.as_ref()) {
                    bail!("{reason}");
                }
                self.st.loader = None; // cancel the worker
                self.st.close_crop();
                // Mark the entry failed, so its cell stays visible (dimmed, error
                // mark) instead of vanishing silently.
                if let Some(id) = self.st.open_id.take() {
                    self.grid
                        .as_mut()
                        .unwrap()
                        .mark_failed(id, DecodeFailure::Decode);
                }
                self.st.view_from_grid = None;
                self.st.mode = Mode::Grid;
                self.st.view_tex = None;
                self.st.view_loading = false;
            }
            // A cell that landed above plants the plane it was decoded for, and a
            // source that lays itself out for the window (a treemap) answers the
            // window's own.
            // It runs before the fit, so a launch whose cell measures another plane
            // snaps the fit instead of gliding from it.
            plane_moved |= self.st.frame_window(Vec2::new(win_w, win_h));
        }

        // True while a Shift key is down, which doubles the h/j/k/l speed in both
        // views. The flag lives outside the mode branches because both read it.
        let shift = self.input.is_key_down(KeyCode::ShiftLeft)
            || self.input.is_key_down(KeyCode::ShiftRight);
        let shift_mult = if shift {
            crate::SHIFT_SPEED_MULTIPLIER
        } else {
            1
        };
        let shift_speed = shift_mult as f32;

        // Shift+T recolors every picture: the theme is one uniform the quad shader
        // applies as it composites, so no texture holds a recolored byte.
        if shift && self.input.is_key_pressed(KeyCode::KeyT) {
            self.recolor = !self.recolor;
            tracing::debug!(on = self.recolor, "recolor toggled");
        }

        if self.st.mode == Mode::Grid {
            // A blank launch holds no grid, so the pane stays inert until a push
            // lands a picture.
            let action = self.grid.as_mut().map(|grid| {
                grid.handle_input(
                    &self.input,
                    (WinW::new(win_w), WinH::new(win_h)),
                    shift_mult,
                )
            });
            match action.flatten() {
                Some(GridAction::Open(i)) => {
                    tracing::debug!(entry = i, "enter pressed");
                    if let Some(grid) = self.grid.as_mut() {
                        show_entry(
                            &mut self.st,
                            grid,
                            i,
                            r,
                            (WinW::new(win_w), WinH::new(win_h)),
                            true,
                        );
                    }
                }
                Some(GridAction::Quit) => self.quit = true,
                None => {}
            }
        } else {
            // Image mode.
            // The raw key and char queues drain every frame, because `key_pressed`
            // misses a press and release that land inside one frame, which happens
            // while a frame stalls on a texture upload or a decode. A leftover entry
            // would otherwise act in the grid mode.
            // State queries read the key snapshot, which is separate from the queue.
            let mut enter = false;
            let mut escape = false;
            let mut quit_pressed = false;
            let mut pixelated_toggle = false;
            let mut f_key = false;
            let mut r_key = false;
            // The Shift state at the `r` press edge picks the pivot.
            let mut r_pivot_edge = false;
            // The `v` press edge, and the Shift state that turns its drag into a
            // square.
            let mut v_key = false;
            let mut v_square_edge = false;
            let mut nav_next_edge = false;
            let mut nav_prev_edge = false;
            let mut jump_first = false;
            let mut jump_last = false;
            // Shift+J/K and Page-down/Page-up step one spread in a book (see
            // [`ViewState::step_spread`]).
            // The press edge fires once per press, so the X server auto-repeat never
            // chains two steps from one hold.
            let mut spread_next = false;
            let mut spread_prev = false;
            // A typed `+`/`-` pairs with the key that went down this frame to learn
            // which physical key holds that character (see `zoomkeys::TypedKeys`).
            for k in self.input.pressed_keys() {
                #[allow(
                    clippy::wildcard_enum_match_arm,
                    reason = "KeyCode lists 170+ foreign keys and winit adds more"
                )]
                match k {
                    // ESC drops a region selection first, so a second ESC returns to
                    // the grid.
                    KeyCode::Escape => escape = true,
                    KeyCode::Enter | KeyCode::NumpadEnter => {
                        enter = true;
                    }
                    // `Ctrl+M` is the carriage return a terminal reads as Enter, so
                    // the view accepts it wherever it accepts the key itself.
                    KeyCode::KeyM
                        if self.input.is_key_down(KeyCode::ControlLeft)
                            || self.input.is_key_down(KeyCode::ControlRight) =>
                    {
                        enter = true;
                    }
                    KeyCode::KeyQ => quit_pressed = true,
                    KeyCode::KeyA => pixelated_toggle = true,
                    KeyCode::KeyF => f_key = true,
                    KeyCode::KeyR => {
                        r_key = true;
                        r_pivot_edge = shift;
                    }
                    KeyCode::KeyV => {
                        v_key = true;
                        v_square_edge = shift;
                    }
                    KeyCode::Space => {
                        if shift {
                            nav_prev_edge = true;
                        } else {
                            nav_next_edge = true;
                        }
                    }
                    KeyCode::KeyN => nav_next_edge = true,
                    KeyCode::Backspace | KeyCode::KeyP => nav_prev_edge = true,
                    KeyCode::KeyG => {
                        if shift {
                            jump_last = true;
                        } else {
                            jump_first = true;
                        }
                    }
                    KeyCode::KeyJ => spread_next = shift,
                    KeyCode::KeyK => spread_prev = shift,
                    // Page-down and Page-up step a spread too, so a reader who
                    // never learned the Shift+J/K pair still turns the page.
                    KeyCode::PageDown => spread_next = true,
                    KeyCode::PageUp => spread_prev = true,
                    _ => {}
                }
            }
            // `f` pan-drag: the press edge captures the pointer exactly like a
            // left-drag, and the release ends it and restores the pointer to the grab
            // point. Travel marks it a hold with no tap action, so the release runs
            // the `f` action at the grab point only when the hold never moved.
            // Shift at the press edge makes it a zoom hold instead.
            // The capture keeps the pointer recentering, so the travel never stops at
            // a screen edge.
            // Auto-repeat re-fires the press edge while held, hence the guard below,
            // which also keeps an `f` press from cutting a running right-button zoom
            // short.
            let mut f_click: Option<Vec2> = None;
            if (f_key || r_key)
                && !self.capture.pointer_captured
                && !self.capture.f_capture
                && !self.capture.r_capture
            {
                self.capture.grab_pos = self.input.cursor_position();
                self.capture.drag_virtual = self.capture.grab_pos;
                grab_pointer(&mut self.input, host);
                self.capture.pointer_captured = true;
                if r_key {
                    // `r` adds to the angle the image shows now, so the press never
                    // resets the turn. Shift+R turns around the grabbed point.
                    self.capture.r_capture = true;
                    self.st.pivot = r_pivot_edge.then_some(self.capture.grab_pos);
                    tracing::debug!(
                        grab_x = self.capture.grab_pos.x,
                        grab_y = self.capture.grab_pos.y,
                        angle = self.st.angle,
                        pivot = ?self.st.pivot,
                        "r hold grab"
                    );
                } else {
                    self.capture.f_capture = true;
                    self.capture.f_zoom_capture = shift;
                    self.capture.hold_anchor =
                        self.capture.f_zoom_capture.then_some(self.capture.grab_pos);
                    tracing::debug!(
                        grab_x = self.capture.grab_pos.x,
                        grab_y = self.capture.grab_pos.y,
                        zoom = self.capture.f_zoom_capture,
                        "f hold grab"
                    );
                }
            }
            // A Shift change mid-hold switches the pan and the zoom, and the capture
            // stays, so the travel stays unbounded.
            if self.capture.f_capture && shift != self.capture.f_zoom_capture {
                self.capture.f_zoom_capture = shift;
                // Forget the distance the tap test and the pan measured.
                self.capture.grab_pos = self.input.cursor_position();
                self.capture.drag_virtual = self.capture.grab_pos;
                // A zoom from here on anchors on the window middle, because the
                // hidden pointer's last spot says nothing about what the user looks
                // at, and a pan had just pushed that spot away from the middle.
                // The anchor is the middle of the window, so the ease needs no
                // drift toward it.
                self.capture.hold_anchor = self.capture.f_zoom_capture.then_some(Vec2 {
                    x: win_w / 2.0,
                    y: win_h / 2.0,
                });
                // A zoom hold never counts as a tap.
                self.capture.f_zoom_tapped = true;
                tracing::debug!(zoom = self.capture.f_zoom_capture, "f hold switch");
            }
            // `!key_down` also covers a press+release landing inside one
            // frame (the pressed queue records the press, but there is no
            // release edge to observe).
            // Without this the capture sticks.
            // The `r` release keeps the angle, so the image stays turned.
            if (self.capture.f_capture || self.capture.r_capture)
                && !self.input.is_key_down(KeyCode::KeyF)
                && !self.input.is_key_down(KeyCode::KeyR)
            {
                // Fold in this frame's motion before the lock is released
                // (the drag block below no longer runs once capture ends).
                // No other latch can be on here: a left press and a right press
                // are both refused while `f` or `r` owns the pointer, so this
                // arm always ends the capture, and the fold happens once.
                let delta = self.input.pointer_travel();
                self.capture.drag_virtual.x += delta.x;
                self.capture.drag_virtual.y += delta.y;
                let f_dragged =
                    (self.capture.drag_virtual - self.capture.grab_pos).length() > TAP_SLACK;
                // A zoom hold has no tap action: it would otherwise run the `f` fill
                // aim on release.
                if self.capture.f_capture
                    && !f_dragged
                    && !self.capture.f_zoom_capture
                    && !self.capture.f_zoom_tapped
                {
                    f_click = Some(self.capture.grab_pos);
                }
                if self.capture.f_capture {
                    self.capture.f_capture = false;
                    self.capture.f_zoom_capture = false;
                    self.capture.f_zoom_tapped = false;
                    self.capture.hold_anchor = None;
                }
                if self.capture.r_capture {
                    // The release snaps a near quarter turn exactly, and it is the only
                    // place that snaps: the drag itself turns freely.
                    // A pivot turn keeps its point on screen through the snap.
                    let before = self.st.angle;
                    self.st.angle = rotate::snap_deg(self.st.angle);
                    keep_pivot(&mut self.st, before, win_w, win_h);
                    self.capture.r_capture = false;
                }
                {
                    // A 100 px drag that reads 200 says the input source counts twice,
                    // whatever the factor is.
                    let travel = self.capture.drag_virtual - self.capture.grab_pos;
                    tracing::debug!(
                        grab_x = self.capture.grab_pos.x,
                        grab_y = self.capture.grab_pos.y,
                        virtual_x = self.capture.drag_virtual.x,
                        virtual_y = self.capture.drag_virtual.y,
                        speed = self.pan_drag_speed,
                        dragged = f_dragged,
                        angle = self.st.angle,
                        travel_x = travel.x,
                        travel_y = travel.y,
                        "hold release"
                    );
                }
            }
            // The right button is the second way into the zoom hold: it captures the
            // pointer the way `f` does, and the vertical travel scales the picture at
            // the same rate around the same anchor.
            // A press joins a running left drag instead of grabbing again, so the grab
            // point stays where the drag began and the release still puts the pointer
            // back there.
            let zoom_pressed = self.input.is_button_pressed(MouseButton::Right);
            let zoom_released = self.input.is_button_released(MouseButton::Right);
            if zoom_pressed
                && !self.capture.f_capture
                && !self.capture.r_capture
                && !self.capture.zoom_btn_capture
            {
                if !self.capture.pointer_captured {
                    self.capture.grab_pos = self.input.cursor_position();
                    self.capture.drag_virtual = self.capture.grab_pos;
                    grab_pointer(&mut self.input, host);
                    self.capture.pointer_captured = true;
                }
                self.capture.zoom_btn_capture = true;
                // A running pan has already carried the pointer away from the grab
                // point, so the anchor is the spot it shows.
                self.capture.hold_anchor = Some(self.capture.drag_virtual);
                tracing::debug!(
                    grab_x = self.capture.grab_pos.x,
                    grab_y = self.capture.grab_pos.y,
                    anchor_x = self.capture.drag_virtual.x,
                    anchor_y = self.capture.drag_virtual.y,
                    "zoom button grab"
                );
            }
            if zoom_released && self.capture.zoom_btn_capture {
                self.capture.zoom_btn_capture = false;
                // The anchor belongs to the zoom, and the pan beside it anchors
                // nowhere.
                self.capture.hold_anchor = None;
                tracing::debug!("zoom button release");
            }
            // Left-drag pans: the image follows the cursor, with no easing while the
            // pointer drives the pan, and the press grabs the pointer so the travel
            // is unbounded and the mouse-up puts it back where the drag began.
            // The latch is the press, not the button state, so a press refused
            // because `f` or `r` owns the pointer moves nothing.
            let drag_pressed = self.input.is_button_pressed(MouseButton::Left);
            let drag_released = self.input.is_button_released(MouseButton::Left);
            if drag_pressed && !self.capture.f_capture && !self.capture.r_capture {
                if !self.capture.pointer_captured {
                    self.capture.grab_pos = self.input.cursor_position();
                    self.capture.drag_virtual = self.capture.grab_pos;
                    grab_pointer(&mut self.input, host);
                    self.capture.pointer_captured = true;
                    tracing::debug!(
                        grab_x = self.capture.grab_pos.x,
                        grab_y = self.capture.grab_pos.y,
                        "drag grab"
                    );
                }
                self.capture.left_drag = true;
            }
            if drag_released {
                self.capture.left_drag = false;
                if debug && self.capture.pointer_captured {
                    let travel = self.capture.drag_virtual - self.capture.grab_pos;
                    tracing::debug!(
                        grab_x = self.capture.grab_pos.x,
                        grab_y = self.capture.grab_pos.y,
                        virtual_x = self.capture.drag_virtual.x,
                        virtual_y = self.capture.drag_virtual.y,
                        speed = self.pan_drag_speed,
                        pointer_x = self.input.cursor_position().x,
                        pointer_y = self.input.cursor_position().y,
                        travel_x = travel.x,
                        travel_y = travel.y,
                        "drag release"
                    );
                }
            }
            // One capture serves every gesture, so it ends on the frame the last hold
            // lets go: a right-button zoom that ends while the left button is still
            // down keeps the grab, and the pan runs on.
            if !self.capture.holds_capture() {
                self.capture.drop_capture(&mut self.input, host);
            }
            // Auto-repeat: the initial press fires at once, and the hold fires at the
            // X server repeat rate after its delay.
            let now = self.elapsed;
            let (delay, rate) = keyrepeat::settings();
            let mouse_nav = read_nav_mouse(&self.input);
            let next_edge = nav_next_edge || mouse_nav.next.edge;
            let prev_edge = nav_prev_edge || mouse_nav.prev.edge;
            // A held Shift moves the Space hold to the previous direction, so a hold
            // repeats the way its press edge stepped.
            let space_held = self.input.is_key_down(KeyCode::Space);
            let next_held = self.input.is_key_down(KeyCode::KeyN)
                || (space_held && !shift)
                || mouse_nav.next.held;
            let prev_held = self.input.is_key_down(KeyCode::KeyP)
                || self.input.is_key_down(KeyCode::Backspace)
                || (space_held && shift)
                || mouse_nav.prev.held;
            let mut nav = if self
                .rep_nav_fwd
                .tick(next_edge, next_held, now, delay, rate)
            {
                Some(1)
            } else if self
                .rep_nav_back
                .tick(prev_edge, prev_held, now, delay, rate)
            {
                Some(-1)
            } else {
                None
            };
            // g/G: jump to the first or last image (as a nav delta).
            if (jump_first || jump_last)
                && let Some(cur) = self
                    .st
                    .open_id
                    .and_then(|id| self.grid.as_ref().and_then(|g| g.index_of(id)))
            {
                let n = self.grid.as_ref().unwrap().entries.len();
                let t = if jump_first { 0 } else { n - 1 };
                nav = Some(t as i64 - cur as i64);
            }
            // Some input setups (IMEs, unusual X11 input methods) deliver Enter as a
            // character event ('\n' or '\r'), and the code accepts both.
            // A typed `+`/`-` teaches its physical keycode (see `zoomkeys::TypedKeys`),
            // which covers the layouts where those keys do not sit on their US
            // keycodes: the code then polls that keycode's held state, so the motion
            // stays continuous however the auto-repeat behaves.
            for typed in self.input.typed() {
                match typed.text {
                    '\n' | '\r' => enter = true,
                    '+' => self.zoom_keys.typed_zoom_in(Some(typed.key)),
                    '-' => self.zoom_keys.typed_zoom_out(Some(typed.key)),
                    _ => {}
                }
            }
            // ESC drops the region selection first: it clears a kept region and
            // cancels a drag in flight. Only an ESC with nothing to drop returns to
            // the grid, so the region never costs a surprise exit.
            if escape {
                let kept = self.st.selection.take();
                let dragging = self.region_drag.take();
                if kept.is_none() && dragging.is_none() {
                    enter = true;
                } else {
                    tracing::debug!(
                        region = ?kept.map(|r| (r.min_x(), r.min_y(), r.width(), r.height())),
                        drag = dragging.is_some(),
                        "esc dropped region"
                    );
                }
            }

            // One spread step per press of Shift+J/K or Page-down/Page-up: the press
            // queue reports a press once, and the latch covers an input setup whose
            // auto-repeat arrives as a second press.
            let spread_press = if spread_next {
                Some(1)
            } else if spread_prev {
                Some(-1)
            } else {
                None
            };
            let spread_step = spread_press.filter(|_| self.spread_armed);
            self.spread_armed = !(self.input.is_key_down(KeyCode::KeyJ)
                || self.input.is_key_down(KeyCode::KeyK)
                || self.input.is_key_down(KeyCode::PageDown)
                || self.input.is_key_down(KeyCode::PageUp));

            let mut return_to_grid = false;
            if quit_pressed {
                self.quit = true; // single-file launch: no self.grid to fall back to
            }
            // `a` toggles pixelated (nearest-neighbor) filtering for the shown
            // texture, and the filter is a draw-time choice, so every texture that
            // arrives later draws with it.
            if pixelated_toggle {
                self.st.pixelated = !self.st.pixelated;
            }
            // `f` tap action: a cursor over the background returns to the grid, one
            // over an image that covers the whole window zooms out, and any other
            // zooms into fill view aimed at the cursor.
            let mut f_open_grid = false;
            let mut f_zoom = false;
            if let Some(m) = f_click
                && self.st.img.w > 0.0
                && let Some(scale) = self.st.view_scale
            {
                let offset = self.st.offset(scale);
                let center = Vec2::new(win_w / 2.0 + offset.x, win_h / 2.0 + offset.y);
                // A turned image must hit-test its own outline, so the point goes
                // back into the unrotated image space first.
                let m = rotate::unrotate_point(m, center, self.st.angle);
                let ox = (win_w - self.st.img.w * scale.x) / 2.0 + offset.x;
                let oy = (win_h - self.st.img.h * scale.y) / 2.0 + offset.y;
                let inside = m.x >= ox
                    && m.x < ox + self.st.img.w * scale.x
                    && m.y >= oy
                    && m.y < oy + self.st.img.h * scale.y;
                let filled = ox <= 0.0
                    && oy <= 0.0
                    && ox + self.st.img.w * scale.x >= win_w
                    && oy + self.st.img.h * scale.y >= win_h;
                if !inside {
                    f_open_grid = self.grid.is_some();
                } else if filled {
                    self.st.zoom = ZoomMode::FitAll;
                    self.st.target_pan = Vec2::ZERO;
                } else {
                    f_zoom = true;
                }
            }
            if f_open_grid {
                enter = true;
            }
            // A host pane draws no grid, and a grid of one cell is no grid either,
            // so `Enter` and `ESC` stay in the image view and never take the
            // picture off screen.
            if self.shows_grid && Self::grid_behind(self.grid.as_ref()) && enter {
                return_to_grid = true;
            }
            if return_to_grid {
                // The grid reads no press and no release edge, so every latch drops
                // here rather than waiting for a release this mode never sees, and the
                // pointer comes back before the grid click handling needs a cursor.
                self.capture.release_all(&mut self.input, host);
                // The region belongs to the image view.
                self.region_drag = None;
                self.st.selection = None;
                self.st.mode = Mode::Grid;
                // The shown texture goes back to its grid entry, which becomes the
                // grid selection.
                put_back_view(
                    &mut self.grid,
                    &mut self.st.view_from_grid,
                    &mut self.st.view_tex,
                );
                if let Some(id) = self.st.open_id.take()
                    && let Some(g) = self.grid.as_mut()
                    && let Some(i) = g.index_of(id)
                {
                    g.selected = i;
                    // A scrolled grid must bring the entry back on screen.
                    g.ensure_visible(WinW::new(win_w), WinH::new(win_h));
                }
                self.st.loader = None; // cancels a still-running stream
                self.st.view_loading = false;
                self.st.close_crop();
            }

            // Prev/next while viewing, which needs a grid to navigate. A ready
            // texture swaps in the same frame, a decode in flight is waited on, and
            // the streaming loader takes over otherwise.
            // The spreads of a book all sit in one figure, so a step always moves to
            // another file.
            if !return_to_grid && let Some(delta) = nav {
                let cur = self
                    .st
                    .open_id
                    .and_then(|id| self.grid.as_ref().and_then(|g| g.index_of(id)));
                if let Some(cur) = cur {
                    let n = self.grid.as_ref().unwrap().entries.len();
                    if let Some(j) = navigation_target(cur, delta, n) {
                        put_back_view(
                            &mut self.grid,
                            &mut self.st.view_from_grid,
                            &mut self.st.view_tex,
                        );
                        show_entry(
                            &mut self.st,
                            self.grid.as_mut().unwrap(),
                            j,
                            r,
                            (WinW::new(win_w), WinH::new(win_h)),
                            true,
                        );
                    }
                }
            }

            // Capital W and capital E arrive as W/E plus shift.
            if self.input.is_key_pressed(KeyCode::KeyW) {
                self.st.zoom = if shift {
                    ZoomMode::FitAll
                } else {
                    ZoomMode::FitDown
                };
                self.st.target_pan = Vec2::ZERO;
            } else if self.input.is_key_pressed(KeyCode::KeyE) {
                self.st.zoom = if shift {
                    ZoomMode::FitHeight
                } else {
                    ZoomMode::FitWidth
                };
                self.st.target_pan = Vec2::ZERO;
            } else if (self.input.is_key_pressed(KeyCode::KeyT) && !shift) || f_zoom {
                // t toggles between the whole image visible (fit-all) and the window
                // completely covered (fill), which stays distinct for any image and
                // window combination.
                // Shift+T is the recolor toggle and lands above.
                if f_zoom {
                    self.st.zoom = ZoomMode::Fill;
                } else if self.st.zoom == ZoomMode::Fill {
                    self.st.zoom = ZoomMode::FitAll;
                } else {
                    self.st.zoom = ZoomMode::Fill;
                }
                // Zoom-in lands with the image point under the mouse at the window
                // center, clamped so the window never shows background, and zoom-out
                // recenters.
                // A stated viewport already fills the window on both axes, so aiming
                // at the cursor would only jump the picture.
                if self.st.zoom == ZoomMode::Fill
                    && self.st.img.w > 0.0
                    && self.st.view_scale.is_some()
                    && self.st.viewport.is_none()
                {
                    self.st.target_pan =
                        aim_fill_pan(&self.st, self.input.cursor_position(), win_w, win_h);
                } else {
                    self.st.target_pan = Vec2::ZERO;
                }
            }

            // Before the header arrives the image dimensions are unknown, and every
            // scale and pan reading divides by them.
            if self.st.img.w > 0.0 {
                // The fit modes recompute this every frame, so a resize stays correct.
                let fit_scale = self.st.fit_scale(Vec2::new(win_w, win_h));

                // Ctrl + j/k zoom like `+`/`-`, so a held Ctrl turns the two pan keys
                // into zoom keys, and Ctrl+Shift+j/k keeps the Shift speed.
                let ctrl = self.input.is_key_down(KeyCode::ControlLeft)
                    || self.input.is_key_down(KeyCode::ControlRight);
                let ctrl_zoom_in = ctrl && self.input.is_key_down(KeyCode::KeyJ);
                let ctrl_zoom_out = ctrl && self.input.is_key_down(KeyCode::KeyK);
                // Ctrl moves the zoom keys to the source's own zoom only where the
                // source states one (see `ViewState::states_alt_zoom`).
                let alt_zooms = ctrl && self.st.states_alt_zoom();
                // The physical keys `+` and `-` sit on, which the typed characters
                // above may have taught (see `zoomkeys::TypedKeys`).
                let zoom_in_held = self.input.is_key_down(KeyCode::Equal)
                    || self.input.is_key_down(KeyCode::NumpadAdd)
                    || self
                        .zoom_keys
                        .zoom_in_key()
                        .is_some_and(|k| self.input.is_key_down(k));
                let zoom_out_held = self.input.is_key_down(KeyCode::Minus)
                    || self.input.is_key_down(KeyCode::NumpadSubtract)
                    || self
                        .zoom_keys
                        .zoom_out_key()
                        .is_some_and(|k| self.input.is_key_down(k));
                // Shift+J/K step a spread when the open surface names a spread
                // column, so those two keys do not pan while the step can run, and a
                // book whose surface has not landed yet keeps the doubled pan.
                let spread_keys = shift
                    && self
                        .st
                        .source
                        .as_ref()
                        .is_some_and(|s| s.spread_count() > 0);
                let nav = NavKeys {
                    left: self.input.is_key_down(KeyCode::KeyH)
                        || self.input.is_key_down(KeyCode::ArrowLeft),
                    right: self.input.is_key_down(KeyCode::KeyL)
                        || self.input.is_key_down(KeyCode::ArrowRight),
                    up: (self.input.is_key_down(KeyCode::KeyK) && !ctrl_zoom_out && !spread_keys)
                        || self.input.is_key_down(KeyCode::ArrowUp),
                    down: (self.input.is_key_down(KeyCode::KeyJ) && !ctrl_zoom_in && !spread_keys)
                        || self.input.is_key_down(KeyCode::ArrowDown),
                    // US layouts put the zoom keys on the `=` and `-` keycodes
                    // (numpad included), and another layout puts `+`/`-` on a key the
                    // typed character taught earlier. Polling that keycode reads the
                    // real held state, so a second key going down does not stop the
                    // zoom.
                    // Ctrl moves the same two keys to the source's own zoom (see
                    // `ViewState::alt_zoom`), so the picture's zoom reads them only
                    // while Ctrl is up or the source states none.
                    zoom_in: ctrl_zoom_in || (!alt_zooms && zoom_in_held),
                    zoom_out: ctrl_zoom_out || (!alt_zooms && zoom_out_held),
                    alt_zoom_in: alt_zooms && zoom_in_held,
                    alt_zoom_out: alt_zooms && zoom_out_held,
                };
                // The pan cruise speed scales with the window, so the motion covers
                // the same fraction of the view on any screen size, and Shift
                // multiplies both the pan cruise speed and the zoom rate.
                let motion = self
                    .st
                    .ramps
                    .tick(nav, win_w.max(win_h) * PAN_RATE, dt, shift_speed);
                // Fold the ramped delta into the pan and its target together, so the
                // pan follows the ramp at once and the ease below sees no leftover
                // distance.
                self.st.pan += motion.pan;
                self.st.target_pan += motion.pan;
                // A held `Shift+F` or the right button turns the vertical mouse travel
                // into the free zoom, so the pointer replaces the wheel with one
                // continuous rate: up zooms in and down zooms out, and the capture
                // keeps the travel from stopping at a screen edge.
                // The step comes from this frame's travel, so a held pointer holds the
                // scale.
                let delta = self.input.pointer_travel();
                let zoom_drag = self.capture.zoom_hold();
                if zoom_drag {
                    // The grab edge seeds the anchor, and the drift carries it from
                    // frame to frame.
                    self.st.zoom_anchor = Some(
                        *self
                            .capture
                            .hold_anchor
                            .get_or_insert(self.capture.grab_pos),
                    );
                    if delta.y != 0.0 {
                        // One e-fold of scale per `ZOOM_DRAG_SPAN` of travel, where the
                        // span scales with the window.
                        let span = win_w.max(win_h) * ZOOM_DRAG_SPAN;
                        let r = (-delta.y * ZOOM_DRAG_SPEED / span).exp();
                        let base = self.st.zoom.free_or(fit_scale);
                        // The band is relative to the fit, so a document whose units
                        // make a fit of a thousandth of a pixel still steps one factor
                        // rather than snapping to a floor.
                        self.st.zoom =
                            ZoomMode::Free(base.scaled(r).within(fit_scale, ZOOM_OUT, ZOOM_IN));
                    }
                }
                // A held `r` turns the vertical mouse travel into the image angle,
                // with down clockwise and up counter-clockwise, and each frame adds
                // its travel to the angle on screen, so a new hold continues from it.
                if self.capture.r_capture {
                    // One full turn per `ROTATE_DRAG_SPAN` of travel, where the span
                    // scales with the window.
                    let span = win_w.max(win_h) * ROTATE_DRAG_SPAN;
                    let from = self.st.angle;
                    self.st.angle =
                        rotate::apply_turn(self.st.angle, delta.y * ROTATE_DRAG_SPEED, span);
                    // A pivot turns the image in place: the pan takes the shift the
                    // plain centered turn would move the pivot by, so the point under
                    // the pivot keeps its window spot.
                    keep_pivot(&mut self.st, from, win_w, win_h);
                }

                // The held +/- keys scale the free-zoom factor itself, with a ramped
                // speed, and the on-screen scale takes the ramped factor directly: an
                // exponential ease on top would lag a target that moves every frame,
                // and that lag reads as stepping.
                let zoom_step = motion.zoom;
                if let Some(factor) = zoom_step {
                    let base = self.st.zoom.free_or(fit_scale);
                    self.st.zoom =
                        ZoomMode::Free(base.scaled(factor).within(fit_scale, ZOOM_OUT, ZOOM_IN));
                    // A keyboard zoom centers on the picture, and a `None` anchor falls
                    // back to the window center.
                    self.st.zoom_anchor = None;
                }
                // The ramped factor multiplies the level a source calls its own zoom
                // and never the picture's scale (see `ViewState::set_alt_zoom`).
                let alt_step = motion.alt_zoom;
                if let Some(factor) = alt_step {
                    self.st.set_alt_zoom(self.st.alt_zoom * factor);
                }
                // A `Shift+F` or right-button drag rides the pointer, so its target
                // moves every frame: the ease must stay out of its way.
                let target_scale = self.st.zoom.free_or(fit_scale);

                // The exponential ease only carries a discrete jump (a fit mode change,
                // the wheel, the `f` aim) the rest of the way.
                let prev_scale = self.st.view_scale;
                let alpha = 1.0 - (-dt / EASE_TIME).exp();
                self.st.view_scale = Some(match self.st.view_scale {
                    None => target_scale,
                    // A plane that moved, like a window that did, leaves the scale
                    // measured for the frame before it: a launch eases no picture into
                    // the pane, it shows it there.
                    Some(_) if resized || plane_moved => target_scale,
                    Some(_) if zoom_step.is_some() => target_scale,
                    Some(s) => s.eased(target_scale, alpha),
                });

                // A discrete zoom step (the wheel) replaces the target the held keys
                // build, and anchors the ease at the cursor, so the image point under
                // the mouse stays put while the scale eases.
                let wheel = self.input.wheel_move();
                if wheel != 0.0 {
                    if alt_zooms {
                        // Ctrl and the wheel names the source's own zoom one notch at a
                        // time, and the level on screen walks to it over the ease below.
                        let factor = ALT_ZOOM_STEP.powf(wheel);
                        self.st.aim_alt_zoom(self.st.alt_zoom_target * factor);
                    } else {
                        let factor = 1.25f32.powf(wheel);
                        self.st.zoom = ZoomMode::Free(
                            target_scale
                                .scaled(factor)
                                .within(fit_scale, ZOOM_OUT, ZOOM_IN),
                        );
                        self.st.zoom_anchor = Some(self.input.cursor_position());
                    }
                }
                // The source's own zoom follows the level a notch named with the same
                // ease the picture's scale follows its own.
                // A held key already moved the level itself and wrote the target beside
                // it, so this stands still under a hold.
                self.st.ease_alt_zoom(alpha);
                // A pan rides the captured pointer, and the drag delta is already
                // per-frame: piling the 50 ms pan ease on top of the vsync latency
                // reads as lag.
                let pan_hold = self.capture.left_pan()
                    || (self.capture.f_capture && !self.capture.f_zoom_capture);
                // Any captured pointer (a left drag, a held `f`, or the right button)
                // pans or zooms, and an `r` capture turns the image instead.
                let dragging = self.capture.pointer_captured;
                if dragging {
                    let delta = self.input.pointer_travel();
                    // The virtual cursor follows physical travel 1:1, for the debug
                    // crosshair.
                    self.capture.drag_virtual.x += delta.x;
                    self.capture.drag_virtual.y += delta.y;
                    // A zoom hold beside a pan does not take the vertical axis away: a
                    // left drag during a right-button zoom both scales and moves the
                    // picture.
                    if pan_hold {
                        self.st.target_pan.x += delta.x * self.pan_drag_speed;
                        self.st.target_pan.y += delta.y * self.pan_drag_speed;
                    }
                }

                // Mouse-anchored zoom (free zoom only): while the on-screen scale
                // eases, shift the pan each frame so the image point under the anchor
                // (the cursor when the step started, else the window center) stays
                // fixed. With `offset = center + pan`, that is
                //   offset' = anchor - (anchor - offset) * (scale'/scale).
                //
                // A continuous zoom (the `Shift+F` or right-button hold) replaces its
                // target every frame, so there is no ease to follow and the pan is
                // solved exactly.
                // The anchor also slides a little toward the window center after each
                // frame, so the image point being zoomed into gently recenters, while a
                // held `+`/`-` centers the picture outright and skips the drift.
                let continuous_zoom = self.capture.zoom_hold();
                let scale = self.st.view_scale.unwrap();
                if matches!(self.st.zoom, ZoomMode::Free(_))
                    && let Some(s_old) = prev_scale
                    && ((scale.x - s_old.x).abs() > f32::EPSILON
                        || (scale.y - s_old.y).abs() > f32::EPSILON)
                    && s_old.is_drawable()
                {
                    let center = Vec2 {
                        x: win_w / 2.0,
                        y: win_h / 2.0,
                    };
                    let anchor = self.st.zoom_anchor;
                    let a = anchor.unwrap_or(center);
                    let (ax, ay) = (a.x, a.y);
                    let keyboard_zoom = anchor.is_none();
                    // The offset that holds the anchored surface point still, solved
                    // per axis (see `region::Frame::anchored`).
                    let held = self
                        .st
                        .frame_at(Vec2::new(win_w, win_h), self.st.pan, s_old)
                        .anchored(scale, dim::WindowPoint::new(ax, ay));
                    // A held key zoom skips the drift, and so does an anchor that
                    // already sits at the window center.
                    let centered = a == center;
                    let d = if zoom_step.is_some() || centered {
                        Vec2::ZERO
                    } else {
                        // The drift shares the exponential time constant of the ease.
                        (center - a) * (alpha * ZOOM_ANCHOR_DRIFT)
                    };
                    // The pan and its target move by the same amount, so the anchor
                    // holds without discarding the offset a held pan key added this
                    // frame. A stated viewport places itself at every scale, so the
                    // user's pan takes only what that placement leaves.
                    let placed = self.st.view_pan(scale);
                    let dx = held.x + d.x - placed.x - self.st.pan.x;
                    let dy = held.y + d.y - placed.y - self.st.pan.y;
                    self.st.pan.x += dx;
                    self.st.pan.y += dy;
                    self.st.target_pan.x += dx;
                    self.st.target_pan.y += dy;
                    if !keyboard_zoom {
                        self.st.zoom_anchor = Some(a + d);
                        if continuous_zoom {
                            // The drag anchor carries the drift into the next frame.
                            self.capture.hold_anchor = self.st.zoom_anchor;
                        }
                    }
                    // Ride the pointer along with the drifted image point, which never
                    // runs while a drag has the pointer captured, and keyboard zoom
                    // leaves the cursor wherever it is.
                    if d != Vec2::ZERO && !keyboard_zoom && !self.capture.pointer_captured {
                        tracing::debug!(anchor_x = ax, anchor_y = ay, "zoom drift anchor");
                        place_pointer(&mut self.input, host, self.st.zoom_anchor.unwrap());
                    }
                }

                // Vim-style panning (h/j/k/l and the arrows).
                // The held-key ramps above already moved the pan and its target by this
                // frame's ramped delta, so the ease here only carries a discrete jump
                // (a fit-mode change, the fill aim, a mouse drag) the rest of the way:
                // easing after a target that advances every frame makes the motion lag
                // its own input, and that lag reads as a key press rather than a ramp.
                //
                // A fresh open shows the top of the plane: the fit frames the opening
                // box, and that box starts at the top.
                self.st.align_open_box(win_h);
                // A spread step runs after the align, and the align then sees a target
                // it did not write, so it stays out of the way and the view keeps the
                // spread the step landed on.
                if let Some(step) = spread_step
                    && self.st.step_spread(step, win_h)
                {
                    // `VV_PAGE_GLIDE=0` asks for the step to land in the frame of the
                    // press, so the pan and its target are written together.
                    if self.page_glide.is_none() {
                        self.st.pan = self.st.target_pan;
                        self.st.spread_glide = None;
                    }
                    // The landing spread is known now, so its raster patch paints on a
                    // worker for a source whose list cannot draw it.
                    self.st
                        .prefetch_spread(Vec2::new(win_w, win_h), &r.uploader());
                }
                // A resize frame snaps the pan too, so it does not glide after the new
                // fit offset.
                if resized {
                    self.st.pan = self.st.target_pan;
                }
                // While dragging, the image sticks to the cursor, and only the
                // zoom-anchor shift above touches pan.
                if dragging {
                    self.st.pan = self.st.target_pan;
                }
                // A page step glides at the ease it was given at launch, and any other
                // motion of the target ends the glide and takes the ordinary ease.
                let gliding = self
                    .st
                    .spread_glide
                    .is_some_and(|goal| (goal - self.st.target_pan).length() <= 0.5);
                if !gliding {
                    self.st.spread_glide = None;
                }
                let ease_time = if gliding {
                    self.page_glide.unwrap_or(EASE_TIME)
                } else {
                    EASE_TIME
                };
                let pan_alpha = 1.0 - (-dt / ease_time).exp();
                self.st.pan.x += (self.st.target_pan.x - self.st.pan.x) * pan_alpha;
                self.st.pan.y += (self.st.target_pan.y - self.st.pan.y) * pan_alpha;
                // Snap when the residual glide is sub-pixel.
                if (self.st.target_pan.x - self.st.pan.x).abs() < 0.25 {
                    self.st.pan.x = self.st.target_pan.x;
                }
                if (self.st.target_pan.y - self.st.pan.y).abs() < 0.25 {
                    self.st.pan.y = self.st.target_pan.y;
                }
                // The step ends once the pan lands on the spread.
                if self.st.pan == self.st.target_pan {
                    self.st.spread_glide = None;
                }
                // `v` region selection: the press anchors at the picture point under the
                // pointer, the pointer moves the opposite corner, and the release keeps
                // the rect.
                // A press inside the kept region carries that rect instead and keeps its
                // size, so `v` both spans and moves, and a press that releases without
                // travel commits nothing.
                // The rect lives in source units, so a pan, a zoom and a turn keep the
                // region on the picture while the drag runs.
                let img = dim::SurfaceSize::new(self.st.img.w, self.st.img.h);
                let frame = self.st.frame(Vec2::new(win_w, win_h));
                if v_key
                    && self.region_drag.is_none()
                    && !self.capture.pointer_captured
                    && let Some(frame) = frame
                {
                    let mouse = dim::window_point(self.input.cursor_position());
                    let drag = region_sel::press(
                        frame.to_image(mouse),
                        mouse,
                        img,
                        self.st.selection,
                        v_square_edge,
                    );
                    self.region_drag = Some(drag);
                    tracing::debug!(
                        mouse_x = mouse.x,
                        mouse_y = mouse.y,
                        anchor_x = drag.anchor.x,
                        anchor_y = drag.anchor.y,
                        press = ?drag.press,
                        "region grab"
                    );
                }
                // `!key_down` also covers a press and release that land inside one
                // frame, like the `f` and `r` halves.
                if let Some(drag) = self.region_drag
                    && !self.input.is_key_down(KeyCode::KeyV)
                {
                    // The release reads the same rect the draw shows, so the committed
                    // region is the one on screen.
                    self.st.selection = selection_rect(
                        self.st.frame(Vec2::new(win_w, win_h)),
                        None,
                        Some(drag),
                        dim::window_point(self.input.cursor_position()),
                    );
                    self.region_drag = None;
                    tracing::debug!(
                        region = ?self.st.selection.map(|r| (
                            r.min_x(),
                            r.min_y(),
                            r.width(),
                            r.height()
                        )),
                        "region release"
                    );
                }
            } // self.st.img.w > 0.0: fit/pan math needs known dimensions
        }

        // The visible-region patch of a vector file: adopt a parsed source and a
        // finished paint, then repaint once the view holds still.
        if self.st.mode == Mode::Image {
            self.st.drain_crops();
            // A caller that adopted a source had no window to name, so the box the
            // window shows is asked for here (see `ViewState::request_box_scene`).
            self.st.request_box_scene(Vec2::new(win_w, win_h));
            self.st
                .tick_crop(Instant::now(), Vec2::new(win_w, win_h), &r.uploader());
        }

        // `VV_BLUR_BG` in the grid mode: the background follows the selected entry
        // with a slow crossfade.
        if self.st.mode == Mode::Grid
            && let (Some(bg), Some(g)) = (self.st.blur_bg.as_mut(), self.grid.as_ref())
            && let Some(e) = g.entries.get(g.selected)
            && let Some(data) = &e.blur
        {
            bg.transition(&r.uploader(), data, e.id);
        }

        // The region the image view marks now, read before the draw borrows `rl`. A
        // drag in flight answers a fresh rect from the pointer position, so the veil
        // and the border follow the cursor every frame.
        let selection = if self.st.mode == Mode::Image {
            selection_rect(
                self.st.frame(Vec2::new(win_w, win_h)),
                self.st.selection,
                self.region_drag,
                dim::window_point(self.input.cursor_position()),
            )
        } else {
            None
        };

        // The session's first picture has landed, or the wait for it ends here: the
        // list the last frame drew, a raster paint of the plane this window frames,
        // or the clock.
        // A launch that draws its grid has shown its first picture already, and so
        // has a document: its cell's page is a picture placed in that page's slot
        // and sized by the page (`ViewState::cell_box`).
        self.opening = self.opening
            && self.st.mode == Mode::Image
            && self.st.cell_box.is_none()
            && !self.st.list_drawn
            && !self.st.holds_plane_paint()
            && self.elapsed < OPENING_WAIT;

        if self.st.mode == Mode::Grid {
            // `VV_BLUR_BG`: the blurred background draws before the grid, so the
            // fades run under the thumbnails.
            if let Some(bg) = &mut self.st.blur_bg {
                bg.draw(r, WinW::new(win_w), WinH::new(win_h));
            }
            // A blank launch holds no grid, so nothing draws over the clear.
            if let Some(grid) = self.grid.as_ref() {
                grid.draw(r, (WinW::new(win_w), WinH::new(win_h)));
            }
        } else {
            // `VV_BLUR_BG`: the blurred copy of the image, scaled to cover the whole
            // window (fit on the narrower side, the other axis cropped) behind the
            // sharp image.
            // A launch that still waits for its picture draws no background: that
            // copy is the picture of the window before this one.
            if !self.opening
                && let Some(bg) = &mut self.st.blur_bg
            {
                bg.draw(r, WinW::new(win_w), WinH::new(win_h));
            }
            // A source that answers primitives draws them at any zoom: the list is in
            // surface units, so the frame's transform places it and there is no patch
            // to paint. The list *is* the picture.
            // A frame the list cannot paint yet shows what this view keeps behind it:
            // a region patch is the plane at the window's own scale, so a view that
            // holds one paints it, and a view without one keeps the paint the pass
            // already has (see `vv_gpu::display::Fallback`).
            // A treemap is the second kind on most frames of a drag: its plane takes
            // the shape of the window, so every plane it lands on drops the patch, and
            // the whole-plane texture holds the layout of a window the drag has left.
            let fallback = if self.st.holds_patch() {
                Fallback::Nothing
            } else {
                Fallback::LastPaint
            };
            // The pass holds the paint of the picture it drew last, and a frame of
            // another plane places that paint over this one, so a step to the next
            // file would show the file before it until the first encode came back
            // (see `vv_gpu::display::Fallback`).
            // A window that moved is not another picture, so the counter tells the two
            // apart and the plane does not.
            if self.st.picture_gen != self.painted_gen {
                self.painted_gen = self.st.picture_gen;
                self.scene_pass.forget();
            }
            let listed = match (
                self.st.scene.clone(),
                self.st.frame(Vec2::new(win_w, win_h)),
            ) {
                (Some(list), Some(frame)) => self.scene_pass.draw(
                    r,
                    &self.device,
                    &self.queue,
                    &list,
                    Request {
                        frame: &frame,
                        size,
                        fallback,
                        ahead: self.st.spread_aims(Vec2::new(win_w, win_h)),
                        // The box the list on screen answers, so the pass knows how
                        // wide its ink reaches.
                        list_box: self.st.scene_box,
                    },
                ),
                _ => false,
            };
            // What this frame drew is what the next one may skip (see
            // `ViewState::wants_patch`).
            self.st.list_drawn = listed;
            // The region patch covers the window on its own, so the whole-image
            // texture draws only where the patch cannot reach: the frames of a resize
            // or a pan that outran the repaint, and both over the same pixels would
            // double the alpha of an antialiased edge.
            // A launch that still waits for its picture draws no raster paint and no
            // patch (see [`OPENING_WAIT`]): both would be pictures the next frames
            // replace.
            if !self.opening && !listed && !patch_covers(&self.st, win_w, win_h) {
                if let Some(texture) = &self.st.view_tex {
                    // The image turns around its own center on screen, which is the pan
                    // offset on top of the window middle.
                    let center =
                        Vec2::new(win_w / 2.0 + self.st.pan.x, win_h / 2.0 + self.st.pan.y);
                    let scale = self.st.view_scale.unwrap().coarsest();
                    // A texture of another shape holds the paint of the plane the window
                    // left, so it draws at its own shape instead (see
                    // [`plane_drawn_at`]).
                    draw_turned(
                        r,
                        texture,
                        plane_drawn_at(
                            self.st.img,
                            (texture.width(), texture.height()),
                            Vec2::new(win_w, win_h),
                            scale,
                        ),
                        scale,
                        center,
                        self.st.angle,
                        view_filter(self.st.pixelated),
                    );
                } else if let Some(g) = self.grid.as_ref()
                    && let Some(id) = self.st.open_id
                    && let Some(e) = g.index_of(id).and_then(|i| g.entries.get(i))
                    // The decoded thumb first, then its few-byte placeholder.
                    && let Some(tex) = e.cell.texture()
                {
                    // No full-res frame yet, so the entry thumb shows instead of a
                    // black frame, or its ThumbHash placeholder while the thumb itself
                    // still decodes.
                    // A book's cell holds page 0 and never the whole book, so that
                    // picture lands in the page slot (see [`draw_cell`]).
                    draw_cell(
                        r,
                        &self.st,
                        tex,
                        Size {
                            w: e.width.as_f32(),
                            h: e.height.as_f32(),
                        },
                        Vec2::new(win_w, win_h),
                    );
                }
            }
            // The region patches draw turned and scaled like the image, so their
            // pixels land where the whole-image texture would put them, and a patch
            // that still matches the view scale lands on whole window pixels (see
            // `draw_patch`), so its text stays sharp.
            if !self.opening
                && !listed
                && let Some(frame) = self.st.frame(Vec2::new(win_w, win_h))
            {
                for patch in self
                    .st
                    .crop
                    .iter()
                    .chain(self.st.prefetch.on_screen_patch())
                {
                    draw_patch(r, patch, &frame, view_filter(self.st.pixelated));
                }
            }
            // A region selection dims the picture outside it and marks the rect with
            // a bright border, and the bands draw over the whole image and the patches,
            // so the dim holds whatever the view paints below it.
            if let Some(selection) = selection
                && let Some(frame) = self.st.frame(Vec2::new(win_w, win_h))
            {
                draw_selection(r, frame, selection);
            }
            // The debug level: while the pointer is captured, a crosshair marks where
            // vv thinks the pointer is (clamped to the window), and a ring marks the
            // grab point, so a wrong restore is visible.
            if debug && self.capture.pointer_captured {
                let vx = self.capture.drag_virtual.x.clamp(0.0, win_w);
                let vy = self.capture.drag_virtual.y.clamp(0.0, win_h);
                r.circle(
                    Vec2::new(self.capture.grab_pos.x, self.capture.grab_pos.y),
                    6.0,
                    Color::SKYBLUE,
                );
                r.line_v(
                    Vec2::new(vx - 12.0, vy),
                    Vec2::new(vx + 12.0, vy),
                    Color::YELLOW,
                );
                r.line_v(
                    Vec2::new(vx, vy - 12.0),
                    Vec2::new(vx, vy + 12.0),
                    Color::YELLOW,
                );
            }
        }
        if let Some(started) = frame_started {
            let ms = ms_since(started);
            if ms > 50.0 {
                tracing::debug!(ms = ms, "slow frame");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Capture, Launch, navigation_target, open_initial};
    use crate::draw::Vec2;

    /// The release is decided by [`Capture::holds_capture`], which is the one place
    /// the frame asks whether a gesture still holds the pointer.
    #[test]
    fn a_left_drag_outlives_the_zoom_it_joined() {
        let right = Capture {
            pointer_captured: true,
            zoom_btn_capture: true,
            hold_anchor: Some(Vec2::new(4.0, 9.0)),
            ..Capture::default()
        };
        // The zoom alone holds the capture, and the left drag is not on.
        assert!(right.holds_capture());
        assert!(!right.left_pan());

        // The left press joins the capture, so the zoom's release leaves it to
        // the drag.
        let joined = Capture {
            left_drag: true,
            ..right
        };
        assert!(joined.left_pan());
        let zoom_over = Capture {
            zoom_btn_capture: false,
            ..joined
        };
        assert!(
            zoom_over.holds_capture(),
            "a left drag keeps the grab a right-button zoom ended"
        );

        // Both latches drop, and giving the capture back is the frame's call.
        let let_go = Capture {
            left_drag: false,
            ..zoom_over
        };
        assert!(!let_go.holds_capture());
    }

    /// The zoom hold has two sources, and the pan latch is not one of them.
    #[test]
    fn the_zoom_hold_reads_the_key_and_the_button() {
        let f_pan = Capture {
            pointer_captured: true,
            f_capture: true,
            ..Capture::default()
        };
        assert!(!f_pan.zoom_hold(), "a plain `f` hold pans");
        assert!(f_pan.holds_capture());
        assert!(!f_pan.left_pan(), "`f` keeps the pan latch out of it");

        let f_zoom = Capture {
            f_zoom_capture: true,
            ..f_pan
        };
        assert!(f_zoom.zoom_hold());
        let right = Capture {
            zoom_btn_capture: true,
            ..Capture::default()
        };
        assert!(right.zoom_hold(), "the button zooms with no key behind it");
        assert!(!Capture::default().zoom_hold(), "no hold, no zoom");

        // `r` turns the image, so it holds the capture without a pan.
        let r_hold = Capture {
            pointer_captured: true,
            r_capture: true,
            ..Capture::default()
        };
        assert!(r_hold.holds_capture());
        assert!(!r_hold.left_pan());
    }

    #[test]
    fn navigation_to_the_open_entry_is_no_navigation() {
        assert_eq!(navigation_target(4, 0, 5), None, "already on the last");
        assert_eq!(navigation_target(0, 0, 1), None, "the only entry");
        assert_eq!(navigation_target(0, 0, 5), None, "already on the first");
        assert_eq!(navigation_target(4, 1, 5), None, "past the last");
        assert_eq!(navigation_target(0, -1, 5), None, "before the first");
        assert_eq!(navigation_target(4, -4, 5), Some(0), "last to first");
        assert_eq!(navigation_target(0, 4, 5), Some(4), "first to last");
        assert_eq!(navigation_target(2, -1, 5), Some(1), "one step back");
    }

    #[test]
    fn a_pane_that_draws_no_grid_opens_the_first_entry() {
        assert_eq!(open_initial(false, false, 12), Some(0));
        assert_eq!(open_initial(false, false, 1), Some(0));
        // Nothing to open in an empty directory or in a document launch.
        assert_eq!(open_initial(false, false, 0), None);
        assert_eq!(open_initial(false, true, 1), None);
        // A window that draws the grid opens only a one-image directory, so `ESC`
        // still has a grid to return to.
        assert_eq!(open_initial(true, false, 12), None);
        assert_eq!(open_initial(true, false, 1), Some(0));
        assert_eq!(open_initial(true, false, 0), None);
        assert_eq!(open_initial(true, true, 1), None);
    }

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
