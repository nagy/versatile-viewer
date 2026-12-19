//! The open stage: loading a launch, draining pushed content and moving between
//! the grid and the image view.
//!
//! This module owns the window-size and loader bookkeeping of a frame, the title
//! and prefetch plan that read them, and the entry transitions the gesture stage
//! asks for: a grid open, a return to the grid, a previous/next step and a quit.
//! It keeps the streaming loader drain and its failure policy together with the
//! launch and push installs that start a loader.

use std::{
    borrow::Cow,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, mpsc::Sender},
};

use anyhow::{Result, bail};

use super::{
    FrameCtx, Host, Launch, Viewer,
    gesture::{Gesture, Outcome as GestureOutcome, Transition},
};
use crate::{
    DecodedImage,
    dim::{ImgH, ImgW, PreviewPx, WinH, WinW},
    draw::Vec2,
    grid::{DecodeFailure, Grid, Plan},
    input::Input,
    loader::{DecodeMsg, LoadError, Loader},
    map_view::MapView,
    push::{self, Shown},
    region,
    render::Renderer,
    scene_file::Scene,
    surface::{Crop, Size, Surface, View, open_book_surface, open_bytes},
    texture::{Ready, Texture},
    view::{CropState, Mode, ViewState, attach_blur_bg, put_back_view, same_plane, show_entry},
};

/// The entry a launch opens before the user presses anything, if any.
///
/// A window that draws the grid opens the only entry of a one-image directory and
/// shows the grid otherwise, so `ESC` has somewhere to go. That one entry has no
/// grid mode to return to, because a grid of one cell shows the picture the
/// window already shows. A host pane draws the image view only, and a document
/// launch already carries its picture.
pub(super) const fn open_initial(
    shows_grid: bool,
    single_plane: bool,
    entries: usize,
) -> Option<usize> {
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
pub(super) fn navigation_target(cur: usize, delta: i64, entries: usize) -> Option<usize> {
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
pub(super) fn image_title(img_path: &Path) -> String {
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
pub(super) fn window_title(path: &Path, dir_grid: Option<&Grid>) -> String {
    let abs: PathBuf = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    match dir_grid {
        Some(g) => grid_title(&abs, g.entries.len()),
        None => image_title(&abs),
    }
}

/// Whether the image view has a grid to go back to.
///
/// A grid of one cell shows the picture the window already shows, so a lone
/// picture or a lone book keeps the image view and `ESC`, `Enter` and the
/// background `f` tap stay inert there.
pub(super) fn grid_behind(grid: Option<&Grid>) -> bool {
    grid.is_some_and(|grid| grid.entries.len() > 1)
}

/// Track the window size, answering whether this frame is a resize frame.
///
/// `is_window_resized()` can miss a WM-reflow resize that lands around the time
/// the window becomes visible (a tiling WM shrinks the freshly spawned window into
/// its tile), so any size difference from the previous frame counts as a resize
/// frame.
pub(super) fn track_resize(last_win: &mut Option<(f32, f32)>, win: Vec2) -> bool {
    let now = (win.x, win.y);
    let resized = *last_win != Some(now);
    *last_win = Some(now);
    resized
}

/// Hand the window to the open source, answering whether the plane moved.
///
/// A source that lays itself out for the window (a treemap) takes the frame the
/// window holds now, so the fit covers it edge to edge and the window color never
/// shows between two rectangles. The call runs every frame, because a source
/// reaches the view after the open that asked for it, and its answer says whether
/// the plane moved: this frame then measures the fit again rather than easing from
/// the plane before it.
pub(super) fn frame_for_window(st: &mut ViewState, win: Vec2) -> bool {
    st.mode == Mode::Image && st.frame_window(win)
}

/// A picture that arrived from outside the process, ready to show.
///
/// The worker that opened it rendered the box a fresh open frames, so the main
/// thread only installs the texture and the framing.
pub(super) struct Pushed {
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
pub(super) enum Opening {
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

/// Return from the image view to the grid, releasing every image-view latch.
///
/// The grid reads no press and no release edge, so every latch drops here rather
/// than waiting for a release this mode never sees, and the pointer comes back
/// before the grid click handling needs a cursor.
pub(super) fn return_to_grid(
    st: &mut ViewState,
    grid: &mut Option<Grid>,
    gesture: &mut Gesture,
    input: &mut Input,
    host: &mut dyn Host,
    win: (WinW, WinH),
) {
    gesture.release_all(input, host);
    // The region belongs to the image view.
    gesture.region_drag = None;
    st.selection = None;
    st.mode = Mode::Grid;
    // The shown texture goes back to its grid entry, which becomes the
    // grid selection.
    put_back_view(grid, &mut st.view_from_grid, &mut st.view_tex);
    if let Some(id) = st.open_id.take()
        && let Some(g) = grid.as_mut()
        && let Some(i) = g.index_of(id)
    {
        g.selected = i;
        // A scrolled grid must bring the entry back on screen.
        g.ensure_visible(win.0, win.1);
    }
    st.loader = None; // cancels a still-running stream
    st.view_loading = false;
    st.close_crop();
}

fn navigate(
    st: &mut ViewState,
    grid: &mut Option<Grid>,
    r: &Renderer,
    win: (WinW, WinH),
    delta: i64,
) {
    let Some(cur) = st
        .open_id
        .and_then(|id| grid.as_ref().and_then(|g| g.index_of(id)))
    else {
        return;
    };
    let n = grid.as_ref().map_or(0, |g| g.entries.len());
    if let Some(j) = navigation_target(cur, delta, n) {
        put_back_view(grid, &mut st.view_from_grid, &mut st.view_tex);
        if let Some(g) = grid.as_mut() {
            show_entry(st, g, j, r, win, true);
        }
    }
}

impl Viewer {
    /// Drain pushed content, track the window and load the current source for one
    /// frame.
    pub(super) fn load(&mut self, host: &mut dyn Host, ctx: &mut FrameCtx) -> Result<()> {
        // Pushed content lands before the frame reads the view, so the picture a
        // caller pushed paints in the frame that follows its worker.
        while let Ok(pushed) = self.pushed_rx.try_recv() {
            self.apply_pushed(pushed);
        }
        let win = ctx.win();

        let resized = track_resize(&mut self.last_win, win);
        ctx.resized = resized;
        self.resize_followup = resized;

        // A map owns its own tiles, input and title; the picture loader and grid
        // have nothing to drain while it is on screen.
        if self.st.mode == Mode::Map {
            return Ok(());
        }

        // A source that lays itself out for the window (a treemap) takes the frame
        // the window holds now, so the fit covers it edge to edge and the window
        // color never shows between two rectangles.
        // The call runs every frame, because a source reaches the view after the open
        // that asked for it, and its answer says whether the plane moved: this frame
        // then measures the fit again rather than easing from the plane before it.
        let mut plane_moved = false;
        if self.st.mode == Mode::Image {
            plane_moved = frame_for_window(&mut self.st, win);
            // The base picture follows the plane once the window holds still, so a
            // drag spawns one worker and not one per frame.
            if !resized {
                self.st.refresh_plane(&self.renderer.uploader());
            }
        }

        self.update_title(host);
        self.load_prefetch((WinW::new(ctx.win_w), WinH::new(ctx.win_h)));
        plane_moved |= self.drain_image(win, (WinW::new(ctx.win_w), WinH::new(ctx.win_h)))?;
        ctx.plane_moved |= plane_moved;
        Ok(())
    }

    /// Follow the map's status line in the window title.
    pub(super) fn update_map_title(&mut self, host: &mut dyn Host) {
        if !self.shows_grid {
            return;
        }
        let Some(map) = self.map.as_ref() else {
            return;
        };
        let title = map.title();
        if self.map_title.as_deref() != Some(title.as_str()) {
            host.set_title(&title);
            self.map_title = Some(title);
        }
    }

    /// Follow the open image in the window title, or return to the launch title
    /// in the grid mode.
    ///
    /// A host pane owns no title: its `WM_NAME` is not a decoration that a window
    /// manager reads.
    fn update_title(&mut self, host: &mut dyn Host) {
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
    }

    /// Hand the grid its prefetch priority for this frame.
    ///
    /// The neighbors of the selected entry in the grid mode, and the previous and
    /// next entries in image mode. While the image view still waits for its own
    /// decode, only the open entry decodes and the rest of the queue pauses, so the
    /// visible image gets all the cores.
    fn load_prefetch(&mut self, win: (WinW, WinH)) {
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
                g.prefetch_neighbors(g.selected, win.0, win.1),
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
            g.load_pending(plan, &priority, win);
        }
    }

    /// Drain image-mode work: a grid decode takeover, the streaming loader and its
    /// failure policy.
    ///
    /// Answers whether the plane moved after that work.
    fn drain_image(&mut self, win: Vec2, win_px: (WinW, WinH)) -> Result<bool> {
        if self.st.mode != Mode::Image {
            return Ok(false);
        }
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
                        show_entry(&mut self.st, g, i, &self.renderer, win_px, false);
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
            self.apply_loader_msg(msg, &mut open_failed)?;
        }
        if let Some(reason) = open_failed {
            // A host pane has no grid to fall back to, and neither has a grid of
            // one cell, so the picture is the whole contract and the process
            // stops with the reason.
            if !self.shows_grid || !grid_behind(self.grid.as_ref()) {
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
        Ok(frame_for_window(&mut self.st, win))
    }

    /// Apply one streaming-loader message to the view.
    fn apply_loader_msg(
        &mut self,
        msg: std::result::Result<DecodeMsg, LoadError>,
        open_failed: &mut Option<String>,
    ) -> Result<()> {
        match msg {
            Ok(DecodeMsg::Header { width, height }) => {
                self.loader_header(width, height);
                Ok(())
            }
            Ok(DecodeMsg::Preview { frame, blur, patch }) => {
                self.loader_preview(frame, blur.as_ref(), patch)
            }
            Ok(DecodeMsg::Done {
                frame,
                blur,
                ms,
                previews,
            }) => self.loader_done(frame, blur.as_ref(), ms, previews),
            Err(err) => {
                tracing::warn!(err = %err, "open failed");
                *open_failed = Some(err.to_string());
                Ok(())
            }
        }
    }

    /// Announce the streaming loader's plane dimensions.
    fn loader_header(&mut self, width: ImgW, height: ImgH) {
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
            return;
        }
        // Dimensions known: fit down at once (the ease
        // block only runs from the next frame on).
        self.st.img = announced;
        self.st.refit_open();
    }

    /// Install one preview frame from the streaming loader.
    fn loader_preview(
        &mut self,
        frame: Ready,
        blur: Option<&DecodedImage>,
        patch: Option<region::Patch>,
    ) -> Result<()> {
        let texture = frame.upload(&self.renderer.uploader())?;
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
            &self.renderer.uploader(),
            blur,
            self.st.open_id,
        );
        Ok(())
    }

    /// Install the final frame from the streaming loader.
    fn loader_done(
        &mut self,
        frame: Ready,
        blur: Option<&DecodedImage>,
        ms: f64,
        previews: u32,
    ) -> Result<()> {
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
            self.st.view_tex = Some(frame.upload(&self.renderer.uploader())?);
        } else {
            self.st.plane_stale = true;
        }
        attach_blur_bg(
            &mut self.st.blur_bg,
            &self.renderer.uploader(),
            blur,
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
        Ok(())
    }

    /// Apply the gestures' open and quit outcomes.
    pub(super) fn apply_transition(
        &mut self,
        host: &mut dyn Host,
        outcome: &GestureOutcome,
        win: (WinW, WinH),
    ) {
        if outcome.quit {
            self.quit = true;
        }
        let Some(transition) = outcome.transition else {
            return;
        };
        match transition {
            Transition::GridOpen(i) => {
                if let Some(grid) = self.grid.as_mut() {
                    show_entry(&mut self.st, grid, i, &self.renderer, win, true);
                }
            }
            Transition::ReturnToGrid => return_to_grid(
                &mut self.st,
                &mut self.grid,
                &mut self.gesture,
                &mut self.input,
                host,
                win,
            ),
            Transition::Navigate(delta) => {
                navigate(&mut self.st, &mut self.grid, &self.renderer, win, delta);
            }
        }
    }

    /// Show a `.pmtiles` launch as a local map.
    fn start_map(&mut self, map: crate::map::Map, label: String) {
        map.set_wake(self.wake.clone());
        let mut view = MapView::new_with_wake(map, self.wake.clone());
        view.set_scale_factor(self.scale_factor);
        if self.recolor || crate::theme::system_prefers_dark() {
            view.set_dark(true);
        }
        self.map = Some(view);
        self.map_title = None;
        self.st.mode = Mode::Map;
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
        if let Some(blur) = self.st.blur_bg.as_mut() {
            blur.settle();
        }
        self.opening = false;
        self.label = label;
        self.planes = 1;
    }

    /// Upload the launch frame and start the background passes.
    ///
    /// The decode ran before a window existed, so this is the first moment a texture
    /// can exist.
    pub(super) fn start_launch(&mut self, launch: Launch, size: (u32, u32)) {
        let Launch {
            grid,
            decoded,
            scene,
            source,
            open_box,
            blur,
            single_plane,
            label,
            map,
            ..
        } = launch;
        if let Some(map) = map {
            self.start_map(map, label);
            return;
        }
        self.map = None;
        self.map_title = None;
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
                self.wake.clone(),
            ));
        }
        // The grid listed its directory before the window existed; the decodes and
        // the placeholder pass upload their own textures, so they start here.
        if let Some(grid) = self.grid.as_mut() {
            grid.set_wake(self.wake.clone());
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

    /// Put a plane and its list into the view, dropping whatever it held.
    ///
    /// A list has no raster, so the view adopts no source: a source is what repaints
    /// a region, and the list draws at every zoom on its own.
    /// The adopt is also what drops the list, the viewport and the patches of the
    /// plane the view held, so it runs before the new ones are set.
    pub(super) fn show_scene(&mut self, scene: Scene) {
        // A caller that handed over a plane and a list asked to see it.
        self.map = None;
        self.map_title = None;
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

    /// Open a pushed picture on a worker.
    ///
    /// The worker renders the region a fresh open frames: the whole plane for a
    /// picture, and the first spread for a document, because a whole book costs one
    /// page render per page. The upload also runs there, so the main thread only
    /// draws.
    pub(super) fn push_async(
        &mut self,
        reply: Sender<std::result::Result<Shown, String>>,
        opening: Opening,
    ) {
        let uploader = self.renderer.uploader();
        let tx = self.pushed_tx.clone();
        let label = opening.label();
        let wake = self.wake.clone();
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
            if tx
                .send(Pushed {
                    texture,
                    source,
                    size,
                    planes,
                    open_box,
                    cell_box,
                    label,
                })
                .is_ok()
            {
                wake.wake();
            }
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
        self.map = None;
        self.map_title = None;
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
    pub(super) fn clear(&mut self) {
        self.map = None;
        self.map_title = None;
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
}

#[cfg(test)]
mod tests {
    use std::{sync::Mutex, time::Duration};

    use super::*;
    use crate::{
        draw::Color,
        fixtures::{RecordingHost, view_state},
        region, region_sel,
        scene::{Paint, Primitive},
        surface::{ChunkSource, SurfaceError},
        view::ZoomMode,
        viewer::{
            advance,
            gesture::{Capture, Outcome as GestureOutcome},
        },
    };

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

    /// Return-to-grid drops the capture latch, the region drag and the kept
    /// selection, and gives the pointer back through the host.
    #[test]
    fn return_to_grid_drops_capture_and_region_and_returns_the_pointer() {
        let mut st = view_state();
        st.mode = Mode::Image;
        st.selection = Some(region::crop(1.0, 2.0, 3.0, 4.0));
        let mut grid: Option<Grid> = None;
        let mut gesture = Gesture::new();
        gesture.capture = Capture {
            pointer_captured: true,
            left_drag: true,
            grab_pos: Vec2::new(20.0, 30.0),
            drag_virtual: Vec2::new(25.0, 35.0),
            ..Capture::default()
        };
        gesture.region_drag = Some(region_sel::Drag::new(
            crate::dim::SurfacePoint::new(5.0, 6.0),
            crate::dim::WindowPoint::new(20.0, 30.0),
            false,
        ));
        let mut input = Input::default();
        input.capture(true);
        let mut host = RecordingHost::default();

        return_to_grid(
            &mut st,
            &mut grid,
            &mut gesture,
            &mut input,
            &mut host,
            (WinW::new(100.0), WinH::new(100.0)),
        );

        assert!(matches!(st.mode, Mode::Grid));
        assert_eq!(st.selection, None);
        assert!(gesture.region_drag.is_none());
        assert!(!gesture.capture.pointer_captured);
        assert_eq!(host.releases, 1, "the pointer is handed back");
        assert_eq!(
            host.placements,
            vec![Vec2::new(20.0, 30.0)],
            "the pointer returns to the grab point"
        );
        assert_eq!(
            input.cursor_position(),
            Vec2::new(20.0, 30.0),
            "the logical pointer follows the place"
        );
    }

    /// A source that lays itself out for the window answers a new plane and a new
    /// display list, and the view reframes without a Vulkan device.
    struct WindowFollower {
        plane: Mutex<Size>,
    }

    impl Surface for WindowFollower {
        fn plane_count(&self) -> usize {
            1
        }

        fn bounds(&self, plane: usize) -> std::result::Result<Size, SurfaceError> {
            if plane != 0 {
                return Err(SurfaceError::Plane(plane));
            }
            Ok(*self.plane.lock().expect("the plane"))
        }

        fn render_whole(
            &self,
            _plane: usize,
            _scale: f32,
        ) -> std::result::Result<DecodedImage, SurfaceError> {
            Err(SurfaceError::Unsupported(
                "a window-following map paints a display list".into(),
            ))
        }

        fn progressive(&self) -> std::result::Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
            Ok(None)
        }

        fn display(
            &self,
            plane: usize,
        ) -> std::result::Result<Option<Arc<[Primitive]>>, SurfaceError> {
            let rect = self.bounds(plane)?.whole();
            Ok(Some(Arc::from(vec![Primitive::Rect {
                rect: crate::scene::rect_of(rect),
                paint: Paint::Solid(Color::new(1, 2, 3, 255)),
            }])))
        }

        fn frame_window(&self, win: Size) -> bool {
            let mut plane = self.plane.lock().expect("the plane");
            let next = Size { w: win.w, h: win.h };
            let moved = *plane != next;
            *plane = next;
            moved
        }

        fn can_refine(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_window_following_source_reframes_its_plane_without_a_gpu() {
        let win = Vec2::new(800.0, 600.0);
        let old = Size { w: 300.0, h: 200.0 };
        let source: Arc<dyn Surface> = Arc::new(WindowFollower {
            plane: Mutex::new(old),
        });
        let mut st = view_state();
        st.mode = Mode::Image;
        st.zoom = ZoomMode::FitAll;
        st.img = old;
        st.view_scale = Some(region::Scale::uniform(0.5));
        st.source = Some(Arc::clone(&source));

        let mut last_win = None;
        assert!(track_resize(&mut last_win, win), "the first window is new");
        assert!(
            !track_resize(&mut last_win, win),
            "the same size is no resize"
        );

        let moved = frame_for_window(&mut st, win);
        assert!(moved, "the source answers a new plane for the window");
        assert_eq!(st.img, Size { w: 800.0, h: 600.0 });
        assert!(
            st.plane_stale,
            "the paint on screen is stale until the repaint lands"
        );

        let mut input = Input::default();
        let mut gesture = Gesture::new();
        let mut host = RecordingHost::default();
        let acted = GestureOutcome::default();
        let ctx = advance::Context {
            win,
            dt: 1.0 / 60.0,
            resized: false,
            plane_moved: moved,
            shift: false,
            pan_drag_speed: 1.0,
            page_glide: Some(0.05),
        };
        advance::run(&mut st, &mut input, &mut gesture, &mut host, &ctx, &acted);
        assert_eq!(
            st.view_scale,
            Some(region::Scale::uniform(1.0)),
            "the fit snaps to the new plane instead of easing from the old one"
        );

        // The scene list for the new plane lands on its worker without a device.
        st.request_scene();
        let mut landed = false;
        for _ in 0..200 {
            st.drain_crops();
            if st.scene.is_some() {
                landed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(landed, "the source's display list lands for the new plane");
        let list = st.scene.as_ref().expect("the list");
        assert_eq!(list.len(), 1);
        let Primitive::Rect { rect, .. } = &list[0] else {
            panic!("expected a rect");
        };
        assert_eq!((rect.width(), rect.height()), (800.0, 600.0));
    }
}
