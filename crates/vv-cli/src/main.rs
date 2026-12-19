// Casts sit on the f32 (window, source) to usize/u32 (index) boundary, and every
// value here stays far below the f32 exact-integer range, so the pedantic cast
// lints are noise.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // win_w/win_h and friends are natural paired names in window math.
    clippy::similar_names
)]

//! The binary: the window, the surface, the swapchain, the command line and
//! the frame loop that drives a [`vv_view::viewer::Viewer`].
//!
//! This is one of the two hosts of that seam, and `examples/viewer_host.rs` is
//! the other. Everything that needs a window or a raw `winit` event lives here,
//! so no view code reads one.
//!
//! Usage: `vv [--mcp] [--wid <id>] [--scene <file>] [--style <file>] [<image-path-or-directory>]`
//!
//! `--scene` draws a plane and a display list that a producer in another process
//! wrote, so the viewer decodes nothing, and `--wid` draws the image view inside
//! a host window instead of a top-level one. A `.pmtiles` path opens the local
//! vector map, with its style read from `--style` or the sidecar style JSON.
//! `--mcp` serves the Model Context Protocol on stdio beside an interactive
//! window: the server owns stdin and stdout, and the `Bridge` below hands its
//! pushes to the frame loop.
//!
//! `RUST_LOG` sets the diagnostics, and `VV_DEBUG` and `VV_TIMING` stay as
//! aliases of `vv=trace` and `vv=debug`.

use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use clap::Parser;
use vv_core::draw::Vec2;
use vv_gpu::gpu::{FrameError, Gpu, GpuSettings, Present};
use vv_mcp::mcp;
use vv_view::{
    input,
    pane::{PaneGeometry, Wid},
    push::{self, Push},
    scene_file,
    screen::OnScreen,
    viewer::{Event, Host, Launch, Viewer},
};
#[cfg(target_os = "linux")]
use winit::platform::x11::WindowAttributesExtX11 as _;
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    keyboard::PhysicalKey,
    raw_window_handle::{HasWindowHandle as _, RawWindowHandle},
    window::{CursorGrabMode, Window, WindowId},
};

/// How often a hidden window polls its map state.
///
/// A hidden window paints nothing, so no frame wakes on its own; the poll is
/// what notices a window manager returning it. Twenty reads a second cost one X
/// round trip each and keep the return of the window immediate.
const HIDDEN_PAUSE: Duration = Duration::from_millis(50);

/// The frame interval when the monitor names no refresh rate.
const FALLBACK_FRAME_INTERVAL: Duration = Duration::from_millis(16);

/// How long a frame waits before retrying an acquire error.
const RETRY_PAUSE: Duration = Duration::from_millis(16);

/// How long one tool call waits for its picture.
///
/// A decode runs on the viewer's worker, and a book costs one page render per
/// spread, so the bound stays generous: a viewer that stopped drawing answers
/// the caller instead of hanging it.
const PUSH_TIMEOUT: Duration = Duration::from_secs(60);

/// What kind of window this process draws into.
///
/// A host application passes its own window with `--wid` and the viewer fills
/// it. Every policy that differs between the two kinds reads this one value, so
/// no view code carries an `if embedded` test of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pane {
    /// A top-level window of our own: grid, title and `WM_CLASS`.
    Window,
    /// A child window inside a host: image view only, and the host owns the
    /// size and the keyboard focus.
    Embedded(Wid),
}

impl Pane {
    /// May the view fall back to the grid?
    ///
    /// A standalone window shows the grid, so `ESC` and `Enter` toggle between
    /// the two views and a failed open leaves that grid on screen, while a host
    /// pane draws the image view only: those keys never leave the picture and a
    /// failed open ends the process with the reason.
    const fn shows_grid(self) -> bool {
        matches!(self, Self::Window)
    }
}
/// The route a tool call takes to the picture.
///
/// The MCP server runs on its own thread and the frame loop owns the view, so
/// every request rides one channel into `App::accept_pushes`, and the reply
/// channel travels inside it.
struct Bridge {
    tx: mpsc::Sender<Push>,
    proxy: EventLoopProxy<()>,
}

impl Bridge {
    /// Hand one request to the frame loop.
    ///
    /// # Errors
    ///
    /// A closed channel reports that the frame loop stopped.
    fn send(&self, push: Push) -> Result<(), String> {
        self.tx
            .send(push)
            .map_err(|_| "the viewer stopped".to_owned())?;
        let _ = self.proxy.send_event(());
        Ok(())
    }
}

// The status and the shown answer name one type in both crates (`vv_core::push`),
// so the bridge moves the viewer's answer through without rewriting a field.
impl mcp::Sink for Bridge {
    fn show_bytes(&self, data: Vec<u8>) -> Result<mcp::Shown, String> {
        let (reply, answers) = mpsc::channel();
        self.send(Push::Bytes { data, reply })?;
        await_show(&answers)
    }

    fn show_path(&self, path: PathBuf) -> Result<mcp::Shown, String> {
        let (reply, answers) = mpsc::channel();
        self.send(Push::Path { path, reply })?;
        await_show(&answers)
    }

    fn show_scene(&self, document: serde_json::Value) -> Result<mcp::Shown, String> {
        // The document is read here, on the server's thread, because this layer
        // names the source layer and the protocol layer does not: an unreadable
        // document fails the call before the frame loop hears of it.
        let scene = scene_file::Scene::from_value(document).map_err(|err| err.to_string())?;
        let (reply, answers) = mpsc::channel();
        self.send(Push::Scene { scene, reply })?;
        await_show(&answers)
    }

    fn clear(&self) -> mcp::Status {
        let (reply, answers) = mpsc::channel();
        let status = self
            .send(Push::Clear { reply })
            .and_then(|()| await_status(&answers));
        status.unwrap_or_else(|reason| blank_status(&reason))
    }

    fn status(&self) -> mcp::Status {
        let (reply, answers) = mpsc::channel();
        let status = self
            .send(Push::Status { reply })
            .and_then(|()| await_status(&answers));
        status.unwrap_or_else(|reason| blank_status(&reason))
    }
}

/// The status a view that did not answer is reported with.
///
/// A stopped frame loop leaves no plane to describe, so the report names the
/// blank view and carries the reason in the log.
fn blank_status(reason: &str) -> mcp::Status {
    tracing::warn!(reason, "status");
    mcp::Status {
        grid: true,
        planes: 0,
        source: push::MEMORY_LABEL.to_owned(),
        width: 0.0,
        height: 0.0,
        scale: None,
        visible: None,
    }
}

/// Wait for the answer of a show request.
///
/// # Errors
///
/// The function answers the viewer's decode reason, or a timeout.
fn await_show(
    answers: &mpsc::Receiver<Result<push::Shown, String>>,
) -> Result<push::Shown, String> {
    answers
        .recv_timeout(PUSH_TIMEOUT)
        .map_err(|_| "the viewer did not answer".to_owned())?
}

/// Wait for the answer of a status or clear request.
///
/// # Errors
///
/// The function answers a timeout when the frame loop stopped drawing.
fn await_status(answers: &mpsc::Receiver<push::Status>) -> Result<push::Status, String> {
    answers
        .recv_timeout(PUSH_TIMEOUT)
        .map_err(|_| "the viewer did not answer".to_owned())
}

/// Start the MCP stdio server once, in the background.
///
/// The server owns stdin and stdout, and every diagnostic of the viewer goes to
/// stderr, so no library writes a protocol frame by accident.
fn start_mcp(bridge: Bridge) -> Result<()> {
    mcp::spawn(bridge).context("failed to start the MCP server")
}

/// The `winit` window the binary draws into.
///
/// The viewer holds no window: it asks for four window actions through
/// [`Host`], and this is this process's answer to them.
#[derive(Clone, Copy)]
struct WinitHost<'a> {
    window: &'a Window,
}

impl Host for WinitHost<'_> {
    fn set_title(&mut self, title: &str) {
        self.window.set_title(title);
    }

    fn grab_pointer(&mut self) {
        // `Locked` is the mode with no pointer motion at all, and X11 refuses it,
        // so `Confined` is the fallback. The raw device deltas arrive either way.
        for mode in [CursorGrabMode::Locked, CursorGrabMode::Confined] {
            if self.window.set_cursor_grab(mode).is_ok() {
                break;
            }
        }
        self.window.set_cursor_visible(false);
    }

    fn release_pointer(&mut self) {
        let _ = self.window.set_cursor_grab(CursorGrabMode::None);
        self.window.set_cursor_visible(true);
    }

    fn place_pointer(&mut self, at: Vec2) {
        let position = winit::dpi::PhysicalPosition::new(at.x.round(), at.y.round());
        let _ = self.window.set_cursor_position(position);
    }
}

/// The viewer process: the window, the swapchain and the pane it draws into.
///
/// Everything past the window and the device is a [`Viewer`], so the binary
/// owns the platform and the library owns the picture.
// The platform flags are independent facts and not states of one enum: the
// swapchain arrived, the window is off screen, and the X server calls it fully
// obscured, and each drives a different decision.
#[allow(clippy::struct_excessive_bools)]
struct App {
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    viewer: Option<Viewer>,
    pane: Pane,
    /// The host window an embedded pane fills, so the pane follows its size.
    ///
    /// None for a top-level window, and None for a pane whose display could not
    /// be reached, which then keeps the size it launched with.
    pane_geometry: Option<PaneGeometry>,
    /// The launch, held until the window and the device exist.
    launch: Option<Launch>,
    /// The window size of this frame, in physical pixels.
    size: (u32, u32),
    /// The title the window starts with, before the open picture names it.
    launch_title: String,
    /// The swapchain arrived and the viewer drew its first frame.
    started: bool,
    last_frame: Instant,
    /// A failure that stopped the loop, returned from `main`.
    fatal: Option<anyhow::Error>,
    /// The swapchain answered no image, so the loop paces itself.
    occluded: bool,
    /// The X map state of the window, or None when the display could not be read,
    /// which then keeps painting: a picture that might be visible is never stale.
    on_screen: Option<OnScreen>,
    /// The last frame found the window off screen, so it painted nothing.
    hidden: bool,
    /// The X server reported the window fully obscured: no pixel reaches the
    /// display although it stays mapped.
    obscured: bool,
    /// The requests a tool call queued for the view.
    pushes: mpsc::Receiver<Push>,
    /// The event-loop handle workers and the MCP bridge wake the loop with.
    proxy: EventLoopProxy<()>,
    /// No frame, worker wake or timer is pending; a new input starts a fresh
    /// frame clock so its ease begins at zero.
    idle: bool,
    /// The next timer-driven frame (an animation tick, a crop debounce or a
    /// hidden-window poll).
    next_frame: Option<Instant>,
    /// A non-fatal swapchain acquire error asks for another frame after this
    /// pause.
    retry: Option<Duration>,
}

impl App {
    /// Hold the launch result until the window exists.
    fn new(
        launch: Launch,
        pane: Pane,
        pushes: mpsc::Receiver<Push>,
        proxy: EventLoopProxy<()>,
    ) -> Self {
        let (size, launch_title) = (launch.window_size(), launch.title().to_string());
        Self {
            window: None,
            gpu: None,
            viewer: None,
            pane,
            pane_geometry: None,
            launch: Some(launch),
            size,
            launch_title,
            started: false,
            last_frame: Instant::now(),
            fatal: None,
            occluded: false,
            on_screen: None,
            hidden: false,
            obscured: false,
            pushes,
            proxy,
            idle: false,
            next_frame: None,
            retry: None,
        }
    }

    /// Hand every queued tool request to the view.
    ///
    /// The frame loop owns the view, so one drain per frame is the whole wire.
    /// A request that arrived before the window existed waits here, because
    /// nothing drains the channel until the first frame.
    fn accept_pushes(&mut self) {
        let Some(viewer) = self.viewer.as_mut() else {
            return;
        };
        while let Ok(push) = self.pushes.try_recv() {
            viewer.accept(push);
        }
    }

    /// Hand one input event to the viewer.
    fn send(&mut self, event: Event) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let Some(viewer) = self.viewer.as_mut() else {
            return;
        };
        let mut host = WinitHost { window: &window };
        viewer.handle_event(event, &mut host);
    }

    /// Ask for a frame now, as an input event or a worker wake does.
    ///
    /// A frame after an idle gap starts a fresh clock, so a newly pressed key
    /// eases from where the picture stands instead of jumping by the idle
    /// seconds. Animation ticks and timers keep the running clock.
    fn wake(&mut self) {
        if !self.started {
            return;
        }
        if self.idle {
            self.last_frame = Instant::now();
            self.idle = false;
        }
        self.next_frame = None;
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    /// The display's frame interval, for pacing continuous animation under a
    /// present mode that does not block on refresh.
    fn frame_interval(&self) -> Duration {
        let Some(mhz) = self
            .window
            .as_ref()
            .and_then(|window| window.current_monitor())
            .and_then(|monitor| monitor.refresh_rate_millihertz())
            .filter(|&mhz| mhz > 0)
        else {
            return FALLBACK_FRAME_INTERVAL;
        };
        Duration::from_secs_f64(1000.0 / f64::from(mhz))
    }

    /// Schedule the next frame after one just painted, or go idle.
    fn schedule_next(&mut self) {
        let now = Instant::now();
        let Some(viewer) = self.viewer.as_ref() else {
            self.idle = true;
            self.next_frame = None;
            return;
        };
        if self.hidden || self.occluded {
            self.idle = false;
            self.next_frame = Some(now + HIDDEN_PAUSE);
            return;
        }
        if let Some(delay) = self.retry.take() {
            self.idle = false;
            self.next_frame = Some(now + delay);
            return;
        }
        let continuous = viewer.needs_continuous();
        let paced = matches!(
            self.gpu.as_ref().map(Gpu::present),
            Some(wgpu::PresentMode::Mailbox)
        );
        if continuous && !paced {
            self.idle = false;
            self.next_frame = None;
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            return;
        }
        let mut deadline = viewer.next_deadline();
        if continuous {
            let tick = now + self.frame_interval();
            deadline = Some(deadline.map_or(tick, |due| due.min(tick)));
        }
        if let Some(deadline) = deadline {
            self.idle = false;
            self.next_frame = Some(deadline);
        } else {
            self.idle = true;
            self.next_frame = None;
        }
    }

    /// Run one frame: take the swapchain image, let the viewer paint it, and
    /// present it.
    ///
    /// The acquire and the present belong to the host that owns the surface and
    /// the batch to the viewer, which paints into any texture view.
    fn frame(&mut self) -> Result<()> {
        self.idle = false;
        self.next_frame = None;
        self.retry = None;
        let Some(window) = self.window.clone() else {
            return Ok(());
        };
        // A tool call lands before the frame reads the view, so its picture
        // paints in this frame.
        self.accept_pushes();
        // The map state leads the frame: X keeps pacing a present to a window
        // nobody mapped, so a frame here would rasterize, upload and composite a
        // picture no display shows, and every queue behind it would keep filling.
        let shown = self.on_screen.as_mut().is_none_or(OnScreen::on_screen);
        let was_hidden = std::mem::replace(&mut self.hidden, !shown || self.obscured);
        if was_hidden != self.hidden {
            // The one platform fact a support report asks about.
            tracing::debug!(off_screen = self.hidden, "window on screen");
        }
        if self.hidden {
            // The clock stands still with the picture, so no ease jumps by the
            // time nothing was drawn.
            return Ok(());
        }
        // An embedded pane follows the size of the window it fills.
        follow_pane(&mut self.pane_geometry, &window);
        let now = Instant::now();
        let dt = if was_hidden {
            0.0
        } else {
            now.duration_since(self.last_frame).as_secs_f32()
        };
        self.last_frame = now;
        let size = self.size;
        let (Some(gpu), Some(viewer)) = (self.gpu.as_mut(), self.viewer.as_mut()) else {
            return Ok(());
        };
        // A dead device cannot draw again, and every later submit would fail
        // silently: stop with the reason the driver gave.
        if let Some(reason) = gpu.lost_reason() {
            bail!("the GPU device was lost: {reason}");
        }
        let mut host = WinitHost { window: &window };
        match gpu.acquire() {
            Ok(frame) => {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let result = viewer.render(&mut host, &view, size, dt);
                // wgpu 30 hands the present to the queue, so the frame travels here.
                gpu.queue().present(frame);
                self.occluded = false;
                result
            }
            Err(err) => {
                // A stale or lost swapchain asks for a new configuration and
                // skips the frame, so a resize never kills the window.
                if err.needs_reconfigure() {
                    gpu.reconfigure();
                    self.retry = Some(RETRY_PAUSE);
                } else if matches!(err, FrameError::Occluded | FrameError::Timeout) {
                    // No image came out: the loop paces itself instead of spinning.
                    self.occluded = true;
                } else {
                    tracing::warn!(err = %err, "frame");
                    self.retry = Some(RETRY_PAUSE);
                }
                Ok(())
            }
        }
    }
}

/// Ask for the size of the host window an embedded pane fills.
///
/// The host resizes the container it created and never the child this process
/// draws into, so X sends the `ConfigureNotify` to the container alone. The pane
/// therefore reads the parent geometry itself and asks for the same size, the
/// way `mpv --wid` does. The picture refits on the `Resized` that comes back, so
/// this frame still draws at the size it already had.
fn follow_pane(slot: &mut Option<PaneGeometry>, window: &Window) {
    let Some(geometry) = slot.as_mut() else {
        return;
    };
    match geometry.poll() {
        Ok(Some((width, height))) => {
            let _ = window.request_inner_size(winit::dpi::PhysicalSize::new(width, height));
        }
        Ok(None) => {}
        Err(err) => {
            // A host window that went away ends the poll, and the pane keeps its
            // size.
            tracing::warn!(err = %err, "pane geometry");
            *slot = None;
        }
    }
}

/// The X11 window id of the window this process draws into.
///
/// The map state of that id is what tells a hidden window from a shown one
/// (see [`OnScreen`]), and winit names the window only as a raw handle.
#[allow(
    clippy::wildcard_enum_match_arm,
    reason = "`RawWindowHandle` names every windowing system: this build makes an X11 window"
)]
fn x11_window(window: &Window) -> Option<u32> {
    match window.window_handle().ok()?.as_raw() {
        RawWindowHandle::Xlib(handle) => u32::try_from(handle.window).ok(),
        RawWindowHandle::Xcb(handle) => Some(handle.window.get()),
        _ => None,
    }
}

impl ApplicationHandler<()> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.started {
            self.wake();
            return;
        }
        let Some(launch) = self.launch.take() else {
            return;
        };
        // A host window is the parent of the child this process draws into, so
        // `XCreateWindow` runs with that parent and the child never becomes a
        // top-level window: no window manager frames it, the host decides where
        // it sits, and it carries no decoration to name and no `WM_CLASS`.
        let (win0, win1) = launch.window_size();
        let mut attributes = Window::default_attributes()
            .with_inner_size(winit::dpi::PhysicalSize::new(win0, win1))
            .with_resizable(true);
        attributes = match self.pane {
            Pane::Window => attributes
                .with_title(self.launch_title.clone())
                // WM_CLASS on X11: the class and the instance name are both
                // `vv`.
                .with_name("vv", "vv"),
            Pane::Embedded(wid) => attributes.with_embed_parent_window(wid.raw()),
        };
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                let reason = match self.pane {
                    Pane::Window => format!("cannot create the window: {err}"),
                    Pane::Embedded(_) => {
                        format!("cannot create the embedded child window: {err}")
                    }
                };
                self.fatal = Some(anyhow::anyhow!(reason));
                event_loop.exit();
                return;
            }
        };
        let settings = GpuSettings {
            present: Present::from_env(),
            latency: vv_gpu::gpu::DEFAULT_LATENCY,
        };
        let gpu = match Gpu::new(&window, settings) {
            Ok(gpu) => gpu,
            Err(err) => {
                tracing::error!(err = %err, "gpu");
                self.fatal = Some(anyhow::anyhow!("{err}"));
                event_loop.exit();
                return;
            }
        };
        self.size = window.inner_size().into();
        let mut viewer = Viewer::new(
            gpu.device().clone(),
            gpu.queue().clone(),
            gpu.format(),
            gpu.max_texture_side(),
            launch,
            self.size,
        );
        viewer.set_scale_factor(window.scale_factor());
        let proxy = self.proxy.clone();
        viewer.set_wake(move || {
            let _ = proxy.send_event(());
        });
        self.window = Some(Arc::clone(&window));
        self.gpu = Some(gpu);
        self.viewer = Some(viewer);
        // A display that cannot be reached leaves the pane at the size it
        // launched with instead of failing the run.
        self.pane_geometry = match self.pane {
            Pane::Window => None,
            Pane::Embedded(wid) => match PaneGeometry::new(wid) {
                Ok(geometry) => Some(geometry),
                Err(err) => {
                    tracing::warn!(err = %err, "pane geometry");
                    None
                }
            },
        };
        // The map state of the window is the one signal a hide cannot swallow: a
        // window manager unmaps it, and neither winit nor the swapchain says so
        // (see `OnScreen`). A display that cannot be read leaves the loop
        // painting.
        self.on_screen = x11_window(&window).and_then(|id| match OnScreen::new(id) {
            Ok(state) => Some(state),
            Err(err) => {
                tracing::warn!(err = %err, "window state");
                None
            }
        });
        // The content scale is the one display fact a drag can read.
        tracing::debug!(scale_factor = window.scale_factor(), "window");
        self.started = true;
        self.last_frame = Instant::now();
        self.idle = false;
        self.next_frame = None;
        window.request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        #[allow(
            clippy::wildcard_enum_match_arm,
            reason = "WindowEvent names every winit event; this host maps a few"
        )]
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested if !self.started => {}
            WindowEvent::RedrawRequested => match self.frame() {
                Ok(()) => {
                    if self.viewer.as_ref().is_some_and(Viewer::quit) {
                        event_loop.exit();
                    } else {
                        self.schedule_next();
                    }
                }
                Err(err) => {
                    self.fatal = Some(err);
                    event_loop.exit();
                }
            },
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(size.width, size.height);
                }
                if let Some(window) = &self.window {
                    self.size = window.inner_size().into();
                }
                self.wake();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(viewer) = self.viewer.as_mut() {
                    viewer.set_scale_factor(scale_factor);
                }
                if let Some(window) = &self.window {
                    self.size = window.inner_size().into();
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.resize(self.size.0, self.size.1);
                    }
                }
                self.wake();
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                let PhysicalKey::Code(key) = event.physical_key else {
                    return;
                };
                let text = event.text.as_ref().and_then(|text| text.chars().next());
                self.send(Event::Key {
                    key,
                    state: event.state,
                    repeat: event.repeat,
                    synthetic: is_synthetic,
                    text,
                });
                self.wake();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.send(Event::Wheel(input::notches(delta)));
                self.wake();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.send(Event::Pointer(Vec2::new(
                    position.x as f32,
                    position.y as f32,
                )));
                if self
                    .viewer
                    .as_ref()
                    .is_some_and(Viewer::needs_pointer_moves)
                {
                    self.wake();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.send(Event::Button { button, state });
                self.wake();
            }
            WindowEvent::Focused(focused) => {
                self.send(Event::Focus(focused));
                self.wake();
            }
            // The X server says the window covers no pixel: it stays mapped, and
            // a window manager above it hides it whole.
            WindowEvent::Occluded(obscured) => {
                self.obscured = obscured;
                self.wake();
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            // The raw travel of the device: no pointer acceleration and no
            // desktop scale, which the view reads for a drag.
            self.send(Event::Travel(Vec2::new(delta.0 as f32, delta.1 as f32)));
            if self.viewer.as_ref().is_some_and(Viewer::needs_travel) {
                self.wake();
            }
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, (): ()) {
        self.wake();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(deadline) = self.next_frame {
            if Instant::now() >= deadline {
                self.next_frame = None;
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::Wait);
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

// `--help` and `--version` come from the derive, and neither reaches `main`:
// clap prints its line and exits before a window exists.
#[derive(Debug, Clone, PartialEq, Eq, Parser)]
#[command(
    name = "vv",
    version,
    about = "A fast image viewer: nsxiv meets mpv. JPEG XL first-class.",
    after_help = "The path reads as an image file or as a directory of them, and --scene reads a \
                  display list that another process wrote.\nESC and Enter toggle between the grid \
                  and the image view, except in a directory of one image, which has no grid. \
                  Ctrl+M is Enter."
)]
struct Cli {
    /// Serve the Model Context Protocol on stdio.
    #[arg(long)]
    mcp: bool,
    /// Draw the image view inside this host window instead of a top-level window
    #[arg(long, value_name = "ID", value_parser = parse_wid)]
    wid: Option<Wid>,
    /// Show a scene document instead of an image
    ///
    /// The file states a plane and a display list that another process wrote, so
    /// the viewer draws the shapes and decodes nothing.
    #[arg(long, value_name = "FILE", conflicts_with = "path")]
    scene: Option<PathBuf>,
    /// Read the `PMTiles` map style from this file instead of the sidecar
    #[arg(long, value_name = "FILE")]
    style: Option<PathBuf>,
    /// The image file or the directory to show
    ///
    /// A run that serves the protocol starts with no path: the window opens
    /// blank, and every picture arrives through a tool.
    #[arg(
        value_name = "IMAGE-PATH-OR-DIRECTORY",
        required_unless_present_any = ["mcp", "scene"]
    )]
    path: Option<PathBuf>,
}

/// Read the `--wid` value, naming the flag when it is not a window id.
///
/// The value reads apart (`--wid 74`) or joined (`--wid=74`), which is what a
/// wrapper script and a `.desktop` file write.
fn parse_wid(value: &str) -> Result<Wid, String> {
    Wid::parse(value).ok_or_else(|| format!("--wid needs a window id, not {value:?}"))
}

/// Start the diagnostics of this process.
///
/// The writer stays on stderr, because the MCP server owns stdout and a protocol
/// frame must never carry a log line. The environment is read once, here, and
/// `RUST_LOG` wins over the two aliases the README documents.
fn init_logging() {
    use tracing_subscriber::EnvFilter;
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter()));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(true)
        .init();
}

/// The filter `VV_DEBUG` or `VV_TIMING` asks for, in that order.
///
/// With neither variable the process reports warnings and errors alone.
fn default_filter() -> &'static str {
    if std::env::var_os("VV_DEBUG").is_some() {
        "vv=trace"
    } else if std::env::var_os("VV_TIMING").is_some() {
        "vv=debug"
    } else {
        "vv=warn"
    }
}

fn main() -> Result<()> {
    init_logging();
    let cli = Cli::parse();
    // A run without `--mcp` keeps the sender dropped, so the drain never sees a
    // request.
    let (push_tx, push_rx) = mpsc::channel();
    let mut builder = EventLoop::<()>::with_user_event();
    let event_loop = builder.build().context("cannot create the event loop")?;
    let proxy = event_loop.create_proxy();
    if cli.mcp {
        start_mcp(Bridge {
            tx: push_tx,
            proxy: proxy.clone(),
        })?;
    }
    let pane = match cli.wid {
        Some(wid) => Pane::Embedded(wid),
        None => Pane::Window,
    };
    let launch = match (cli.scene, cli.path) {
        (Some(path), _) => Launch::scene(&path, pane.shows_grid())?,
        (None, Some(path)) => {
            Launch::open_with_style(&path, pane.shows_grid(), cli.style.as_deref())?
        }
        (None, None) => Launch::blank(pane.shows_grid()),
    };
    let mut app = App::new(launch, pane, push_rx, proxy);
    event_loop
        .run_app(&mut app)
        .context("the event loop failed")?;
    match app.fatal.take() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // the asserted values are exact window arithmetic
mod tests {
    use clap::CommandFactory as _;

    use super::*;

    /// The parsed command line of an argv list, with the program name first.
    fn parsed(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("vv").chain(args.iter().copied()))
    }

    fn parsed_path(args: &[&str]) -> PathBuf {
        parsed(args).expect("the argv parses").path.expect("a path")
    }

    #[test]
    fn the_window_id_reads_before_or_after_the_path() {
        let before = parsed(&["--wid", "0x4a00007", "pic.jpg"]).expect("parses");
        assert_eq!(before.wid, Wid::parse("0x4a00007"));
        assert_eq!(before.path, Some(PathBuf::from("pic.jpg")));
        assert!(!before.mcp);
        let joined = parsed(&["--wid=74", "pic.jpg"]).expect("parses");
        assert_eq!(joined.wid, Wid::parse("74"));
        let after = parsed(&["pic.jpg", "--wid", "74"]).expect("parses");
        assert_eq!(after.wid, Wid::parse("74"));
        assert_eq!(parsed_path(&["pic.jpg"]), PathBuf::from("pic.jpg"));
        assert_eq!(parsed(&["pic.jpg"]).expect("parses").wid, None);
    }

    #[test]
    fn the_mcp_flag_reads_before_or_after_the_path() {
        for args in [["--mcp", "pics"], ["pics", "--mcp"]] {
            let cli = parsed(&args).expect("parses");
            assert!(cli.mcp, "{args:?}");
            assert_eq!(cli.path, Some(PathBuf::from("pics")));
        }
        let cli = parsed(&["--mcp", "--wid", "0x4a00007", "pics"]).expect("parses");
        assert!(cli.mcp);
        assert_eq!(cli.wid, Wid::parse("0x4a00007"));
        assert_eq!(cli.path, Some(PathBuf::from("pics")));
    }

    #[test]
    fn a_bad_window_id_names_the_flag() {
        for args in [
            vec!["--wid"],
            vec!["--wid", "zz", "pic.jpg"],
            vec!["--wid", "0", "pic.jpg"],
            vec!["--wid=", "pic.jpg"],
        ] {
            let err = parsed(&args).expect_err("no window id");
            assert!(err.to_string().contains("--wid"), "{args:?}: {err}");
        }
    }

    #[test]
    fn a_run_without_a_path_needs_the_mcp_flag() {
        let cli = parsed(&["--mcp"]).expect("parses");
        assert!(cli.mcp);
        assert_eq!(cli.path, None);
        let err = parsed(&[]).expect_err("no path and no protocol");
        assert!(err.to_string().contains("IMAGE-PATH-OR-DIRECTORY"), "{err}");
    }

    #[test]
    fn the_style_flag_accepts_a_path_beside_the_map() {
        let cli = parsed(&["--style", "map.style.json", "map.pmtiles"]).expect("parses");
        assert_eq!(cli.style, Some(PathBuf::from("map.style.json")));
        assert_eq!(cli.path, Some(PathBuf::from("map.pmtiles")));
    }

    #[test]
    fn the_scene_flag_takes_the_slot_of_the_path() {
        let cli = parsed(&["--scene", "drawing.scene.json"]).expect("parses");
        assert_eq!(cli.scene, Some(PathBuf::from("drawing.scene.json")));
        assert_eq!(cli.path, None);
        assert_eq!(
            parsed(&["--scene=drawing.scene.json"])
                .expect("parses")
                .scene,
            Some(PathBuf::from("drawing.scene.json"))
        );
        let with_pane = parsed(&["--wid", "74", "--scene", "drawing.scene.json"]).expect("parses");
        assert_eq!(with_pane.wid, Wid::parse("74"));
        assert_eq!(with_pane.scene, Some(PathBuf::from("drawing.scene.json")));
        let err = parsed(&["--scene", "drawing.scene.json", "pic.jpg"]).expect_err("two sources");
        assert!(err.to_string().contains("--scene"), "{err}");
        assert!(parsed(&["--mcp", "--scene", "drawing.scene.json"]).is_ok());
    }

    #[test]
    fn a_second_path_or_an_unknown_option_is_an_error() {
        assert!(parsed(&["a.jpg", "b.jpg"]).is_err());
        let err = parsed(&["--nope", "pic.jpg"]).expect_err("unknown option");
        assert!(err.to_string().contains("--nope"), "{err}");
    }

    #[test]
    fn the_version_names_the_binary_and_the_crate_version() {
        // `-V` and `--version` print this line, and clap exits before a window.
        let rendered = Cli::command().render_version();
        assert_eq!(rendered.trim(), format!("vv {}", env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn a_host_pane_falls_back_to_no_grid() {
        assert!(Pane::Window.shows_grid());
        let wid = Wid::parse("0x4a00007").expect("a window id");
        assert!(!Pane::Embedded(wid).shows_grid());
    }
}
