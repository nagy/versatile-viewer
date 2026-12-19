//! The gesture stage: input edges to pointer captures, latches and intents.
//!
//! One grab serves every gesture, so the latches live together in [`Gesture`]
//! and end through [`Capture::drop_capture`]: the left button pans, `f` pans or
//! zooms by the Shift state of its press, the right button zooms, and `r` turns
//! the image. A gesture may join a running capture, and then the grab outlives
//! it until the last hold lets go.
//!
//! The stage reads the frame's input and the view only to map it to a compact
//! [`Outcome`]: the open transition it asks for, the zoom intent, the spread
//! step and the rotation edges. It never draws, and it touches no renderer,
//! device or display pass.

use winit::{event::MouseButton, keyboard::KeyCode};

use super::{Host, open::grid_behind};
use crate::{
    TAP_SLACK,
    dim::{WinH, WinW},
    draw::Vec2,
    grid::{Grid, GridAction},
    input::Input,
    keyrepeat::{self, RepeatState},
    map_view::MapView,
    region_sel, rotate,
    view::{
        Mode, ROTATE_DRAG_SPAN, ROTATE_DRAG_SPEED, ViewState, ZOOM_DRAG_SPAN, ZOOM_DRAG_SPEED,
        ZoomMode, read_nav_mouse,
    },
    zoomkeys::TypedKeys,
};

/// Grab the pointer and hide it, so a drag has unbounded travel.
///
/// The grab is the host's call and the capture is the input layer's state, so the
/// two move together here and a caller cannot set one without the other.
pub(super) fn grab_pointer(input: &mut Input, host: &mut dyn Host) {
    host.grab_pointer();
    input.capture(true);
}

/// Give the pointer back and show it again.
pub(super) fn release_pointer(input: &mut Input, host: &mut dyn Host) {
    host.release_pointer();
    input.capture(false);
}

/// Put the pointer at a window point.
///
/// The logical pointer follows at once, so the next frame reads the spot the warp
/// sent it to.
pub(super) fn place_pointer(input: &mut Input, host: &mut dyn Host, at: Vec2) {
    host.place_pointer(at);
    input.set_cursor(at);
}

/// Every gesture that holds the captured pointer.
///
/// The bools are latches rather than states a two-variant enum could name, because
/// more than one gesture is on at a time.
#[allow(clippy::struct_excessive_bools, clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Capture {
    /// True while an image-view drag holds the pointer.
    ///
    /// This is the view's latch; [`Input::capture`] carries the same fact to the
    /// input layer, so the raw travel moves the pointer. The two move together, and
    /// only through [`grab_pointer`], [`release_pointer`] or the lost-focus arm.
    pub(super) pointer_captured: bool,
    /// The window point where the current drag grabbed the pointer.
    pub(super) grab_pos: Vec2,
    /// The pointer position while captured: the grab point plus the raw travel.
    pub(super) drag_virtual: Vec2,
    /// A post-drag pointer restore that waits for the warp to land.
    pub(super) pending_restore: Option<Vec2>,
    /// How many warps the restore tried.
    pub(super) restore_tries: u32,
    /// `f` held captures the pointer (a pan, or a free zoom with Shift).
    pub(super) f_capture: bool,
    /// The running `f` hold zooms instead of panning.
    pub(super) f_zoom_capture: bool,
    /// The running `f` hold ever zoomed, so its release runs no tap action.
    pub(super) f_zoom_tapped: bool,
    /// The right button held captures the pointer and zooms, the way a `Shift+F`
    /// hold does.
    ///
    /// It is the second source of one zoom hold ([`Capture::zoom_hold`]), so the
    /// rate, the anchor and the drift toward the window center are the same code
    /// for both, and a left drag that is still down pans beside it.
    pub(super) zoom_btn_capture: bool,
    /// The running zoom hold's on-screen anchor, from the `Shift+F` hold or from
    /// the right button.
    pub(super) hold_anchor: Option<Vec2>,
    /// `r` held captures the pointer and turns the image.
    pub(super) r_capture: bool,
    /// The left button drives the pan.
    ///
    /// A press latches it, whether that press grabbed the pointer or joined a
    /// right-button zoom, and the release drops it. A latch and not the button
    /// state, because a button that went down with nothing to move must not start
    /// moving the moment a hold that `f` or `r` owns lets go.
    pub(super) left_drag: bool,
}

impl Capture {
    /// Does the running hold scale the picture instead of moving or turning it?
    ///
    /// Shift at the `f` press edge makes that hold a zoom, and the right button is
    /// always one.
    pub(super) const fn zoom_hold(&self) -> bool {
        (self.f_capture && self.f_zoom_capture) || self.zoom_btn_capture
    }

    /// Does the left button drive a pan right now?
    ///
    /// It joins whichever capture holds the pointer, which is what lets it pan
    /// during a right-button zoom, but never a hold that `f` or `r` owns.
    pub(super) const fn left_pan(&self) -> bool {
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

/// Map one frame of map input to the map's own actions.
///
/// The map reads its keys and wheel in [`MapView::handle_input`]. Its pointer
/// gestures use the same capture latches as the image view: left or `f` hold
/// pans, `f` tap toggles fill, `Shift+f` or the right button free-zooms, and `r`
/// turns the view around the center or the grabbed point with Shift.
#[allow(clippy::too_many_lines)]
pub(super) fn run_map(
    map: &mut MapView,
    input: &mut Input,
    gesture: &mut Gesture,
    host: &mut dyn Host,
    ctx: &Context,
) -> Outcome {
    let win = ctx.win;
    map.set_window_size((win.x.max(0.0) as u32, win.y.max(0.0) as u32));
    let mut f_key = false;
    let mut r_key = false;
    let mut r_pivot_edge = false;
    for key in input.pressed_keys() {
        #[allow(
            clippy::wildcard_enum_match_arm,
            reason = "KeyCode lists 170+ foreign keys and winit adds more"
        )]
        match key {
            KeyCode::KeyF => f_key = true,
            KeyCode::KeyR => {
                r_key = true;
                r_pivot_edge = ctx.shift;
            }
            _ => {}
        }
    }
    map.handle_input(input);
    gesture.restore_pointer(input, host, ctx.debug);
    let mut f_click: Option<Vec2> = None;

    let grab = |input: &mut Input, gesture: &mut Gesture, host: &mut dyn Host| {
        if gesture.capture.pointer_captured {
            return;
        }
        gesture.capture.grab_pos = input.cursor_position();
        gesture.capture.drag_virtual = gesture.capture.grab_pos;
        grab_pointer(input, host);
        gesture.capture.pointer_captured = true;
    };

    if (f_key || r_key)
        && !gesture.capture.pointer_captured
        && !gesture.capture.f_capture
        && !gesture.capture.r_capture
    {
        grab(input, gesture, host);
        if r_key {
            gesture.capture.r_capture = true;
            let pivot = r_pivot_edge.then_some(gesture.capture.grab_pos);
            map.begin_rotation(pivot);
        } else {
            gesture.capture.f_capture = true;
            gesture.capture.f_zoom_capture = ctx.shift;
            gesture.capture.f_zoom_tapped = false;
            gesture.capture.hold_anchor = ctx.shift.then_some(gesture.capture.grab_pos);
        }
    }
    if gesture.capture.f_capture && ctx.shift != gesture.capture.f_zoom_capture {
        gesture.capture.f_zoom_capture = ctx.shift;
        gesture.capture.grab_pos = input.cursor_position();
        gesture.capture.drag_virtual = gesture.capture.grab_pos;
        gesture.capture.hold_anchor = ctx.shift.then_some(Vec2::new(win.x / 2.0, win.y / 2.0));
        gesture.capture.f_zoom_tapped = true;
    }

    let zoom_pressed = input.is_button_pressed(MouseButton::Right);
    let zoom_released = input.is_button_released(MouseButton::Right);
    if zoom_pressed
        && !gesture.capture.f_capture
        && !gesture.capture.r_capture
        && !gesture.capture.zoom_btn_capture
    {
        grab(input, gesture, host);
        gesture.capture.zoom_btn_capture = true;
        gesture.capture.hold_anchor = Some(gesture.capture.drag_virtual);
    }
    if zoom_released && gesture.capture.zoom_btn_capture {
        gesture.capture.zoom_btn_capture = false;
        gesture.capture.hold_anchor = None;
    }

    let drag_pressed = input.is_button_pressed(MouseButton::Left);
    let drag_released = input.is_button_released(MouseButton::Left);
    if drag_pressed && !gesture.capture.f_capture && !gesture.capture.r_capture {
        grab(input, gesture, host);
        gesture.capture.left_drag = true;
    }
    if drag_released {
        gesture.capture.left_drag = false;
    }

    if gesture.capture.pointer_captured {
        let delta = input.pointer_travel();
        gesture.capture.drag_virtual.x += delta.x;
        gesture.capture.drag_virtual.y += delta.y;
        let pan_hold = gesture.capture.left_drag
            || (gesture.capture.f_capture && !gesture.capture.f_zoom_capture);
        if pan_hold {
            map.pan_by_screen(delta.x * ctx.pan_drag_speed, delta.y * ctx.pan_drag_speed);
        }
        if gesture.capture.zoom_hold() && delta.y != 0.0 {
            let anchor = *gesture
                .capture
                .hold_anchor
                .get_or_insert(gesture.capture.grab_pos);
            let span = win.x.max(win.y) * ZOOM_DRAG_SPAN;
            let factor = (-delta.y * ZOOM_DRAG_SPEED / span).exp();
            map.zoom_now(f64::from(factor.log2()), anchor);
        }
        if gesture.capture.r_capture && delta.y != 0.0 {
            let span = win.x.max(win.y) * ROTATE_DRAG_SPAN;
            map.rotate_by(rotate::turn_deg(delta.y * ROTATE_DRAG_SPEED, span));
        }
    }

    if gesture.capture.r_capture && !input.is_key_down(KeyCode::KeyR) {
        map.snap_rotation();
        gesture.capture.r_capture = false;
    }
    if gesture.capture.f_capture && !input.is_key_down(KeyCode::KeyF) {
        let dragged =
            (gesture.capture.drag_virtual - gesture.capture.grab_pos).length() > TAP_SLACK;
        if !dragged && !gesture.capture.f_zoom_capture && !gesture.capture.f_zoom_tapped {
            f_click = Some(gesture.capture.grab_pos);
        }
        gesture.capture.f_capture = false;
        gesture.capture.f_zoom_capture = false;
        gesture.capture.f_zoom_tapped = false;
        gesture.capture.hold_anchor = None;
    }
    if !gesture.capture.holds_capture() {
        gesture.capture.drop_capture(input, host);
    }
    if let Some(point) = f_click {
        map.toggle_fill(point, win);
    }

    Outcome {
        quit: map.quit(),
        // Shift+T toggles the recolor theme and the bundled dark map style.
        recolor_toggle: ctx.shift && input.is_key_pressed(KeyCode::KeyT),
        ..Outcome::default()
    }
}

/// The gesture stage's state: the capture and the input latches that outlive one
/// frame.
#[derive(Debug)]
pub(super) struct Gesture {
    /// Every gesture that holds the captured pointer.
    pub(super) capture: Capture,
    /// The `v` region drag in progress.
    pub(super) region_drag: Option<region_sel::Drag>,
    /// The held state of the zoom keys on layouts where `+`/`-` sit elsewhere.
    pub(super) zoom_keys: TypedKeys,
    /// The auto-repeat of the held side-button navigation.
    pub(super) rep_nav_fwd: RepeatState,
    pub(super) rep_nav_back: RepeatState,
    /// One spread step per press: a step disarms the next one, and the release
    /// of `j`/`k` arms it again.
    pub(super) spread_armed: bool,
}

impl Default for Gesture {
    fn default() -> Self {
        Self::new()
    }
}

impl Gesture {
    /// Start armed for the first spread press.
    pub(super) fn new() -> Self {
        Self {
            capture: Capture::default(),
            region_drag: None,
            zoom_keys: TypedKeys::default(),
            rep_nav_fwd: RepeatState::default(),
            rep_nav_back: RepeatState::default(),
            spread_armed: true,
        }
    }

    /// Drop the gesture latches and the region drag when the window loses focus.
    ///
    /// The learned zoom keys and the repeat schedules stay: they carry no held
    /// input, and the input layer has already forgotten every held key.
    pub(super) fn forget_focus(&mut self) {
        self.capture = Capture::default();
        self.region_drag = None;
    }

    /// Let go of every capture latch and give the pointer back.
    pub(super) fn release_all(&mut self, input: &mut Input, host: &mut dyn Host) {
        self.capture.release_all(input, host);
    }

    /// Verify the post-drag pointer restore landed, and snap again if a competing
    /// re-warp moved it.
    ///
    /// The code gives up after a few tries so a user moving the mouse is never
    /// pinned.
    fn restore_pointer(&mut self, input: &mut Input, host: &mut dyn Host, debug: bool) {
        if let Some(target) = self.capture.pending_restore {
            let cur = input.cursor_position();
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
                place_pointer(input, host, target);
                self.capture.restore_tries += 1;
            }
        }
    }

    /// Map one frame of input to captures, latches and the stage's [`Outcome`].
    ///
    /// The stage reads the view for geometry and the grid for navigation, and it
    /// mutates only the host pointer, the input capture swap and [`Gesture`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn run(
        &mut self,
        input: &mut Input,
        st: &ViewState,
        grid: &mut Option<Grid>,
        host: &mut dyn Host,
        ctx: &Context,
    ) -> Outcome {
        let mut outcome = Outcome {
            was_image: st.mode == Mode::Image,
            ..Outcome::default()
        };
        let (win_w, win_h) = (ctx.win.x, ctx.win.y);
        self.restore_pointer(input, host, ctx.debug);

        // Shift+T recolors every picture: the theme is one uniform the quad
        // shader applies as it composites, so no texture holds a recolored byte.
        if ctx.shift && input.is_key_pressed(KeyCode::KeyT) {
            outcome.recolor_toggle = true;
        }

        if st.mode == Mode::Grid {
            let shift_mult = if ctx.shift {
                crate::SHIFT_SPEED_MULTIPLIER
            } else {
                1
            };
            let action = grid.as_mut().map(|grid| {
                grid.handle_input(input, (WinW::new(win_w), WinH::new(win_h)), shift_mult)
            });
            match action.flatten() {
                Some(GridAction::Open(i)) => {
                    tracing::debug!(entry = i, "enter pressed");
                    outcome.transition = Some(Transition::GridOpen(i));
                }
                Some(GridAction::Quit) => outcome.quit = true,
                None => {}
            }
            return outcome;
        }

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
        for k in input.pressed_keys() {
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
                    if input.is_key_down(KeyCode::ControlLeft)
                        || input.is_key_down(KeyCode::ControlRight) =>
                {
                    enter = true;
                }
                KeyCode::KeyQ => quit_pressed = true,
                KeyCode::KeyA => pixelated_toggle = true,
                KeyCode::KeyF => f_key = true,
                KeyCode::KeyR => {
                    r_key = true;
                    r_pivot_edge = ctx.shift;
                }
                KeyCode::KeyV => {
                    v_key = true;
                    v_square_edge = ctx.shift;
                }
                KeyCode::Space => {
                    if ctx.shift {
                        nav_prev_edge = true;
                    } else {
                        nav_next_edge = true;
                    }
                }
                KeyCode::KeyN => nav_next_edge = true,
                KeyCode::Backspace | KeyCode::KeyP => nav_prev_edge = true,
                KeyCode::KeyG => {
                    if ctx.shift {
                        jump_last = true;
                    } else {
                        jump_first = true;
                    }
                }
                KeyCode::KeyJ => spread_next = ctx.shift,
                KeyCode::KeyK => spread_prev = ctx.shift,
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
            self.capture.grab_pos = input.cursor_position();
            self.capture.drag_virtual = self.capture.grab_pos;
            grab_pointer(input, host);
            self.capture.pointer_captured = true;
            if r_key {
                // `r` adds to the angle the image shows now, so the press never
                // resets the turn. Shift+R turns around the grabbed point.
                self.capture.r_capture = true;
                let pivot = r_pivot_edge.then_some(self.capture.grab_pos);
                outcome.pivot_start = true;
                outcome.pivot = pivot;
                tracing::debug!(
                    grab_x = self.capture.grab_pos.x,
                    grab_y = self.capture.grab_pos.y,
                    angle = st.angle,
                    pivot = ?pivot,
                    "r hold grab"
                );
            } else {
                self.capture.f_capture = true;
                self.capture.f_zoom_capture = ctx.shift;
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
        if self.capture.f_capture && ctx.shift != self.capture.f_zoom_capture {
            self.capture.f_zoom_capture = ctx.shift;
            // Forget the distance the tap test and the pan measured.
            self.capture.grab_pos = input.cursor_position();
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
            && !input.is_key_down(KeyCode::KeyF)
            && !input.is_key_down(KeyCode::KeyR)
        {
            // Fold in this frame's motion before the lock is released
            // (the drag block below no longer runs once capture ends).
            // No other latch can be on here: a left press and a right press
            // are both refused while `f` or `r` owns the pointer, so this
            // arm always ends the capture, and the fold happens once.
            let delta = input.pointer_travel();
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
            let mut logged_angle = st.angle;
            if self.capture.r_capture {
                // The release snaps a near quarter turn exactly, and it is the only
                // place that snaps: the drag itself turns freely.
                // A pivot turn keeps its point on screen through the snap.
                logged_angle = rotate::snap_deg(st.angle);
                outcome.snap_rotation = true;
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
                    speed = ctx.pan_drag_speed,
                    dragged = f_dragged,
                    angle = logged_angle,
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
        let zoom_pressed = input.is_button_pressed(MouseButton::Right);
        let zoom_released = input.is_button_released(MouseButton::Right);
        if zoom_pressed
            && !self.capture.f_capture
            && !self.capture.r_capture
            && !self.capture.zoom_btn_capture
        {
            if !self.capture.pointer_captured {
                self.capture.grab_pos = input.cursor_position();
                self.capture.drag_virtual = self.capture.grab_pos;
                grab_pointer(input, host);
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
        let drag_pressed = input.is_button_pressed(MouseButton::Left);
        let drag_released = input.is_button_released(MouseButton::Left);
        if drag_pressed && !self.capture.f_capture && !self.capture.r_capture {
            if !self.capture.pointer_captured {
                self.capture.grab_pos = input.cursor_position();
                self.capture.drag_virtual = self.capture.grab_pos;
                grab_pointer(input, host);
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
            if ctx.debug && self.capture.pointer_captured {
                let travel = self.capture.drag_virtual - self.capture.grab_pos;
                tracing::debug!(
                    grab_x = self.capture.grab_pos.x,
                    grab_y = self.capture.grab_pos.y,
                    virtual_x = self.capture.drag_virtual.x,
                    virtual_y = self.capture.drag_virtual.y,
                    speed = ctx.pan_drag_speed,
                    pointer_x = input.cursor_position().x,
                    pointer_y = input.cursor_position().y,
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
            self.capture.drop_capture(input, host);
        }
        // Auto-repeat: the initial press fires at once, and the hold fires at the
        // X server repeat rate after its delay.
        let now = ctx.elapsed;
        let (delay, rate) = keyrepeat::settings();
        let mouse_nav = read_nav_mouse(input);
        let next_edge = nav_next_edge || mouse_nav.next.edge;
        let prev_edge = nav_prev_edge || mouse_nav.prev.edge;
        // A held Shift moves the Space hold to the previous direction, so a hold
        // repeats the way its press edge stepped.
        let space_held = input.is_key_down(KeyCode::Space);
        let next_held =
            input.is_key_down(KeyCode::KeyN) || (space_held && !ctx.shift) || mouse_nav.next.held;
        let prev_held = input.is_key_down(KeyCode::KeyP)
            || input.is_key_down(KeyCode::Backspace)
            || (space_held && ctx.shift)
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
            && let Some(cur) = st
                .open_id
                .and_then(|id| grid.as_ref().and_then(|g| g.index_of(id)))
        {
            let n = grid.as_ref().map_or(0, |g| g.entries.len());
            let t = if jump_first { 0 } else { n - 1 };
            nav = Some(t as i64 - cur as i64);
        }
        // Some input setups (IMEs, unusual X11 input methods) deliver Enter as a
        // character event ('\n' or '\r'), and the code accepts both.
        // A typed `+`/`-` teaches its physical keycode (see `zoomkeys::TypedKeys`),
        // which covers the layouts where those keys do not sit on their US
        // keycodes: the code then polls that keycode's held state, so the motion
        // stays continuous however the auto-repeat behaves.
        for typed in input.typed() {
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
            let kept = st.selection;
            let dragging = self.region_drag.take();
            if kept.is_none() && dragging.is_none() {
                enter = true;
            } else {
                outcome.clear_region = true;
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
        outcome.spread_step = spread_press.filter(|_| self.spread_armed);
        self.spread_armed = !(input.is_key_down(KeyCode::KeyJ)
            || input.is_key_down(KeyCode::KeyK)
            || input.is_key_down(KeyCode::PageDown)
            || input.is_key_down(KeyCode::PageUp));
        outcome.region_press = v_key.then_some(v_square_edge);
        outcome.quit = quit_pressed;
        // `a` toggles pixelated (nearest-neighbor) filtering for the shown
        // texture, and the filter is a draw-time choice, so every texture that
        // arrives later draws with it.
        outcome.pixelated_toggle = pixelated_toggle;

        // `f` tap action: a cursor over the background returns to the grid, one
        // over an image that covers the whole window zooms out, and any other
        // zooms into fill view aimed at the cursor.
        let mut f_open_grid = false;
        let mut f_zoom = false;
        let mut tap_fit_all = false;
        if let Some(m) = f_click
            && st.img.w > 0.0
            && let Some(scale) = st.view_scale
        {
            let offset = st.offset(scale);
            let center = Vec2::new(win_w / 2.0 + offset.x, win_h / 2.0 + offset.y);
            // A turned image must hit-test its own outline, so the point goes
            // back into the unrotated image space first.
            let m = rotate::unrotate_point(m, center, st.angle);
            let ox = (win_w - st.img.w * scale.x) / 2.0 + offset.x;
            let oy = (win_h - st.img.h * scale.y) / 2.0 + offset.y;
            let inside = m.x >= ox
                && m.x < ox + st.img.w * scale.x
                && m.y >= oy
                && m.y < oy + st.img.h * scale.y;
            let filled = ox <= 0.0
                && oy <= 0.0
                && ox + st.img.w * scale.x >= win_w
                && oy + st.img.h * scale.y >= win_h;
            if !inside {
                f_open_grid = grid.is_some();
            } else if filled {
                tap_fit_all = true;
            } else {
                f_zoom = true;
            }
        }
        outcome.tap_fit_all = tap_fit_all;
        if f_open_grid {
            enter = true;
        }
        // A host pane draws no grid, and a grid of one cell is no grid either,
        // so `Enter` and `ESC` stay in the image view and never take the
        // picture off screen.
        let return_to_grid = ctx.shows_grid && grid_behind(grid.as_ref()) && enter;
        if return_to_grid {
            outcome.transition = Some(Transition::ReturnToGrid);
        }

        // Prev/next while viewing, which needs a grid to navigate. A ready
        // texture swaps in the same frame, a decode in flight is waited on, and
        // the streaming loader takes over otherwise.
        // The spreads of a book all sit in one figure, so a step always moves to
        // another file.
        if !return_to_grid && let Some(delta) = nav {
            outcome.transition = Some(Transition::Navigate(delta));
        }

        // Capital W and capital E arrive as W/E plus shift.
        if input.is_key_pressed(KeyCode::KeyW) {
            outcome.zoom = Some(ZoomAction::Recenter(if ctx.shift {
                ZoomMode::FitAll
            } else {
                ZoomMode::FitDown
            }));
        } else if input.is_key_pressed(KeyCode::KeyE) {
            outcome.zoom = Some(ZoomAction::Recenter(if ctx.shift {
                ZoomMode::FitHeight
            } else {
                ZoomMode::FitWidth
            }));
        } else if f_zoom {
            // `f` tap inside the image zooms into fill view aimed at the cursor.
            outcome.zoom = Some(ZoomAction::FillAtCursor);
        } else if input.is_key_pressed(KeyCode::KeyT) && !ctx.shift {
            // t toggles between the whole image visible (fit-all) and the window
            // completely covered (fill), which stays distinct for any image and
            // window combination.
            // Shift+T is the recolor toggle and lands above.
            outcome.zoom = Some(ZoomAction::ToggleFill);
        }
        outcome
    }
}

/// What one frame of input asks the open and advance stages to do.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Outcome {
    /// The view was in image mode when this frame's gestures ran.
    pub(super) was_image: bool,
    /// Quit the viewer.
    pub(super) quit: bool,
    /// The open or mode transition the gestures ask for.
    pub(super) transition: Option<Transition>,
    /// Toggle the recolored theme.
    pub(super) recolor_toggle: bool,
    /// Toggle nearest-neighbor filtering.
    pub(super) pixelated_toggle: bool,
    /// Drop the kept region selection.
    pub(super) clear_region: bool,
    /// One spread step in this direction, when the press armed it.
    pub(super) spread_step: Option<isize>,
    /// Start a `v` region drag, with whether it is square.
    pub(super) region_press: Option<bool>,
    /// Set the rotation pivot to [`Self::pivot`].
    pub(super) pivot_start: bool,
    /// The pivot [`Self::pivot_start`] sets, or `None` for the image center.
    pub(super) pivot: Option<Vec2>,
    /// Snap the rotation to a quarter turn.
    pub(super) snap_rotation: bool,
    /// An `f` tap over a filling image asked for fit-all.
    pub(super) tap_fit_all: bool,
    /// The zoom-mode change from `W`, `E`, `T` or an `f` tap.
    pub(super) zoom: Option<ZoomAction>,
}

/// A mode change the gestures asked the open stage to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Transition {
    /// Open the grid entry at this index.
    GridOpen(usize),
    /// Return from the image view to the grid.
    ReturnToGrid,
    /// Step to another entry by this delta.
    Navigate(i64),
}

/// A zoom-mode intent from the keys or the `f` tap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ZoomAction {
    /// Set a mode and recenter the pan.
    Recenter(ZoomMode),
    /// Toggle fit-all and fill.
    ToggleFill,
    /// Fill the window, aimed at the cursor when the view allows it.
    FillAtCursor,
}

/// The per-frame inputs the gesture stage reads besides the input state.
#[derive(Debug, Clone, Copy)]
pub(super) struct Context {
    /// The window size in physical pixels.
    pub(super) win: Vec2,
    /// Seconds since the viewer started.
    pub(super) elapsed: f64,
    /// Shift is held now.
    pub(super) shift: bool,
    /// Debug logging is enabled.
    pub(super) debug: bool,
    /// How far one unit of raw travel moves a pan; read once at launch.
    pub(super) pan_drag_speed: f32,
    /// The pane draws the grid, so `Enter` and `ESC` can return to it.
    pub(super) shows_grid: bool,
}

#[cfg(test)]
mod tests {
    use winit::event::{ElementState, MouseButton};

    use super::*;
    use crate::{
        fixtures::{RecordingHost, view_state},
        surface::Size,
        view::{Mode, ZoomMode},
        viewer::advance,
    };

    fn context(win: Vec2, shift: bool) -> Context {
        Context {
            win,
            elapsed: 0.0,
            shift,
            debug: false,
            pan_drag_speed: 1.0,
            shows_grid: false,
        }
    }

    fn advance_context(win: Vec2, plane_moved: bool) -> advance::Context {
        advance::Context {
            win,
            dt: 1.0 / 60.0,
            resized: false,
            plane_moved,
            shift: false,
            pan_drag_speed: 1.0,
            page_glide: Some(0.05),
        }
    }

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

    /// The right button joins a running left pan, the grab stays until the last
    /// hold lets go, and both zoom and pan drive one frame.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_right_zoom_press_joins_a_left_pan_and_keeps_the_capture() {
        let win = Vec2::new(100.0, 100.0);
        let mut st = view_state();
        st.mode = Mode::Image;
        st.img = Size { w: 100.0, h: 100.0 };
        st.zoom = ZoomMode::FitAll;
        st.view_scale = Some(crate::region::Scale::uniform(1.0));
        let mut input = Input::default();
        let mut gesture = Gesture::new();
        let mut grid = None;
        let mut host = RecordingHost::default();

        input.cursor(Vec2::new(50.0, 50.0));
        input.button(MouseButton::Left, ElementState::Pressed);
        let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &context(win, false));
        assert_eq!(host.grabs, 1, "the left press grabs once");
        assert!(gesture.capture.pointer_captured);
        assert!(gesture.capture.left_pan());
        advance::run(
            &mut st,
            &mut input,
            &mut gesture,
            &mut host,
            &advance_context(win, false),
            &outcome,
        );
        input.begin_frame();

        input.button(MouseButton::Right, ElementState::Pressed);
        input.motion(Vec2::new(0.0, -10.0));
        let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &context(win, false));
        assert_eq!(
            host.grabs, 1,
            "the right zoom joins the running left drag instead of grabbing again"
        );
        assert!(gesture.capture.pointer_captured);
        assert!(gesture.capture.zoom_hold() && gesture.capture.left_pan());
        advance::run(
            &mut st,
            &mut input,
            &mut gesture,
            &mut host,
            &advance_context(win, false),
            &outcome,
        );
        assert!(
            matches!(st.zoom, ZoomMode::Free(_)),
            "the right button zooms: {:?}",
            st.zoom
        );
        assert!(
            st.target_pan.y < 0.0,
            "the left button pans beside the zoom: {:?}",
            st.target_pan
        );
        assert!(
            st.view_scale.is_some_and(|scale| scale.x > 1.0),
            "the on-screen scale follows the zoom: {:?}",
            st.view_scale
        );
        input.begin_frame();

        let before = st.target_pan.x;
        input.button(MouseButton::Right, ElementState::Released);
        input.motion(Vec2::new(-8.0, 0.0));
        let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &context(win, false));
        assert_eq!(
            host.releases, 0,
            "the left drag keeps the grab a right-button zoom ended"
        );
        assert!(gesture.capture.pointer_captured);
        assert!(gesture.capture.left_pan());
        assert!(!gesture.capture.zoom_hold());
        advance::run(
            &mut st,
            &mut input,
            &mut gesture,
            &mut host,
            &advance_context(win, false),
            &outcome,
        );
        assert!(
            st.target_pan.x < before,
            "the pan runs on after the zoom releases: {:?} from {before}",
            st.target_pan
        );
        input.begin_frame();

        input.button(MouseButton::Left, ElementState::Released);
        let _ = gesture.run(&mut input, &st, &mut grid, &mut host, &context(win, false));
        assert_eq!(host.releases, 1, "the last release hands the pointer back");
        assert_eq!(
            host.placements,
            vec![Vec2::new(50.0, 50.0)],
            "the pointer returns to the grab point"
        );
        assert!(!gesture.capture.pointer_captured);
    }

    /// One spread step per press: a held key never chains another step, and its
    /// release re-arms the press.
    #[test]
    fn one_spread_step_per_press_and_release_rearms() {
        let win = Vec2::new(100.0, 100.0);
        let st = view_state();
        let mut input = Input::default();
        let mut gesture = Gesture::new();
        let mut grid = None;
        let mut host = RecordingHost::default();
        let ctx = context(win, false);
        let shifted = context(win, true);

        for (key, want) in [(KeyCode::PageDown, 1isize), (KeyCode::PageUp, -1)] {
            input.key(key, ElementState::Pressed, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            assert_eq!(outcome.spread_step, Some(want), "{key:?} press steps once");
            input.begin_frame();
            for _ in 0..3 {
                let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
                assert_eq!(
                    outcome.spread_step, None,
                    "a held {key:?} does not chain another step"
                );
            }
            input.key(key, ElementState::Pressed, true, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            assert_eq!(
                outcome.spread_step, None,
                "an auto-repeat press of {key:?} steps nothing"
            );
            input.begin_frame();
            input.key(key, ElementState::Pressed, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            assert_eq!(
                outcome.spread_step, None,
                "a second press while {key:?} is down steps nothing"
            );
            input.begin_frame();
            input.key(key, ElementState::Released, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            assert_eq!(outcome.spread_step, None);
            input.begin_frame();
            input.key(key, ElementState::Pressed, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            assert_eq!(
                outcome.spread_step,
                Some(want),
                "releasing {key:?} re-arms the step"
            );
            input.begin_frame();
            input.key(key, ElementState::Released, false, false, None);
            let _ = gesture.run(&mut input, &st, &mut grid, &mut host, &ctx);
            input.begin_frame();
        }

        input.key(
            KeyCode::ShiftLeft,
            ElementState::Pressed,
            false,
            false,
            None,
        );
        input.begin_frame();
        for (key, want) in [(KeyCode::KeyJ, 1isize), (KeyCode::KeyK, -1)] {
            input.key(key, ElementState::Pressed, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &shifted);
            assert_eq!(outcome.spread_step, Some(want), "Shift+{key:?} steps once");
            input.begin_frame();
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &shifted);
            assert_eq!(
                outcome.spread_step, None,
                "a held Shift+{key:?} does not chain another step"
            );
            input.key(key, ElementState::Released, false, false, None);
            let _ = gesture.run(&mut input, &st, &mut grid, &mut host, &shifted);
            input.begin_frame();
            input.key(key, ElementState::Pressed, false, false, None);
            let outcome = gesture.run(&mut input, &st, &mut grid, &mut host, &shifted);
            assert_eq!(
                outcome.spread_step,
                Some(want),
                "releasing Shift+{key:?} re-arms the step"
            );
            input.begin_frame();
            input.key(key, ElementState::Released, false, false, None);
            let _ = gesture.run(&mut input, &st, &mut grid, &mut host, &shifted);
            input.begin_frame();
        }
    }
}
