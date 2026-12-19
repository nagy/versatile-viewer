//! The advance stage: one frame of view motion over [`ViewState`].
//!
//! The stage advances the fit, zoom, pan, rotation, ramps, wheel, mouse-anchored
//! zoom drift, spread step and `v` region drag. It names no renderer, device,
//! queue, texture or display pass; the one side effect that needs an uploader
//! (`ViewState::prefetch_spread`) answers [`Outcome::prefetch_spread`] for the
//! frame sequencer to run with the renderer's uploader.
//!
//! [`apply_gesture`] lands the gesture outcomes that precede an open transition,
//! so the transition's reset of the view can still replace them; [`run`] then
//! moves the view after the transition.

use winit::keyboard::KeyCode;

use super::{
    Host,
    gesture::{Gesture, Outcome as GestureOutcome, ZoomAction, place_pointer},
};
use crate::{
    dim,
    draw::Vec2,
    input::Input,
    map_view::MapView,
    region_sel, rotate,
    view::{
        ALT_ZOOM_STEP, EASE_TIME, NavKeys, PAN_RATE, ROTATE_DRAG_SPAN, ROTATE_DRAG_SPEED,
        ViewState, ZOOM_ANCHOR_DRIFT, ZOOM_DRAG_SPAN, ZOOM_DRAG_SPEED, ZOOM_IN, ZOOM_OUT, ZoomMode,
        aim_fill_pan, keep_pivot, selection_rect,
    },
};

/// The per-frame inputs the advance stage reads besides the view and gesture.
#[derive(Debug, Clone, Copy)]
pub(super) struct Context {
    /// The window size in physical pixels.
    pub(super) win: Vec2,
    /// Seconds since the previous frame.
    pub(super) dt: f32,
    /// The window changed size this frame.
    pub(super) resized: bool,
    /// The open source moved the plane this frame.
    pub(super) plane_moved: bool,
    /// Shift is held now.
    pub(super) shift: bool,
    /// How far one unit of raw travel moves a pan; read once at launch.
    pub(super) pan_drag_speed: f32,
    /// The ease of a page step, or `None` for a step that lands at once.
    pub(super) page_glide: Option<f32>,
}

/// What the advance stage asks the frame sequencer to run with the uploader.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Outcome {
    /// The spread step asked for its landing patch on a worker.
    pub(super) prefetch_spread: bool,
}

fn apply_zoom(st: &mut ViewState, input: &Input, win_w: f32, win_h: f32, action: ZoomAction) {
    let fill = |st: &mut ViewState| {
        // Zoom-in lands with the image point under the mouse at the window
        // center, clamped so the window never shows background, and zoom-out
        // recenters.
        // A stated viewport already fills the window on both axes, so aiming
        // at the cursor would only jump the picture.
        if st.img.w > 0.0 && st.view_scale.is_some() && st.viewport.is_none() {
            st.target_pan = aim_fill_pan(st, input.cursor_position(), win_w, win_h);
        } else {
            st.target_pan = Vec2::ZERO;
        }
    };
    match action {
        ZoomAction::Recenter(mode) => {
            st.zoom = mode;
            st.target_pan = Vec2::ZERO;
        }
        ZoomAction::ToggleFill => {
            st.zoom = if st.zoom == ZoomMode::Fill {
                ZoomMode::FitAll
            } else {
                ZoomMode::Fill
            };
            if st.zoom == ZoomMode::Fill {
                fill(st);
            } else {
                st.target_pan = Vec2::ZERO;
            }
        }
        ZoomAction::FillAtCursor => {
            st.zoom = ZoomMode::Fill;
            fill(st);
        }
    }
}

/// Apply the gesture outcomes that land before the frame's open transition.
///
/// These are the capture release snap, a fresh pivot, a dropped region, the
/// pixelated toggle and an `f` tap over a filling image. The open transition may
/// install another picture and reset the view, so it runs after these land.
pub(super) fn apply_gesture(st: &mut ViewState, acted: &GestureOutcome, win: Vec2) {
    if acted.clear_region {
        st.selection = None;
    }
    if acted.pivot_start {
        st.pivot = acted.pivot;
    }
    if acted.snap_rotation {
        let before = st.angle;
        st.angle = rotate::snap_deg(st.angle);
        keep_pivot(st, before, win.x, win.y);
    }
    if acted.pixelated_toggle {
        st.pixelated = !st.pixelated;
    }
    if acted.tap_fit_all {
        st.zoom = ZoomMode::FitAll;
        st.target_pan = Vec2::ZERO;
    }
}

/// Advance one frame of the map: drain decoded tiles, pan and zoom.
pub(super) fn run_map(map: &mut MapView, input: &Input, size: (u32, u32), dt: f32) {
    map.update(input, size, f64::from(dt));
}

/// Advance one frame of view motion and region drag.
#[allow(clippy::too_many_lines)]
pub(super) fn run(
    st: &mut ViewState,
    input: &mut Input,
    gesture: &mut Gesture,
    host: &mut dyn Host,
    ctx: &Context,
    acted: &GestureOutcome,
) -> Outcome {
    let win = ctx.win;
    let (win_w, win_h) = (win.x, win.y);
    let dt = ctx.dt;

    if let Some(action) = acted.zoom {
        apply_zoom(st, input, win_w, win_h, action);
    }

    let mut outcome = Outcome::default();

    // Before the header arrives the image dimensions are unknown, and every
    // scale and pan reading divides by them.
    if st.img.w > 0.0 {
        // The fit modes recompute this every frame, so a resize stays correct.
        let fit_scale = st.fit_scale(win);

        // Ctrl + j/k zoom like `+`/`-`, so a held Ctrl turns the two pan keys
        // into zoom keys, and Ctrl+Shift+j/k keeps the Shift speed.
        let ctrl =
            input.is_key_down(KeyCode::ControlLeft) || input.is_key_down(KeyCode::ControlRight);
        let ctrl_zoom_in = ctrl && input.is_key_down(KeyCode::KeyJ);
        let ctrl_zoom_out = ctrl && input.is_key_down(KeyCode::KeyK);
        // Ctrl moves the zoom keys to the source's own zoom only where the
        // source states one (see `ViewState::states_alt_zoom`).
        let alt_zooms = ctrl && st.states_alt_zoom();
        // The physical keys `+` and `-` sit on, which the typed characters
        // above may have taught (see `zoomkeys::TypedKeys`).
        let zoom_in_held = input.is_key_down(KeyCode::Equal)
            || input.is_key_down(KeyCode::NumpadAdd)
            || gesture
                .zoom_keys
                .zoom_in_key()
                .is_some_and(|k| input.is_key_down(k));
        let zoom_out_held = input.is_key_down(KeyCode::Minus)
            || input.is_key_down(KeyCode::NumpadSubtract)
            || gesture
                .zoom_keys
                .zoom_out_key()
                .is_some_and(|k| input.is_key_down(k));
        // Shift+J/K step a spread when the open surface names a spread
        // column, so those two keys do not pan while the step can run, and a
        // book whose surface has not landed yet keeps the doubled pan.
        let spread_keys = ctx.shift && st.source.as_ref().is_some_and(|s| s.spread_count() > 0);
        let nav = NavKeys {
            left: input.is_key_down(KeyCode::KeyH) || input.is_key_down(KeyCode::ArrowLeft),
            right: input.is_key_down(KeyCode::KeyL) || input.is_key_down(KeyCode::ArrowRight),
            up: (input.is_key_down(KeyCode::KeyK) && !ctrl_zoom_out && !spread_keys)
                || input.is_key_down(KeyCode::ArrowUp),
            down: (input.is_key_down(KeyCode::KeyJ) && !ctrl_zoom_in && !spread_keys)
                || input.is_key_down(KeyCode::ArrowDown),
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
        let shift_speed = if ctx.shift {
            crate::SHIFT_SPEED_MULTIPLIER as f32
        } else {
            1.0
        };
        let motion = st
            .ramps
            .tick(nav, win_w.max(win_h) * PAN_RATE, dt, shift_speed);
        // Fold the ramped delta into the pan and its target together, so the
        // pan follows the ramp at once and the ease below sees no leftover
        // distance.
        st.pan += motion.pan;
        st.target_pan += motion.pan;
        // A held `Shift+F` or the right button turns the vertical mouse travel
        // into the free zoom, so the pointer replaces the wheel with one
        // continuous rate: up zooms in and down zooms out, and the capture
        // keeps the travel from stopping at a screen edge.
        // The step comes from this frame's travel, so a held pointer holds the
        // scale.
        let delta = input.pointer_travel();
        let zoom_drag = gesture.capture.zoom_hold();
        if zoom_drag {
            // The grab edge seeds the anchor, and the drift carries it from
            // frame to frame.
            st.zoom_anchor = Some(
                *gesture
                    .capture
                    .hold_anchor
                    .get_or_insert(gesture.capture.grab_pos),
            );
            if delta.y != 0.0 {
                // One e-fold of scale per `ZOOM_DRAG_SPAN` of travel, where the
                // span scales with the window.
                let span = win_w.max(win_h) * ZOOM_DRAG_SPAN;
                let r = (-delta.y * ZOOM_DRAG_SPEED / span).exp();
                let base = st.zoom.free_or(fit_scale);
                // The band is relative to the fit, so a document whose units
                // make a fit of a thousandth of a pixel still steps one factor
                // rather than snapping to a floor.
                st.zoom = ZoomMode::Free(base.scaled(r).within(fit_scale, ZOOM_OUT, ZOOM_IN));
            }
        }
        // A held `r` turns the vertical mouse travel into the image angle,
        // with down clockwise and up counter-clockwise, and each frame adds
        // its travel to the angle on screen, so a new hold continues from it.
        if gesture.capture.r_capture {
            // One full turn per `ROTATE_DRAG_SPAN` of travel, where the span
            // scales with the window.
            let span = win_w.max(win_h) * ROTATE_DRAG_SPAN;
            let from = st.angle;
            st.angle = rotate::apply_turn(st.angle, delta.y * ROTATE_DRAG_SPEED, span);
            // A pivot turns the image in place: the pan takes the shift the
            // plain centered turn would move the pivot by, so the point under
            // the pivot keeps its window spot.
            keep_pivot(st, from, win_w, win_h);
        }

        // The held +/- keys scale the free-zoom factor itself, with a ramped
        // speed, and the on-screen scale takes the ramped factor directly: an
        // exponential ease on top would lag a target that moves every frame,
        // and that lag reads as stepping.
        let zoom_step = motion.zoom;
        if let Some(factor) = zoom_step {
            let base = st.zoom.free_or(fit_scale);
            st.zoom = ZoomMode::Free(base.scaled(factor).within(fit_scale, ZOOM_OUT, ZOOM_IN));
            // A keyboard zoom centers on the picture, and a `None` anchor falls
            // back to the window center.
            st.zoom_anchor = None;
        }
        // The ramped factor multiplies the level a source calls its own zoom
        // and never the picture's scale (see `ViewState::set_alt_zoom`).
        let alt_step = motion.alt_zoom;
        if let Some(factor) = alt_step {
            st.set_alt_zoom(st.alt_zoom * factor);
        }
        // A `Shift+F` or right-button drag rides the pointer, so its target
        // moves every frame: the ease must stay out of its way.
        let target_scale = st.zoom.free_or(fit_scale);

        // The exponential ease only carries a discrete jump (a fit mode change,
        // the wheel, the `f` aim) the rest of the way.
        let prev_scale = st.view_scale;
        let alpha = 1.0 - (-dt / EASE_TIME).exp();
        st.view_scale = Some(match st.view_scale {
            None => target_scale,
            // A plane that moved, like a window that did, leaves the scale
            // measured for the frame before it: a launch eases no picture into
            // the pane, it shows it there.
            Some(_) if ctx.resized || ctx.plane_moved => target_scale,
            Some(_) if zoom_step.is_some() => target_scale,
            Some(s) => s.eased(target_scale, alpha),
        });

        // A discrete zoom step (the wheel) replaces the target the held keys
        // build, and anchors the ease at the cursor, so the image point under
        // the mouse stays put while the scale eases.
        let wheel = input.wheel_move();
        if wheel != 0.0 {
            if alt_zooms {
                // Ctrl and the wheel names the source's own zoom one notch at a
                // time, and the level on screen walks to it over the ease below.
                let factor = ALT_ZOOM_STEP.powf(wheel);
                st.aim_alt_zoom(st.alt_zoom_target * factor);
            } else {
                let factor = 1.25f32.powf(wheel);
                st.zoom = ZoomMode::Free(
                    target_scale
                        .scaled(factor)
                        .within(fit_scale, ZOOM_OUT, ZOOM_IN),
                );
                st.zoom_anchor = Some(input.cursor_position());
            }
        }
        // The source's own zoom follows the level a notch named with the same
        // ease the picture's scale follows its own.
        // A held key already moved the level itself and wrote the target beside
        // it, so this stands still under a hold.
        st.ease_alt_zoom(alpha);
        // A pan rides the captured pointer, and the drag delta is already
        // per-frame: piling the 50 ms pan ease on top of the vsync latency
        // reads as lag.
        let pan_hold = gesture.capture.left_pan()
            || (gesture.capture.f_capture && !gesture.capture.f_zoom_capture);
        // Any captured pointer (a left drag, a held `f`, or the right button)
        // pans or zooms, and an `r` capture turns the image instead.
        let dragging = gesture.capture.pointer_captured;
        if dragging {
            let delta = input.pointer_travel();
            // The virtual cursor follows physical travel 1:1, for the debug
            // crosshair.
            gesture.capture.drag_virtual.x += delta.x;
            gesture.capture.drag_virtual.y += delta.y;
            // A zoom hold beside a pan does not take the vertical axis away: a
            // left drag during a right-button zoom both scales and moves the
            // picture.
            if pan_hold {
                st.target_pan.x += delta.x * ctx.pan_drag_speed;
                st.target_pan.y += delta.y * ctx.pan_drag_speed;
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
        let continuous_zoom = gesture.capture.zoom_hold();
        let scale = st.view_scale.unwrap();
        if matches!(st.zoom, ZoomMode::Free(_))
            && let Some(s_old) = prev_scale
            && ((scale.x - s_old.x).abs() > f32::EPSILON
                || (scale.y - s_old.y).abs() > f32::EPSILON)
            && s_old.is_drawable()
        {
            let center = Vec2 {
                x: win_w / 2.0,
                y: win_h / 2.0,
            };
            let anchor = st.zoom_anchor;
            let a = anchor.unwrap_or(center);
            let (ax, ay) = (a.x, a.y);
            let keyboard_zoom = anchor.is_none();
            // The offset that holds the anchored surface point still, solved
            // per axis (see `region::Frame::anchored`).
            let held = st
                .frame_at(win, st.pan, s_old)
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
            let placed = st.view_pan(scale);
            let dx = held.x + d.x - placed.x - st.pan.x;
            let dy = held.y + d.y - placed.y - st.pan.y;
            st.pan.x += dx;
            st.pan.y += dy;
            st.target_pan.x += dx;
            st.target_pan.y += dy;
            if !keyboard_zoom {
                st.zoom_anchor = Some(a + d);
                if continuous_zoom {
                    // The drag anchor carries the drift into the next frame.
                    gesture.capture.hold_anchor = st.zoom_anchor;
                }
            }
            // Ride the pointer along with the drifted image point, which never
            // runs while a drag has the pointer captured, and keyboard zoom
            // leaves the cursor wherever it is.
            if d != Vec2::ZERO && !keyboard_zoom && !gesture.capture.pointer_captured {
                tracing::debug!(anchor_x = ax, anchor_y = ay, "zoom drift anchor");
                place_pointer(input, host, st.zoom_anchor.unwrap());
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
        st.align_open_box(win_h);
        // A spread step runs after the align, and the align then sees a target
        // it did not write, so it stays out of the way and the view keeps the
        // spread the step landed on.
        if let Some(step) = acted.spread_step
            && st.step_spread(step, win_h)
        {
            // `VV_PAGE_GLIDE=0` asks for the step to land in the frame of the
            // press, so the pan and its target are written together.
            if ctx.page_glide.is_none() {
                st.pan = st.target_pan;
                st.spread_glide = None;
            }
            // The landing spread is known now, so its raster patch paints on a
            // worker for a source whose list cannot draw it.
            outcome.prefetch_spread = true;
        }
        // A resize frame snaps the pan too, so it does not glide after the new
        // fit offset.
        if ctx.resized {
            st.pan = st.target_pan;
        }
        // While dragging, the image sticks to the cursor, and only the
        // zoom-anchor shift above touches pan.
        if dragging {
            st.pan = st.target_pan;
        }
        // A page step glides at the ease it was given at launch, and any other
        // motion of the target ends the glide and takes the ordinary ease.
        let gliding = st
            .spread_glide
            .is_some_and(|goal| (goal - st.target_pan).length() <= 0.5);
        if !gliding {
            st.spread_glide = None;
        }
        let ease_time = if gliding {
            ctx.page_glide.unwrap_or(EASE_TIME)
        } else {
            EASE_TIME
        };
        let pan_alpha = 1.0 - (-dt / ease_time).exp();
        st.pan.x += (st.target_pan.x - st.pan.x) * pan_alpha;
        st.pan.y += (st.target_pan.y - st.pan.y) * pan_alpha;
        // Snap when the residual glide is sub-pixel.
        if (st.target_pan.x - st.pan.x).abs() < 0.25 {
            st.pan.x = st.target_pan.x;
        }
        if (st.target_pan.y - st.pan.y).abs() < 0.25 {
            st.pan.y = st.target_pan.y;
        }
        // The step ends once the pan lands on the spread.
        if st.pan == st.target_pan {
            st.spread_glide = None;
        }
        // `v` region selection: the press anchors at the picture point under the
        // pointer, the pointer moves the opposite corner, and the release keeps
        // the rect.
        // A press inside the kept region carries that rect instead and keeps its
        // size, so `v` both spans and moves, and a press that releases without
        // travel commits nothing.
        // The rect lives in source units, so a pan, a zoom and a turn keep the
        // region on the picture while the drag runs.
        let img = dim::SurfaceSize::new(st.img.w, st.img.h);
        let frame = st.frame(win);
        if let Some(square) = acted.region_press
            && gesture.region_drag.is_none()
            && !gesture.capture.pointer_captured
            && let Some(frame) = frame
        {
            let mouse = dim::window_point(input.cursor_position());
            let drag = region_sel::press(frame.to_image(mouse), mouse, img, st.selection, square);
            gesture.region_drag = Some(drag);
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
        if let Some(drag) = gesture.region_drag
            && !input.is_key_down(KeyCode::KeyV)
        {
            // The release reads the same rect the draw shows, so the committed
            // region is the one on screen.
            st.selection = selection_rect(
                st.frame(win),
                None,
                Some(drag),
                dim::window_point(input.cursor_position()),
            );
            gesture.region_drag = None;
            tracing::debug!(
                region = ?st.selection.map(|r| (
                    r.min_x(),
                    r.min_y(),
                    r.width(),
                    r.height()
                )),
                "region release"
            );
        }
    } // st.img.w > 0.0: fit/pan math needs known dimensions

    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fixtures::view_state, region};

    #[test]
    fn gesture_outcomes_land_before_a_transition() {
        let mut st = view_state();
        st.selection = Some(region::crop(1.0, 2.0, 3.0, 4.0));
        st.angle = 89.0;
        st.pixelated = false;
        st.zoom = ZoomMode::Fill;
        let acted = GestureOutcome {
            clear_region: true,
            pivot_start: true,
            pivot: Some(Vec2::new(7.0, 8.0)),
            snap_rotation: true,
            pixelated_toggle: true,
            tap_fit_all: true,
            ..GestureOutcome::default()
        };
        apply_gesture(&mut st, &acted, Vec2::new(100.0, 100.0));
        assert!(st.selection.is_none(), "the region drops before the open");
        assert_eq!(st.pivot, Some(Vec2::new(7.0, 8.0)));
        assert_eq!(st.angle, 90.0, "the release snaps before the open");
        assert!(st.pixelated, "the filter toggle lands before the open");
        assert_eq!(st.zoom, ZoomMode::FitAll);
        assert_eq!(st.target_pan, Vec2::ZERO);
    }
}
