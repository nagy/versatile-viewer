//! The keyboard and the pointer, as one frame's worth of state.
//!
//! # Held state, frame edges and repeats
//!
//! The view ramps advance on held state, so a hold must read `true` every frame
//! between its press and its release: [`Input::is_key_down`] answers that.
//! A one-shot action reads an edge, which [`Input::pressed_keys`] answers for
//! one frame only.
//!
//! X11 auto-repeat arrives as a fresh press event with `repeat` set, so the grid
//! steps its selection on [`Input::repeated_keys`] and every one-shot action
//! skips it.
//! The image nav keys repeat from their held state instead
//! (`vv_core::keyrepeat`), because a hold of two keys and the mouse side
//! buttons need one schedule per key.
//!
//! # A press this window saw
//!
//! A window manager that binds a key for itself, such as the `l` of a vim-style
//! workspace switch, still holds that key when the window arrives.
//! X replays every key that is down as a synthetic press when the window gains
//! the focus, and the first auto-repeat after them carries no repeat flag, so
//! the flag alone cannot tell a real press from a held key.
//! [`Input::key`] therefore marks a synthetic press as stale and starts no hold
//! from it: a motion begins only at a press this window saw go down, and a
//! release of the stale key hands it back.
//!
//! # The pointer
//!
//! Two sources exist and they do not measure the same travel.
//! [`Input::motion`] takes the raw device deltas of `DeviceEvent::MouseMotion`,
//! which carry no pointer acceleration: a captured drag reads that source, and
//! the pan multiplies it by the viewer's own factor.
//! [`Input::cursor`] takes the window positions of `CursorMoved`, which carry
//! the acceleration and the desktop scale.
//!
//! A drag that holds the pointer ([`Input::capture`]) swaps the two roles: the
//! platform position stands still, because a grab keeps the pointer in place,
//! and the raw travel becomes the pointer's motion, which is why a drag never
//! stops at a screen edge.
//! A free pointer reads the platform position alone, so the raw travel of the
//! same movement never shifts the hover point by a few pixels.
//!
//! A virtual X server (XTEST) reports the absolute pointer position as those raw
//! values, sometimes twice, which looks like a double-speed drag: that is an
//! injection artifact of a test harness, so no delta sanity clamp belongs here.
//!
//! # Typed text
//!
//! A `+` or `-` on a non-US layout names its physical key only through the
//! keyboard event that produced it, so [`Input::typed`] pairs the character
//! with that key's code. [`crate::zoomkeys`] learns the pair from it.

use std::collections::HashSet;

use winit::{
    event::{ElementState, MouseButton, MouseScrollDelta},
    keyboard::KeyCode,
};

use crate::draw::Vec2;

/// One wheel notch, in pixels of a pixel-precision scroll device.
const WHEEL_PIXEL_NOTCH: f64 = 100.0;

/// The most recent typed character and the physical key that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedChar {
    pub key: KeyCode,
    pub text: char,
}

/// One frame's keyboard, pointer and wheel state.
#[derive(Debug, Default)]
pub struct Input {
    held: HashSet<KeyCode>,
    /// The keys that went down this frame, without a repeat.
    pressed: HashSet<KeyCode>,
    /// The keys that came back as an auto-repeat this frame.
    repeated: HashSet<KeyCode>,
    /// The keys that were already down when the window gained the focus.
    ///
    /// A synthetic press from X adds one, and its release drops it, so a hold
    /// this window never saw begin never moves the picture.
    stale: HashSet<KeyCode>,
    released: HashSet<KeyCode>,
    /// The typed characters of this frame, each with its physical key.
    typed: Vec<TypedChar>,
    /// The pointer position, in window pixels.
    cursor: Vec2,
    /// A drag holds the pointer, so the raw travel moves the pointer.
    captured: bool,
    /// The raw device travel since the last frame.
    travel: Vec2,
    /// The wheel travel since the last frame, in notches.
    wheel: f32,
    buttons: HashSet<MouseButton>,
    pressed_buttons: HashSet<MouseButton>,
    released_buttons: HashSet<MouseButton>,
}

/// The notches of one platform wheel report.
///
/// A line delta is a notch already, and a pixel delta becomes one by the
/// platform's step, so a host outside `winit` can convert its own report to the
/// same unit.
#[must_use]
pub fn notches(delta: MouseScrollDelta) -> f32 {
    match delta {
        MouseScrollDelta::LineDelta(_, y) => y,
        MouseScrollDelta::PixelDelta(position) => (position.y / WHEEL_PIXEL_NOTCH) as f32,
    }
}

impl Input {
    /// Empty the frame edges, so the next frame reads a fresh set.
    ///
    /// The held state, the cursor position and the buttons stay, because they
    /// describe the world and not the frame.
    pub fn begin_frame(&mut self) {
        self.pressed.clear();
        self.repeated.clear();
        self.released.clear();
        self.typed.clear();
        self.travel = Vec2::ZERO;
        self.wheel = 0.0;
        self.pressed_buttons.clear();
        self.released_buttons.clear();
    }

    /// Take one keyboard event.
    ///
    /// `text` is the character the event produced, if any: a modifier press
    /// carries none.
    /// `synthetic` names the press that X replays for a key which was already
    /// down when the window gained the focus, and such a press starts no hold.
    pub fn key(
        &mut self,
        key: KeyCode,
        state: ElementState,
        repeat: bool,
        synthetic: bool,
        text: Option<char>,
    ) {
        match state {
            ElementState::Pressed => {
                if synthetic {
                    self.stale.insert(key);
                    return;
                }
                if self.stale.contains(&key) {
                    // The first auto-repeat of a key held since the focus
                    // arrived, which X reports without the repeat flag.
                    return;
                }
                if !self.captured && matches!(key, KeyCode::KeyF | KeyCode::KeyR) {
                    self.travel = Vec2::ZERO;
                }
                self.held.insert(key);
                if repeat {
                    self.repeated.insert(key);
                } else {
                    self.pressed.insert(key);
                }
                if let Some(text) = text {
                    self.typed.push(TypedChar { key, text });
                }
            }
            ElementState::Released => {
                // A release ends the stale mark as well, because the next press
                // of that key is one this window sees go down.
                self.stale.remove(&key);
                self.held.remove(&key);
                self.released.insert(key);
            }
        }
    }

    /// Take one pointer position, in window pixels.
    ///
    /// A capture ignores it: the grab keeps the pointer in place, so the
    /// platform reports the spot it never leaves while the raw travel moves the
    /// logical pointer.
    pub fn cursor(&mut self, position: Vec2) {
        if !self.captured {
            self.cursor = position;
        }
    }

    /// Move the pointer by the raw device travel of one event.
    ///
    /// The travel is recorded every event, because a capture starts and ends
    /// inside a frame, so a fold of this frame's travel must not depend on
    /// where in the frame the grab switched. A press that starts a capture
    /// clears the hover travel that came before it.
    pub fn motion(&mut self, delta: Vec2) {
        self.travel += delta;
        if self.captured {
            self.cursor += delta;
        }
    }

    /// Put the pointer at a position without reading it as travel.
    ///
    /// A warp moves the real pointer, so the logical one follows even during a
    /// capture, and the warp itself is not a move.
    pub fn set_cursor(&mut self, position: Vec2) {
        self.cursor = position;
    }

    /// Say whether a drag holds the pointer.
    ///
    /// A grab makes the raw travel the pointer's motion; a release hands the
    /// pointer back to the platform.
    pub fn capture(&mut self, held: bool) {
        self.captured = held;
    }

    /// Take one wheel report.
    pub fn wheel(&mut self, delta: MouseScrollDelta) {
        self.wheel_lines(notches(delta));
    }

    /// Take one wheel report that a host already read as notches.
    ///
    /// A host that is not `winit` reads its own wheel events, so it converts
    /// them once and this is the entrance: one notch is one step of the wheel.
    pub fn wheel_lines(&mut self, notches: f32) {
        self.wheel += notches;
    }

    /// Take one mouse button event.
    pub fn button(&mut self, button: MouseButton, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.buttons.insert(button) {
                    if !self.captured {
                        self.travel = Vec2::ZERO;
                    }
                    self.pressed_buttons.insert(button);
                }
            }
            ElementState::Released => {
                self.buttons.remove(&button);
                self.released_buttons.insert(button);
            }
        }
    }

    /// Forget every held key and button.
    ///
    /// A lost focus never delivers the releases of the keys that were down, so
    /// a hold would otherwise stay on after the window came back.
    pub fn forget_held(&mut self) {
        self.held.clear();
        self.stale.clear();
        self.buttons.clear();
    }

    /// Is the key held now?
    #[must_use]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.held.contains(&key)
    }

    /// Did the key go down this frame, without a repeat?
    #[must_use]
    pub fn is_key_pressed(&self, key: KeyCode) -> bool {
        self.pressed.contains(&key)
    }

    /// Did the key come up this frame?
    #[must_use]
    pub fn is_key_released(&self, key: KeyCode) -> bool {
        self.released.contains(&key)
    }

    /// The keys that went down this frame, without a repeat.
    pub fn pressed_keys(&self) -> impl Iterator<Item = KeyCode> + '_ {
        self.pressed.iter().copied()
    }

    /// The keys that came back as an auto-repeat this frame.
    pub fn repeated_keys(&self) -> impl Iterator<Item = KeyCode> + '_ {
        self.repeated.iter().copied()
    }

    /// The typed characters of this frame, each with its physical key.
    #[must_use]
    pub fn typed(&self) -> &[TypedChar] {
        &self.typed
    }

    /// The pointer position, in window pixels.
    #[must_use]
    pub fn cursor_position(&self) -> Vec2 {
        self.cursor
    }

    /// The raw device travel since the last frame.
    #[must_use]
    pub fn pointer_travel(&self) -> Vec2 {
        self.travel
    }

    /// The wheel travel since the last frame, in notches.
    #[must_use]
    pub fn wheel_move(&self) -> f32 {
        self.wheel
    }

    /// Is the button held now?
    #[must_use]
    pub fn is_button_down(&self, button: MouseButton) -> bool {
        self.buttons.contains(&button)
    }

    /// Did the button go down this frame?
    #[must_use]
    pub fn is_button_pressed(&self, button: MouseButton) -> bool {
        self.pressed_buttons.contains(&button)
    }

    /// Did the button come up this frame?
    #[must_use]
    pub fn is_button_released(&self, button: MouseButton) -> bool {
        self.released_buttons.contains(&button)
    }

    /// Did any of these buttons go down this frame?
    #[must_use]
    pub fn any_button_pressed(&self, buttons: &[MouseButton]) -> bool {
        buttons.iter().any(|&b| self.is_button_pressed(b))
    }

    /// Is any of these buttons held now?
    #[must_use]
    pub fn any_button_down(&self, buttons: &[MouseButton]) -> bool {
        buttons.iter().any(|&b| self.is_button_down(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hold reads true every frame, and an edge only once.
    #[test]
    fn a_hold_outlives_its_edge() {
        let mut input = Input::default();
        input.key(KeyCode::KeyH, ElementState::Pressed, false, false, None);
        assert!(input.is_key_down(KeyCode::KeyH));
        assert!(input.is_key_pressed(KeyCode::KeyH));
        input.begin_frame();
        assert!(input.is_key_down(KeyCode::KeyH));
        assert!(!input.is_key_pressed(KeyCode::KeyH));
        input.key(KeyCode::KeyH, ElementState::Released, false, false, None);
        assert!(!input.is_key_down(KeyCode::KeyH));
        assert!(input.is_key_released(KeyCode::KeyH));
    }

    /// An auto-repeat is not an edge, and the grid reads it on its own path.
    #[test]
    fn a_repeat_is_not_a_press() {
        let mut input = Input::default();
        input.key(KeyCode::KeyJ, ElementState::Pressed, false, false, None);
        input.begin_frame();
        input.key(KeyCode::KeyJ, ElementState::Pressed, true, false, None);
        assert!(!input.is_key_pressed(KeyCode::KeyJ));
        assert_eq!(
            input.repeated_keys().collect::<Vec<_>>(),
            vec![KeyCode::KeyJ]
        );
        assert!(input.is_key_down(KeyCode::KeyJ));
    }

    /// A key that was already down when the window gained the focus starts no
    /// hold, and neither does the auto-repeat that follows it.
    #[test]
    fn a_replayed_press_starts_no_hold() {
        let mut input = Input::default();
        // X replays the key the window manager holds as a synthetic press.
        input.key(KeyCode::KeyL, ElementState::Pressed, false, true, None);
        assert!(!input.is_key_down(KeyCode::KeyL));
        assert!(!input.is_key_pressed(KeyCode::KeyL));
        input.begin_frame();
        // The first auto-repeat of that key carries no repeat flag.
        input.key(KeyCode::KeyL, ElementState::Pressed, false, false, None);
        assert!(!input.is_key_down(KeyCode::KeyL));
        assert!(!input.is_key_pressed(KeyCode::KeyL));
        input.begin_frame();
        input.key(KeyCode::KeyL, ElementState::Pressed, true, false, None);
        assert!(!input.is_key_down(KeyCode::KeyL));
        // The release hands the key back, so the next press counts.
        input.key(KeyCode::KeyL, ElementState::Released, false, false, None);
        input.key(KeyCode::KeyL, ElementState::Pressed, false, false, None);
        assert!(input.is_key_down(KeyCode::KeyL));
        assert!(input.is_key_pressed(KeyCode::KeyL));
    }

    /// A lost focus drops every hold.
    #[test]
    fn a_lost_focus_drops_the_holds() {
        let mut input = Input::default();
        input.key(KeyCode::KeyF, ElementState::Pressed, false, false, None);
        input.button(MouseButton::Left, ElementState::Pressed);
        input.forget_held();
        assert!(!input.is_key_down(KeyCode::KeyF));
        assert!(!input.is_button_down(MouseButton::Left));
    }

    /// The raw travel accumulates, and the wheel counts notches.
    #[test]
    fn the_travel_and_the_wheel_accumulate() {
        let mut input = Input::default();
        input.cursor(Vec2::new(10.0, 10.0));
        input.motion(Vec2::new(3.0, -2.0));
        input.motion(Vec2::new(1.0, 1.0));
        assert_eq!(input.cursor_position(), Vec2::new(10.0, 10.0));
        assert_eq!(input.pointer_travel(), Vec2::new(4.0, -1.0));
        input.wheel(MouseScrollDelta::LineDelta(0.0, 1.0));
        input.wheel(MouseScrollDelta::PixelDelta(
            winit::dpi::PhysicalPosition::new(0.0, 200.0),
        ));
        assert!((input.wheel_move() - 3.0).abs() < 1e-6);
        input.begin_frame();
        assert_eq!(input.pointer_travel(), Vec2::ZERO);
        assert_eq!(input.wheel_move(), 0.0);
        assert_eq!(input.cursor_position(), Vec2::new(10.0, 10.0));
    }

    /// Hover travel before a capture press must not replay as the first drag
    /// delta, while travel after the press still counts.
    #[test]
    fn a_capture_press_discards_hover_travel() {
        let mut input = Input::default();
        input.cursor(Vec2::new(10.0, 10.0));
        input.motion(Vec2::new(80.0, -40.0));
        input.button(MouseButton::Left, ElementState::Pressed);
        assert_eq!(input.pointer_travel(), Vec2::ZERO);
        input.capture(true);
        input.motion(Vec2::new(3.0, 2.0));
        assert_eq!(input.cursor_position(), Vec2::new(13.0, 12.0));
        assert_eq!(input.pointer_travel(), Vec2::new(3.0, 2.0));
        input.button(MouseButton::Right, ElementState::Pressed);
        assert_eq!(
            input.pointer_travel(),
            Vec2::new(3.0, 2.0),
            "a press during a capture leaves the drag delta alone"
        );

        let mut keyed = Input::default();
        keyed.motion(Vec2::new(50.0, 0.0));
        keyed.key(KeyCode::KeyF, ElementState::Pressed, false, false, None);
        assert_eq!(keyed.pointer_travel(), Vec2::ZERO);
        keyed.motion(Vec2::new(1.0, 1.0));
        assert_eq!(keyed.pointer_travel(), Vec2::new(1.0, 1.0));
    }

    /// A capture turns the raw travel into the pointer's motion, and the
    /// platform position stops counting.
    #[test]
    fn a_captured_pointer_follows_the_travel() {
        let mut input = Input::default();
        input.cursor(Vec2::new(100.0, 100.0));
        input.capture(true);
        input.motion(Vec2::new(20.0, -5.0));
        assert_eq!(input.cursor_position(), Vec2::new(120.0, 95.0));
        // The grab keeps the real pointer in place, so a platform report must
        // not drag the virtual pointer back.
        input.cursor(Vec2::new(100.0, 100.0));
        assert_eq!(input.cursor_position(), Vec2::new(120.0, 95.0));
        // A warp is the truth even while the drag runs.
        input.set_cursor(Vec2::new(7.0, 8.0));
        assert_eq!(input.cursor_position(), Vec2::new(7.0, 8.0));
        // The release hands the pointer back to the platform.
        input.capture(false);
        input.cursor(Vec2::new(10.0, 20.0));
        assert_eq!(input.cursor_position(), Vec2::new(10.0, 20.0));
        input.motion(Vec2::new(1.0, 1.0));
        assert_eq!(input.cursor_position(), Vec2::new(10.0, 20.0));
        assert_eq!(
            input.pointer_travel(),
            Vec2::new(21.0, -4.0),
            "every event counts"
        );
    }

    /// A typed character keeps the key that produced it, for the zoom keys.
    #[test]
    fn a_typed_character_carries_its_key() {
        let mut input = Input::default();
        input.key(
            KeyCode::Equal,
            ElementState::Pressed,
            false,
            false,
            Some('+'),
        );
        assert_eq!(
            input.typed(),
            &[TypedChar {
                key: KeyCode::Equal,
                text: '+'
            }]
        );
    }
}
