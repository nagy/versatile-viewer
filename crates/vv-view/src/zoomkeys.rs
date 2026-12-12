//! The physical key behind a typed `+` or `-`.
//!
//! The image zoom needs the held state of the `+` and `-` keys, and a US layout
//! puts them on the `=` and `-` keycodes that [`winit::keyboard::KeyCode`]
//! names.
//! A typed character names the key by what it produces but carries no keycode,
//! so [`TypedKeys`] learns the keycode instead: the press that went down in the
//! same frame as a typed `+` is the `+` key, and the code polls it with
//! `is_key_down` from then on.
//!
//! A time window cannot do this job: the X server auto-repeats only the key that
//! went down last, so a held `+` stops repeating as soon as another key goes
//! down, and a deadline that waits for the next repeat lapses while the `+` key
//! still is down.

use winit::keyboard::KeyCode;

/// The physical keycode that a typed `+` or `-` belongs to, learned from the
/// keyboard event that carried the character.
#[derive(Debug, Clone, Copy, Default)]
pub struct TypedKeys {
    zoom_in: Option<KeyCode>,
    zoom_out: Option<KeyCode>,
}

impl TypedKeys {
    /// Record a typed `+`, with the key that went down this frame, if one did.
    ///
    /// The first frame that pairs a typed `+` with a key press teaches the
    /// `+` keycode, and later frames keep it.
    pub fn typed_zoom_in(&mut self, key: Option<KeyCode>) {
        if self.zoom_in.is_none() {
            self.zoom_in = key;
        }
    }

    /// Record a typed `-`, with the key that went down this frame, if one did.
    pub fn typed_zoom_out(&mut self, key: Option<KeyCode>) {
        if self.zoom_out.is_none() {
            self.zoom_out = key;
        }
    }

    /// The keycode learned for `+`, if any.
    #[must_use]
    pub fn zoom_in_key(&self) -> Option<KeyCode> {
        self.zoom_in
    }

    /// The keycode learned for `-`, if any.
    #[must_use]
    pub fn zoom_out_key(&self) -> Option<KeyCode> {
        self.zoom_out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_character_learns_its_key() {
        let mut keys = TypedKeys::default();
        keys.typed_zoom_in(Some(KeyCode::KeyV));
        assert_eq!(keys.zoom_in_key(), Some(KeyCode::KeyV));
    }

    #[test]
    fn the_directions_learn_independently() {
        let mut keys = TypedKeys::default();
        keys.typed_zoom_in(Some(KeyCode::KeyV));
        assert_eq!(keys.zoom_out_key(), None);
        keys.typed_zoom_out(Some(KeyCode::KeyW));
        assert_eq!(keys.zoom_in_key(), Some(KeyCode::KeyV));
        assert_eq!(keys.zoom_out_key(), Some(KeyCode::KeyW));
    }

    #[test]
    fn a_learned_key_stays() {
        let mut keys = TypedKeys::default();
        keys.typed_zoom_in(Some(KeyCode::KeyV));
        // An auto-repeat delivers characters without a press event.
        keys.typed_zoom_in(None);
        assert_eq!(keys.zoom_in_key(), Some(KeyCode::KeyV));
    }

    #[test]
    fn nothing_is_learned_without_a_press() {
        let mut keys = TypedKeys::default();
        keys.typed_zoom_in(None);
        keys.typed_zoom_out(None);
        assert_eq!(keys.zoom_in_key(), None);
        assert_eq!(keys.zoom_out_key(), None);
    }
}
