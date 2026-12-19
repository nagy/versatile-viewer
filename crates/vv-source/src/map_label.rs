//! Font resolution and text layout for the vector map.
//!
//! Labels take the host's fonts through the same `fontdb` database an SVG parse
//! reads, so the map stays offline and carries no font files. One style text-font
//! stack is resolved once, and a missing Noto Sans warns once on stderr with an
//! install hint before falling back to the host sans-serif.

use std::{
    collections::HashMap,
    sync::{
        Arc, LazyLock, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

use fontdb::{Family, Query, Style as FontStyle, Weight};
use skrifa::{
    FontRef, MetadataProvider as _,
    instance::{LocationRef, Size},
};

use crate::{draw::Color, scene::PlacedGlyph};

/// One resolved font face used by map labels.
#[derive(Debug, Clone)]
pub(crate) struct MapFont {
    pub bytes: Arc<[u8]>,
    pub face: u32,
}

/// Where a label block sits relative to its anchor point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Anchor {
    Center,
    Left,
    Right,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Anchor {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "center" => Self::Center,
            "left" => Self::Left,
            "right" => Self::Right,
            "top" => Self::Top,
            "bottom" => Self::Bottom,
            "top-left" => Self::TopLeft,
            "top-right" => Self::TopRight,
            "bottom-left" => Self::BottomLeft,
            "bottom-right" => Self::BottomRight,
            _ => return None,
        })
    }

    const fn horizontal(self) -> Horizontal {
        match self {
            Self::Left | Self::TopLeft | Self::BottomLeft => Horizontal::Left,
            Self::Right | Self::TopRight | Self::BottomRight => Horizontal::Right,
            Self::Center | Self::Top | Self::Bottom => Horizontal::Center,
        }
    }

    const fn vertical(self) -> Vertical {
        match self {
            Self::Top | Self::TopLeft | Self::TopRight => Vertical::Top,
            Self::Bottom | Self::BottomLeft | Self::BottomRight => Vertical::Bottom,
            Self::Center | Self::Left | Self::Right => Vertical::Center,
        }
    }
}

enum Horizontal {
    Left,
    Center,
    Right,
}

enum Vertical {
    Top,
    Center,
    Bottom,
}

/// How the style transforms label text before layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextCase {
    None,
    Upper,
    Lower,
}

impl TextCase {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "none" => Self::None,
            "uppercase" => Self::Upper,
            "lowercase" => Self::Lower,
            _ => return None,
        })
    }
}

/// One laid-out label in surface units, relative to its anchor.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub glyphs: Arc<[PlacedGlyph]>,
    pub size: f32,
    /// `(min_x, min_y, max_x, max_y)` in surface units.
    pub bounds: (f64, f64, f64, f64),
}

/// One styled label candidate in world-zero coordinates.
#[derive(Debug, Clone)]
pub(crate) struct Label {
    /// Later style layers and higher order values win collision placement.
    pub layer_order: f64,
    pub sort_key: f64,
    pub anchor: (f64, f64),
    /// Baseline angle in the map plane, in radians.
    pub angle: f64,
    /// Whether the baseline follows a line and turns with the map; point labels
    /// stay screen-upright.
    pub follow_line: bool,
    pub glyphs: Arc<[PlacedGlyph]>,
    pub size: f32,
    pub font: Arc<[u8]>,
    pub face: u32,
    /// Glyph box in surface units, in the label's baseline axes.
    pub bounds: (f64, f64, f64, f64),
    /// Screen-oriented offset from the anchor, in surface units.
    pub offset: (f64, f64),
    pub color: Color,
    pub halo: Option<Color>,
    pub halo_width_px: f32,
    pub padding_px: f64,
    pub text: String,
}

/// Resolve one style text-font stack against the host's font database.
pub(crate) fn resolve_font_stack(names: &[String]) -> Option<MapFont> {
    for raw in names {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (family, weight, style) = split_font_name(trimmed);
        if let Some((bytes, face)) = lookup_named(family, weight, style) {
            return Some(MapFont { bytes, face });
        }
    }
    if !names.is_empty() {
        if let Some((bytes, face)) = lookup_named("Noto Sans", Weight::NORMAL, FontStyle::Normal) {
            return Some(MapFont { bytes, face });
        }
        warn_missing_font("Noto Sans");
    }
    if let Some((bytes, face)) = crate::svg::sans_serif_face() {
        return Some(MapFont { bytes, face });
    }
    if names.is_empty() {
        warn_missing_font("Noto Sans");
    }
    None
}

/// Split "Noto Sans Bold Italic" into family, weight and style.
fn split_font_name(name: &str) -> (&str, Weight, FontStyle) {
    let mut family = name.trim();
    let mut weight = Weight::NORMAL;
    let mut style = FontStyle::Normal;
    loop {
        let lower = family.to_ascii_lowercase();
        let stripped = [
            (" italic", Some(FontStyle::Italic), None),
            (" oblique", Some(FontStyle::Oblique), None),
            (" regular", None, Some(Weight::NORMAL)),
            (" normal", None, Some(Weight::NORMAL)),
            (" book", None, Some(Weight::NORMAL)),
            (" extrabold", None, Some(Weight::EXTRA_BOLD)),
            (" extra bold", None, Some(Weight::EXTRA_BOLD)),
            (" semibold", None, Some(Weight::SEMIBOLD)),
            (" semi bold", None, Some(Weight::SEMIBOLD)),
            (" demibold", None, Some(Weight::SEMIBOLD)),
            (" demi bold", None, Some(Weight::SEMIBOLD)),
            (" medium", None, Some(Weight::MEDIUM)),
            (" light", None, Some(Weight::LIGHT)),
            (" thin", None, Some(Weight::THIN)),
            (" bold", None, Some(Weight::BOLD)),
            (" black", None, Some(Weight::BLACK)),
            (" heavy", None, Some(Weight::BLACK)),
        ]
        .into_iter()
        .find_map(|(suffix, face_style, face_weight)| {
            (lower.ends_with(suffix) && lower.len() > suffix.len()).then_some((
                suffix.len(),
                face_style,
                face_weight,
            ))
        });
        let Some((len, face_style, face_weight)) = stripped else {
            break;
        };
        if let Some(face_style) = face_style {
            style = face_style;
        }
        if let Some(face_weight) = face_weight {
            weight = face_weight;
        }
        family = family[..family.len() - len].trim_end();
    }
    (family, weight, style)
}

fn lookup_named(family: &str, weight: Weight, style: FontStyle) -> Option<(Arc<[u8]>, u32)> {
    let style_key = match style {
        FontStyle::Normal => 0,
        FontStyle::Italic => 1,
        FontStyle::Oblique => 2,
    };
    let key = (family.to_ascii_lowercase(), weight.0, style_key);
    let cache = FACES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(entry) = cache.get(&key) {
        return entry.clone();
    }
    drop(cache);
    let families = [Family::Name(family)];
    let query = Query {
        families: &families,
        weight,
        style,
        ..Query::default()
    };
    let db = crate::svg::fontdb();
    let resolved = db
        .query(&query)
        .and_then(|id| db.with_face_data(id, |data, index| (Arc::<[u8]>::from(data), index)));
    FACES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key, resolved.clone());
    resolved
}

type CachedFace = Option<(Arc<[u8]>, u32)>;
type FaceCache = Mutex<HashMap<(String, u16, u8), CachedFace>>;

static FACES: LazyLock<FaceCache> = LazyLock::new(|| Mutex::new(HashMap::new()));

static MISSING_FONT_WARNED: AtomicBool = AtomicBool::new(false);

fn warn_missing_font(font: &str) {
    if !MISSING_FONT_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            font,
            hint = "install Noto Sans (noto-fonts)",
            "map font missing"
        );
    }
}

/// Lay out one label at `size_px` screen pixels for a frame whose world scale is
/// `scale` screen pixels per map unit.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn layout_text(
    font: &MapFont,
    text: &str,
    size_px: f64,
    scale: f64,
    max_width_em: f64,
    line_height: f64,
    letter_spacing: f64,
    anchor: Anchor,
    case: TextCase,
) -> Option<Layout> {
    if !(size_px.is_finite() && size_px > 0.0 && scale.is_finite() && scale > 0.0) {
        return None;
    }
    let size_px = size_px.min(512.0);
    let text = match case {
        TextCase::None => text.to_owned(),
        TextCase::Upper => text.to_uppercase(),
        TextCase::Lower => text.to_lowercase(),
    };
    if text.trim().is_empty() {
        return None;
    }
    let font_ref = FontRef::from_index(font.bytes.as_ref(), font.face).ok()?;
    let charmap = font_ref.charmap();
    let metrics = font_ref.glyph_metrics(Size::new(1.0), LocationRef::default());
    let measure = |ch: char| -> Option<(u32, f32)> {
        let id = charmap.map(ch)?;
        let advance = metrics.advance_width(id).unwrap_or(0.0);
        Some((id.to_u32(), advance))
    };
    let mut paragraphs: Vec<Vec<(u32, f32)>> = Vec::new();
    let max_width = if max_width_em.is_finite() && max_width_em > 0.0 {
        max_width_em
    } else {
        f64::INFINITY
    };
    let letter_spacing = if letter_spacing.is_finite() {
        letter_spacing
    } else {
        0.0
    };
    let space = measure(' ')?;
    for paragraph in text.split('\n') {
        let mut line: Vec<(u32, f32)> = Vec::new();
        let width = |line: &[(u32, f32)]| -> f64 {
            line.iter()
                .map(|&(_, advance)| f64::from(advance))
                .sum::<f64>()
                + letter_spacing * (line.len().saturating_sub(1) as f64)
        };
        let mut had_word = false;
        for word in paragraph.split_whitespace() {
            let mut glyphs = Vec::new();
            for ch in word.chars() {
                glyphs.push(measure(ch)?);
            }
            let word_width = glyphs
                .iter()
                .map(|&(_, advance)| f64::from(advance))
                .sum::<f64>()
                + letter_spacing * (glyphs.len().saturating_sub(1) as f64);
            let glue = if line.is_empty() {
                0.0
            } else {
                f64::from(space.1) + letter_spacing
            };
            if !line.is_empty() && width(&line) + glue + word_width > max_width {
                paragraphs.push(std::mem::take(&mut line));
            }
            if !line.is_empty() {
                line.push(space);
            }
            line.extend(glyphs);
            had_word = true;
        }
        if had_word {
            paragraphs.push(line);
        } else {
            paragraphs.push(Vec::new());
        }
    }
    if paragraphs.is_empty() {
        return None;
    }
    let size_surface = size_px / scale;
    let line_height = if line_height.is_finite() {
        line_height.clamp(0.5, 4.0)
    } else {
        1.2
    };
    let total_h = paragraphs.len() as f64 * line_height * size_surface;
    let top = match anchor.vertical() {
        Vertical::Top => 0.0,
        Vertical::Center => -total_h / 2.0,
        Vertical::Bottom => -total_h,
    };
    let mut glyphs = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for (line_index, line) in paragraphs.iter().enumerate() {
        let advance_in_em = |line: &[(u32, f32)]| -> f64 {
            line.iter()
                .map(|&(_, advance)| f64::from(advance))
                .sum::<f64>()
                + letter_spacing * (line.len().saturating_sub(1) as f64)
        };
        let width = advance_in_em(line) * size_surface;
        let start = match anchor.horizontal() {
            Horizontal::Left => 0.0,
            Horizontal::Center => -width / 2.0,
            Horizontal::Right => -width,
        };
        min_x = min_x.min(start);
        max_x = max_x.max(start + width);
        let baseline = top + (0.8 + line_index as f64 * line_height) * size_surface;
        let mut pen = start;
        for &(id, advance) in line {
            glyphs.push(PlacedGlyph {
                id,
                x: pen as f32,
                y: baseline as f32,
            });
            pen += f64::from(advance) * size_surface + letter_spacing * size_surface;
        }
    }
    if glyphs.is_empty() {
        return None;
    }
    if !min_x.is_finite() {
        min_x = 0.0;
        max_x = 0.0;
    }
    Some(Layout {
        glyphs: Arc::from(glyphs),
        size: size_surface as f32,
        bounds: (min_x, top, max_x, top + total_h),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_wraps_and_centers_around_its_anchor() {
        let Some(font) = resolve_font_stack(&[]) else {
            eprintln!("no font resolves, so label wrapping is skipped");
            return;
        };
        let layout = layout_text(
            &font,
            "a very long label",
            12.0,
            8.0,
            4.0,
            1.2,
            0.0,
            Anchor::Center,
            TextCase::None,
        )
        .expect("the label lays out");
        assert!(!layout.glyphs.is_empty());
        assert!(layout.bounds.0 < 0.0 && layout.bounds.2 > 0.0);
        assert!(layout.bounds.1 < 0.0 && layout.bounds.3 > 0.0);
        assert!(layout.bounds.2 - layout.bounds.0 < 4.0 * 12.0 / 8.0);
    }

    #[test]
    fn font_names_split_into_a_family_and_a_weight() {
        let (family, weight, style) = split_font_name("Noto Sans Semibold Italic");
        assert_eq!(family, "Noto Sans");
        assert_eq!(weight, Weight::SEMIBOLD);
        assert_eq!(style, FontStyle::Italic);
    }
}
