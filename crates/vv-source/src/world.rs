//! The low-zoom world backdrop: Natural Earth 1:110m land, borders and
//! optional country names, plus a locator box around the open archive.
//!
//! The Nix build packs the public-domain Natural Earth layers into a compact
//! binary and bakes its store path in through `VV_WORLD_DATA`; a direct build
//! can set the same variable at compile time. The backdrop paints below the
//! archive's styled geometry and fades out before the archive's detailed tiles
//! need the whole window.

use std::sync::LazyLock;

use derive_more::{Display, Error, From};
use kurbo::{Affine, BezPath, Cap, Join};
use vv_core::draw::Color;

use crate::{
    map::{MAX_LAT, WORLD as WORLD_SIDE, lat_to_world0, lon_to_world0},
    map_label::{self, Anchor, Label, TextCase},
    scene::{FillRule, Paint, Primitive},
    style::{apply_opacity, push_expanded_stroke},
};

/// The compile-time path to the packed Natural Earth blob.
const WORLD_DATA: Option<&str> = option_env!("VV_WORLD_DATA");

/// The runtime switch for the whole world backdrop.
const WORLD_ENV: &str = "VV_MAP_WORLD";

/// Whether the world backdrop, locator box and labels are on by default.
const WORLD_DEFAULT: bool = true;

/// The runtime switch for the optional country names.
const WORLD_LABELS_ENV: &str = "VV_MAP_WORLD_LABELS";

/// The default for country names. Change this one constant to make the
/// backdrop labels the default.
const WORLD_LABELS_DEFAULT: bool = false;

/// The zoom where the world backdrop is gone.
const WORLD_MAX_ZOOM: f64 = 8.5;

/// The zoom distance over which the backdrop fades out.
const WORLD_FADE_SPAN: f64 = 1.0;

/// The smallest locator box, in screen pixels.
const MARKER_MIN_PX: f64 = 9.0;

/// The marker outline width, in screen pixels.
const MARKER_STROKE_PX: f64 = 1.5;

/// The coastline outline width, in screen pixels.
const COAST_STROKE_PX: f64 = 0.9;

/// The country border width, in screen pixels.
const BORDER_STROKE_PX: f64 = 0.8;

/// The packed blob magic.
const MAGIC: &[u8; 8] = b"VVWORLD1";

/// Why the packed world data could not be read.
#[derive(Debug, Display, Error, From)]
enum WorldError {
    /// The data file could not be read.
    #[display("failed to read world data")]
    Io(#[from] std::io::Error),
    /// The packed blob is malformed.
    #[display("{_0}")]
    Format(#[from] FormatError),
}

/// A malformed packed world field.
#[derive(Debug, Display, Error)]
#[display("malformed world data: {_0}")]
struct FormatError(#[error(ignore)] &'static str);

struct World {
    land: BezPath,
    coast: BezPath,
    borders: BezPath,
    labels: Vec<WorldLabel>,
}

struct WorldLabel {
    text: String,
    anchor: (f64, f64),
    min_label: f64,
    max_label: f64,
    rank: u8,
}

struct Palette {
    land: Color,
    coast: Color,
    border: Color,
    label: Color,
    label_halo: Color,
    marker: Color,
    marker_fill: Color,
}

impl Palette {
    fn for_background(background: Color) -> Self {
        let luminance = (0.2126 * f64::from(background.r)
            + 0.7152 * f64::from(background.g)
            + 0.0722 * f64::from(background.b))
            / 255.0;
        if luminance < 0.45 {
            Self {
                land: Color::from_hex("#0b3035"),
                coast: Color::new(0x66, 0x82, 0x7c, 190),
                border: Color::new(0x7b, 0x8e, 0x87, 200),
                label: Color::from_hex("#d1b897"),
                label_halo: Color::from_hex("#062329"),
                marker: Color::from_hex("#e9a15a"),
                marker_fill: Color::new(0xe9, 0xa1, 0x5a, 42),
            }
        } else {
            Self {
                land: Color::from_hex("#e6e1d6"),
                coast: Color::new(0x9d, 0x96, 0x88, 180),
                border: Color::new(0xa6, 0x9e, 0x90, 190),
                label: Color::new(0x4f, 0x49, 0x3f, 235),
                label_halo: Color::new(0xf2, 0xef, 0xe9, 235),
                marker: Color::from_hex("#c46622"),
                marker_fill: Color::new(0xc4, 0x66, 0x22, 38),
            }
        }
    }
}

/// The packed world, parsed once from the store path baked into the build.
static WORLD: LazyLock<Option<World>> = LazyLock::new(|| {
    let path = WORLD_DATA?;
    match std::fs::read(path)
        .map_err(WorldError::from)
        .and_then(|bytes| World::parse(&bytes))
    {
        Ok(world) => Some(world),
        Err(err) => {
            tracing::warn!(path, err = %err, "world data");
            None
        }
    }
});

/// Whether the world backdrop machinery is enabled.
static WORLD_ENABLED: LazyLock<bool> =
    LazyLock::new(|| parse_world_enabled(std::env::var(WORLD_ENV).ok().as_deref()));

/// Whether the optional country labels are enabled.
static WORLD_LABELS: LazyLock<bool> =
    LazyLock::new(|| parse_world_labels(std::env::var(WORLD_LABELS_ENV).ok().as_deref()));

pub(crate) fn enabled() -> bool {
    *WORLD_ENABLED
}

pub(crate) fn labels_enabled(bounds: (f64, f64, f64, f64)) -> bool {
    *WORLD_ENABLED && *WORLD_LABELS && !covers_world(bounds)
}

fn parse_world_enabled(value: Option<&str>) -> bool {
    match value {
        Some("0") => false,
        Some("1") => true,
        _ => WORLD_DEFAULT,
    }
}

fn parse_world_labels(value: Option<&str>) -> bool {
    match value {
        Some("0") => false,
        Some("1") => true,
        _ => WORLD_LABELS_DEFAULT,
    }
}

/// The opacity of the backdrop at `zoom`, ramping to zero before the archive's
/// detailed geometry takes over.
fn opacity(zoom: f64) -> f64 {
    if !zoom.is_finite() {
        return 0.0;
    }
    ((WORLD_MAX_ZOOM - zoom) / WORLD_FADE_SPAN).clamp(0.0, 1.0)
}

/// Whether the open archive already covers the whole Web-Mercator world, in
/// which case a world backdrop adds no orientation.
fn covers_world(bounds: (f64, f64, f64, f64)) -> bool {
    let width = (bounds.2 - bounds.0).max(0.0);
    let height = (bounds.3 - bounds.1).max(0.0);
    width >= WORLD_SIDE * 0.99 && height >= WORLD_SIDE * 0.99
}

fn read_varint(bytes: &[u8], cursor: &mut usize) -> Result<u64, WorldError> {
    let mut value = 0_u64;
    let mut shift = 0_u32;
    loop {
        let Some(&byte) = bytes.get(*cursor) else {
            return Err(WorldError::Format(FormatError("truncated varint")));
        };
        *cursor += 1;
        if shift > 63 || (shift == 63 && byte > 1) {
            return Err(WorldError::Format(FormatError("varint overflow")));
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
}

fn read_signed(bytes: &[u8], cursor: &mut usize) -> Result<i64, WorldError> {
    let raw = read_varint(bytes, cursor)?;
    Ok(((raw >> 1) as i64) ^ -((raw & 1) as i64))
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, WorldError> {
    let end = cursor
        .checked_add(4)
        .ok_or(WorldError::Format(FormatError("truncated header")))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or(WorldError::Format(FormatError("truncated header")))?;
    *cursor = end;
    let mut raw = [0_u8; 4];
    raw.copy_from_slice(slice);
    Ok(u32::from_le_bytes(raw))
}

impl World {
    fn parse(bytes: &[u8]) -> Result<Self, WorldError> {
        if bytes.get(..MAGIC.len()) != Some(MAGIC.as_slice()) {
            return Err(WorldError::Format(FormatError("bad magic")));
        }
        let mut cursor = MAGIC.len();
        let land_count = read_u32(bytes, &mut cursor)?;
        let border_count = read_u32(bytes, &mut cursor)?;
        let country_count = read_u32(bytes, &mut cursor)?;
        if land_count > 1_000_000 || border_count > 1_000_000 || country_count > 1_000_000 {
            return Err(WorldError::Format(FormatError("too many entries")));
        }
        let mut land = BezPath::new();
        let mut coast = BezPath::new();
        for _ in 0..land_count {
            read_ring(bytes, &mut cursor, &mut land, &mut coast)?;
        }
        let mut borders = BezPath::new();
        for _ in 0..border_count {
            read_line(bytes, &mut cursor, &mut borders)?;
        }
        let mut labels = Vec::new();
        for _ in 0..country_count {
            let len = usize::try_from(read_varint(bytes, &mut cursor)?)
                .map_err(|_| WorldError::Format(FormatError("country name too long")))?;
            if len > 1024 {
                return Err(WorldError::Format(FormatError("country name too long")));
            }
            let end = cursor
                .checked_add(len)
                .ok_or(WorldError::Format(FormatError("truncated country name")))?;
            let raw = bytes
                .get(cursor..end)
                .ok_or(WorldError::Format(FormatError("truncated country name")))?;
            cursor = end;
            let text = std::str::from_utf8(raw)
                .map_err(|_| WorldError::Format(FormatError("country name is not UTF-8")))?
                .to_owned();
            let lon = read_signed(bytes, &mut cursor)?;
            let lat = read_signed(bytes, &mut cursor)?;
            let min_label = read_varint(bytes, &mut cursor)?;
            let max_label = read_varint(bytes, &mut cursor)?;
            let rank = u8::try_from(read_varint(bytes, &mut cursor)?)
                .map_err(|_| WorldError::Format(FormatError("label rank overflow")))?;
            labels.push(WorldLabel {
                text,
                anchor: project(lon, lat)?,
                min_label: min_label as f64 / 10.0,
                max_label: max_label as f64 / 10.0,
                rank,
            });
        }
        if cursor != bytes.len() {
            return Err(WorldError::Format(FormatError("trailing bytes")));
        }
        Ok(Self {
            land,
            coast,
            borders,
            labels,
        })
    }
}

fn project(lon_milli: i64, lat_milli: i64) -> Result<(f64, f64), WorldError> {
    if !(-180_000..=180_000).contains(&lon_milli) || !(-90_000..=90_000).contains(&lat_milli) {
        return Err(WorldError::Format(FormatError("coordinate out of range")));
    }
    let lon = lon_milli as f64 / 1000.0;
    let lat = (lat_milli as f64 / 1000.0).clamp(-MAX_LAT, MAX_LAT);
    Ok((lon_to_world0(lon), lat_to_world0(lat)))
}

type RawPoint = (i64, i64, f64, f64);

fn read_points(bytes: &[u8], cursor: &mut usize) -> Result<Vec<RawPoint>, WorldError> {
    let count = usize::try_from(read_varint(bytes, cursor)?)
        .map_err(|_| WorldError::Format(FormatError("path too long")))?;
    if count == 0 || count > 1_000_000 {
        return Err(WorldError::Format(FormatError("bad path length")));
    }
    let mut points = Vec::with_capacity(count);
    let mut lon = 0_i64;
    let mut lat = 0_i64;
    for _ in 0..count {
        lon = lon
            .checked_add(read_signed(bytes, cursor)?)
            .ok_or(WorldError::Format(FormatError("coordinate overflow")))?;
        lat = lat
            .checked_add(read_signed(bytes, cursor)?)
            .ok_or(WorldError::Format(FormatError("coordinate overflow")))?;
        let (x, y) = project(lon, lat)?;
        points.push((lon, lat, x, y));
    }
    Ok(points)
}

fn boundary_edge(lon1: i64, lat1: i64, lon2: i64, lat2: i64) -> bool {
    (lon1.abs() == 180_000 && lon2.abs() == 180_000)
        || (lat1.abs() == 90_000 && lat2.abs() == 90_000)
}

fn read_ring(
    bytes: &[u8],
    cursor: &mut usize,
    land: &mut BezPath,
    coast: &mut BezPath,
) -> Result<(), WorldError> {
    let points = read_points(bytes, cursor)?;
    if points.len() < 3 {
        return Err(WorldError::Format(FormatError("bad ring length")));
    }
    let (_, _, x, y) = points[0];
    land.move_to((x, y));
    for &(_, _, x, y) in &points[1..] {
        land.line_to((x, y));
    }
    land.close_path();

    let count = points.len();
    let cut = (0..count).any(|index| {
        let (lon1, lat1, ..) = points[index];
        let (lon2, lat2, ..) = points[(index + 1) % count];
        boundary_edge(lon1, lat1, lon2, lat2)
    });
    if cut {
        let mut open = false;
        for index in 0..count {
            let (lon1, lat1, x1, y1) = points[index];
            let (lon2, lat2, x2, y2) = points[(index + 1) % count];
            if boundary_edge(lon1, lat1, lon2, lat2) {
                open = false;
                continue;
            }
            if !open {
                coast.move_to((x1, y1));
                open = true;
            }
            coast.line_to((x2, y2));
        }
    } else {
        coast.move_to((x, y));
        for &(_, _, x, y) in &points[1..] {
            coast.line_to((x, y));
        }
        coast.close_path();
    }
    Ok(())
}

fn read_line(bytes: &[u8], cursor: &mut usize, borders: &mut BezPath) -> Result<(), WorldError> {
    let points = read_points(bytes, cursor)?;
    if points.len() < 2 {
        return Err(WorldError::Format(FormatError("bad border length")));
    }
    let (_, _, x, y) = points[0];
    borders.move_to((x, y));
    for &(_, _, x, y) in &points[1..] {
        borders.line_to((x, y));
    }
    Ok(())
}

fn local_primitive(primitive: &Primitive, origin: (f64, f64)) -> Primitive {
    crate::map::local_primitive(primitive, origin)
}

/// The world land, coastline and country borders at `zoom`, already rebased
/// into `origin`-local coordinates. Empty when the archive covers the world, no
/// packed data is available, or the zoom is past the fade out.
pub(crate) fn backdrop(
    bounds: (f64, f64, f64, f64),
    zoom: f64,
    origin: (f64, f64),
    background: Color,
) -> Vec<Primitive> {
    if !enabled() {
        return Vec::new();
    }
    let opacity = opacity(zoom);
    if opacity <= 0.0 || covers_world(bounds) {
        return Vec::new();
    }
    let Some(world) = &*WORLD else {
        return Vec::new();
    };
    let scale = 2_f64.powf(zoom + 1.0);
    if !(scale.is_finite() && scale > 0.0) {
        return Vec::new();
    }
    let palette = Palette::for_background(background);
    let fade = |color: Color| apply_opacity(color, opacity);
    let mut out = Vec::new();
    let land = Primitive::Path {
        path: world.land.clone(),
        transform: Affine::IDENTITY,
        fill: Some(Paint::Solid(fade(palette.land))),
        fill_rule: FillRule::EvenOdd,
        stroke: None,
    };
    out.push(local_primitive(&land, origin));
    let mut coast = Vec::new();
    push_expanded_stroke(
        &world.coast,
        &kurbo::Stroke::new(COAST_STROKE_PX / scale)
            .with_caps(Cap::Round)
            .with_join(Join::Round),
        fade(palette.coast),
        scale,
        &mut coast,
    );
    for primitive in coast {
        out.push(local_primitive(&primitive, origin));
    }
    let mut borders = Vec::new();
    if !world.borders.is_empty() {
        push_expanded_stroke(
            &world.borders,
            &kurbo::Stroke::new(BORDER_STROKE_PX / scale)
                .with_caps(Cap::Round)
                .with_join(Join::Round),
            fade(palette.border),
            scale,
            &mut borders,
        );
    }
    for primitive in borders {
        out.push(local_primitive(&primitive, origin));
    }
    out
}

/// The highlighted locator box around the open archive, rebased into
/// `origin`-local coordinates. It appears only while the world backdrop is
/// visible and never when the archive already spans the world.
pub(crate) fn marker(
    bounds: (f64, f64, f64, f64),
    zoom: f64,
    origin: (f64, f64),
    background: Color,
) -> Vec<Primitive> {
    if !enabled() {
        return Vec::new();
    }
    let opacity = opacity(zoom);
    if opacity <= 0.0 || covers_world(bounds) {
        return Vec::new();
    }
    let scale = 2_f64.powf(zoom + 1.0);
    if !(scale.is_finite() && scale > 0.0) {
        return Vec::new();
    }
    let palette = Palette::for_background(background);
    let fade = |color: Color| apply_opacity(color, opacity);
    let center_x = f64::midpoint(bounds.0, bounds.2);
    let center_y = f64::midpoint(bounds.1, bounds.3);
    let min_span = MARKER_MIN_PX / scale;
    let width = (bounds.2 - bounds.0).max(min_span);
    let height = (bounds.3 - bounds.1).max(min_span);
    let rect = kurbo::Rect::new(
        center_x - width / 2.0,
        center_y - height / 2.0,
        center_x + width / 2.0,
        center_y + height / 2.0,
    );
    let mut path = BezPath::new();
    path.move_to((rect.x0, rect.y0));
    path.line_to((rect.x1, rect.y0));
    path.line_to((rect.x1, rect.y1));
    path.line_to((rect.x0, rect.y1));
    path.close_path();
    let fill = Primitive::Path {
        path: path.clone(),
        transform: Affine::IDENTITY,
        fill: Some(Paint::Solid(fade(palette.marker_fill))),
        fill_rule: FillRule::NonZero,
        stroke: None,
    };
    let mut out = vec![local_primitive(&fill, origin)];
    let mut outline = Vec::new();
    push_expanded_stroke(
        &path,
        &kurbo::Stroke::new(MARKER_STROKE_PX / scale)
            .with_caps(Cap::Round)
            .with_join(Join::Round),
        fade(palette.marker),
        scale,
        &mut outline,
    );
    for primitive in outline {
        out.push(local_primitive(&primitive, origin));
    }
    out
}

/// The optional coarse country names at `zoom`.
pub(crate) fn labels(
    bounds: (f64, f64, f64, f64),
    zoom: f64,
    background: Color,
    pixel_ratio: f64,
) -> Vec<Label> {
    if !labels_enabled(bounds) {
        return Vec::new();
    }
    let Some(world) = &*WORLD else {
        return Vec::new();
    };
    build_labels(world, zoom, background, pixel_ratio)
}

fn build_labels(world: &World, zoom: f64, background: Color, pixel_ratio: f64) -> Vec<Label> {
    let opacity = opacity(zoom);
    if opacity <= 0.0 {
        return Vec::new();
    }
    let pixel_ratio = if pixel_ratio.is_finite() && pixel_ratio > 0.0 {
        pixel_ratio
    } else {
        1.0
    };
    let Some(font) = map_label::resolve_font_stack(&[]) else {
        return Vec::new();
    };
    let palette = Palette::for_background(background);
    let fade = |color: Color| apply_opacity(color, opacity);
    let mut out = Vec::new();
    for country in &world.labels {
        if zoom < country.min_label || zoom > country.max_label {
            continue;
        }
        let size_px = label_size(country.rank) * pixel_ratio;
        let Some(layout) = map_label::layout_text(
            &font,
            &country.text,
            size_px,
            10.0,
            1.2,
            0.0,
            Anchor::Center,
            TextCase::None,
        ) else {
            continue;
        };
        out.push(Label {
            layer_order: -1.0,
            sort_key: f64::from(country.rank),
            anchor: country.anchor,
            angle: 0.0,
            follow_line: false,
            glyphs: layout.glyphs,
            size: layout.size,
            font: std::sync::Arc::clone(&font.bytes),
            face: font.face,
            bounds: layout.bounds,
            offset: (0.0, 0.0),
            color: fade(palette.label),
            halo: Some(fade(palette.label_halo)),
            halo_width_px: (1.2 * pixel_ratio) as f32,
            padding_px: 2.0 * pixel_ratio,
            text: country.text.clone(),
        });
    }
    out
}

fn label_size(rank: u8) -> f64 {
    match rank {
        0..=2 => 12.0,
        3 => 11.0,
        4 => 10.0,
        5 => 9.5,
        6 => 9.0,
        _ => 8.5,
    }
}

/// Whether a built-in label face is available; tests use this instead of
/// asserting glyph pixels where the sandbox resolves no face.
#[cfg(test)]
fn has_label_face() -> bool {
    map_label::resolve_font_stack(&[]).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(out: &mut Vec<u8>, mut value: u64) {
        while value >= 0x80 {
            out.push((value as u8 & 0x7f) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }

    fn signed(out: &mut Vec<u8>, value: i64) {
        varint(out, ((value << 1) ^ (value >> 63)) as u64);
    }

    fn sample() -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(1_u32.to_le_bytes());
        out.extend(1_u32.to_le_bytes());
        out.extend(1_u32.to_le_bytes());
        varint(&mut out, 3);
        for value in [-10_000, -10_000, 20_000, 10_000, -10_000, 10_000] {
            signed(&mut out, value);
        }
        varint(&mut out, 2);
        for value in [-10_000, -10_000, 20_000, 10_000] {
            signed(&mut out, value);
        }
        let name = "Testland".as_bytes();
        varint(&mut out, name.len() as u64);
        out.extend_from_slice(name);
        signed(&mut out, -5_000);
        signed(&mut out, 5_000);
        varint(&mut out, 17);
        varint(&mut out, 57);
        varint(&mut out, 2);
        out
    }

    #[test]
    fn missing_labels_default_off_and_the_switch_overrides_it() {
        assert_eq!(parse_world_labels(None), WORLD_LABELS_DEFAULT);
        assert!(!parse_world_labels(Some("0")));
        assert!(parse_world_labels(Some("1")));
    }

    #[test]
    fn the_world_backdrop_defaults_on_and_the_switch_turns_it_off() {
        assert_eq!(parse_world_enabled(None), WORLD_DEFAULT);
        assert!(parse_world_enabled(Some("1")));
        assert!(!parse_world_enabled(Some("0")));
        assert_eq!(parse_world_enabled(Some("nonsense")), WORLD_DEFAULT);
    }

    #[test]
    fn the_packed_world_parses_into_world_paths_and_labels() {
        let world = World::parse(&sample()).expect("sample parses");
        assert!(!world.land.is_empty());
        assert!(!world.coast.is_empty());
        assert!(!world.borders.is_empty());
        assert_eq!(world.labels.len(), 1);
        assert_eq!(world.labels[0].text, "Testland");
        assert_eq!(
            world.labels[0].anchor,
            (lon_to_world0(-5.0), lat_to_world0(5.0))
        );
        assert_eq!(world.labels[0].min_label, 1.7);
        assert_eq!(world.labels[0].max_label, 5.7);
        assert_eq!(world.labels[0].rank, 2);
    }

    #[test]
    fn malformed_world_data_is_rejected() {
        let mut cursor = 0;
        let overflow: Vec<u8> = [0x80; 9].into_iter().chain([0x02]).collect();
        assert!(read_varint(&overflow, &mut cursor).is_err());
        let mut trailing = sample();
        trailing.push(0);
        assert!(World::parse(&trailing).is_err());
        let truncated = &sample()[..sample().len() - 1];
        assert!(World::parse(truncated).is_err());
    }

    #[test]
    fn boundary_edges_are_not_coastline() {
        assert!(boundary_edge(180_000, -84_000, 180_000, -90_000));
        assert!(boundary_edge(180_000, -90_000, -180_000, -90_000));
        assert!(!boundary_edge(1_000, 0, 2_000, 0));
    }

    #[test]
    fn zoom_ramps_the_backdrop_out_and_keeps_it_off_world_arches() {
        assert_eq!(opacity(0.0), 1.0);
        assert_eq!(opacity(WORLD_MAX_ZOOM), 0.0);
        assert_eq!(opacity(WORLD_MAX_ZOOM + 1.0), 0.0);
        assert!(opacity(WORLD_MAX_ZOOM - WORLD_FADE_SPAN / 2.0) > 0.0);
        assert!(opacity(WORLD_MAX_ZOOM - WORLD_FADE_SPAN / 2.0) < 1.0);
        assert!(covers_world((0.0, 0.0, WORLD_SIDE, WORLD_SIDE)));
        assert!(!covers_world((10.0, 10.0, 20.0, 20.0)));
    }

    #[test]
    fn the_backdrop_and_marker_emit_local_primitives_at_low_zoom() {
        let Some(world) = &*WORLD else {
            eprintln!("no packed world data, so the backdrop paint is skipped");
            return;
        };
        let bounds = (10.0, 10.0, 20.0, 20.0);
        let background = Color::from_hex("#f2efe9");
        let backdrop_list = backdrop(bounds, 0.0, (128.0, 128.0), background);
        assert!(backdrop_list.len() >= 3, "land, coast and borders emit");
        assert!(backdrop_list.iter().any(|primitive| matches!(
            primitive,
            Primitive::Path {
                fill: Some(Paint::Solid(_)),
                ..
            }
        )));
        let marker_list = marker(bounds, 0.0, (128.0, 128.0), background);
        assert_eq!(marker_list.len(), 2);
        assert_eq!(
            backdrop(bounds, WORLD_MAX_ZOOM + 1.0, (0.0, 0.0), background).len(),
            0
        );
        assert_eq!(
            backdrop(
                (0.0, 0.0, WORLD_SIDE, WORLD_SIDE),
                0.0,
                (0.0, 0.0),
                background
            )
            .len(),
            0
        );
        assert_eq!(
            marker(
                (0.0, 0.0, WORLD_SIDE, WORLD_SIDE),
                0.0,
                (0.0, 0.0),
                background
            )
            .len(),
            0
        );
        assert!(!world.labels.is_empty());
        assert!(world.labels.iter().all(|label| label.min_label > 0.0));
    }

    #[test]
    fn the_optional_labels_follow_the_label_zoom_and_use_the_halo() {
        if !has_label_face() {
            eprintln!("no face resolves, so the world label layout is skipped");
            return;
        }
        let world = World::parse(&sample()).expect("sample parses");
        assert!(
            build_labels(&world, 0.0, Color::from_hex("#f2efe9"), 1.0).is_empty(),
            "before MIN_LABEL no country name lands"
        );
        let background = Color::from_hex("#f2efe9");
        let labels = build_labels(&world, 3.0, background, 1.0);
        assert!(!labels.is_empty());
        assert!(labels.iter().all(|label| label.layer_order < 0.0));
        assert!(labels.iter().all(|label| label.halo.is_some()));
        assert_eq!(labels[0].text, "Testland");
        assert_eq!(labels[0].sort_key, 2.0);
        let sanitized = build_labels(&world, 3.0, background, f64::NAN);
        assert_eq!(sanitized.len(), labels.len());
        assert_eq!(sanitized[0].size, labels[0].size);
        assert!(sanitized[0].halo_width_px > 0.0);
    }
}
