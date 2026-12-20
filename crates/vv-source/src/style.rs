//! The `MapLibre` style subset the vector map draws.
//!
//! Background, fill and line layers are read as geometry, and symbol layers are
//! read for their text runs. Glyph PBFs, sprites and fill patterns stay skipped;
//! font faces come from the host through [`crate::map_label`]. The parser keeps
//! the filters and zoom expressions the `OpenMapTiles` style uses, including
//! legacy `["in", "class", ...]` filters and `{ "stops": [...] }` property
//! functions.

use derive_more::{Display, Error, From};
use kurbo::{Affine, BezPath, Cap, Join};
use serde_json::Value as Json;

use crate::{
    draw::Color,
    map_label::{self, Anchor, Label as MapLabel, MapFont, TextCase},
    mvt::{Feature, Geometry, Layer as SourceLayer, Tile, Value as SourceValue},
    scene::{FillRule, Paint, Primitive},
};

/// Why a style file could not be read.
#[derive(Debug, Display, Error, From)]
pub enum StyleError {
    /// The file failed to read.
    #[display("failed to read style file")]
    Io(#[from] std::io::Error),
    /// The JSON did not parse.
    #[display("style JSON is malformed")]
    Json(#[from] serde_json::Error),
    /// The document has no layers array.
    #[display("style has no layers array")]
    Shape,
}

/// One parsed style ready to paint tiles.
#[derive(Debug, Clone)]
pub struct Style {
    background: Option<Expr>,
    layers: Vec<Layer>,
    symbols: Vec<SymbolLayer>,
    center: Option<(f64, f64)>,
    zoom: Option<f64>,
}

/// One background, fill or line layer.
#[derive(Debug, Clone)]
struct Layer {
    source: String,
    kind: Kind,
    filter: Option<Filter>,
    min_zoom: f64,
    max_zoom: f64,
    color: Expr,
    opacity: Expr,
    outline: Option<Expr>,
    width: Expr,
    dash: Option<Expr>,
    cap: Cap,
    join: Join,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Fill,
    Line,
}

/// One symbol layer reduced to the text run its features place.
#[derive(Debug, Clone)]
struct SymbolLayer {
    source: String,
    filter: Option<Filter>,
    min_zoom: f64,
    max_zoom: f64,
    order: f64,
    text_field: Expr,
    font: Option<MapFont>,
    size: Expr,
    color: Expr,
    opacity: Expr,
    halo_color: Option<Expr>,
    halo_width: Expr,
    anchor: Expr,
    offset: Expr,
    max_width: Expr,
    line_height: Expr,
    letter_spacing: Expr,
    transform: Expr,
    placement: Expr,
    spacing: Expr,
    sort_key: Option<Expr>,
    padding: Expr,
}

impl Style {
    /// Read and parse a style document.
    ///
    /// # Errors
    ///
    /// The function errors when the file cannot be read, the JSON is malformed,
    /// or the document lacks a layers array.
    pub fn open(path: &std::path::Path) -> Result<Self, StyleError> {
        let text = std::fs::read_to_string(path)?;
        Self::parse(&text)
    }

    /// Parse a style document from text.
    ///
    /// # Errors
    ///
    /// The function errors when the JSON is malformed or lacks a layers array.
    pub fn parse(text: &str) -> Result<Self, StyleError> {
        let root: Json = serde_json::from_str(text)?;
        let layers = root
            .get("layers")
            .and_then(Json::as_array)
            .ok_or(StyleError::Shape)?;
        let center = root
            .get("center")
            .and_then(Json::as_array)
            .and_then(|pair| Some((pair.first()?.as_f64()?, pair.get(1)?.as_f64()?)));
        let zoom = root.get("zoom").and_then(Json::as_f64);
        let mut parsed = Self {
            background: None,
            layers: Vec::new(),
            symbols: Vec::new(),
            center,
            zoom,
        };
        for layer in layers {
            parsed.add_layer(layer);
        }
        Ok(parsed)
    }

    #[allow(clippy::too_many_lines)]
    fn add_layer(&mut self, layer: &Json) {
        let Some(kind_name) = layer.get("type").and_then(Json::as_str) else {
            return;
        };
        let id = layer
            .get("id")
            .and_then(Json::as_str)
            .unwrap_or("<unnamed>");
        let paint = layer.get("paint").and_then(Json::as_object);
        if kind_name == "background" {
            if self.background.is_none()
                && let Some(color) = paint.and_then(|p| p.get("background-color"))
                && let Some(expr) = Expr::parse(color)
            {
                self.background = Some(expr);
            }
            return;
        }
        if kind_name == "symbol" {
            self.add_symbol_layer(layer);
            return;
        }
        let kind = match kind_name {
            "fill" => Kind::Fill,
            "line" => Kind::Line,
            _ => return,
        };
        if paint.is_some_and(|p| p.contains_key("fill-pattern")) {
            tracing::debug!(layer = id, "style layer skipped: fill pattern");
            return;
        }
        if layer
            .get("layout")
            .and_then(|l| l.get("visibility"))
            .and_then(Json::as_str)
            == Some("none")
        {
            return;
        }
        let Some(source_layer) = layer.get("source-layer").and_then(Json::as_str) else {
            return;
        };
        let filter = match layer.get("filter") {
            Some(value) => {
                let Some(filter) = Filter::parse(value) else {
                    tracing::debug!(layer = id, "style layer skipped: unsupported filter");
                    return;
                };
                Some(filter)
            }
            None => None,
        };
        let Some(paint) = paint else {
            return;
        };
        let parse_prop = |key: &str| -> Option<Expr> { paint.get(key).and_then(Expr::parse) };
        let color_key = match kind {
            Kind::Fill => "fill-color",
            Kind::Line => "line-color",
        };
        let Some(color) = parse_prop(color_key) else {
            return;
        };
        let opacity_key = match kind {
            Kind::Fill => "fill-opacity",
            Kind::Line => "line-opacity",
        };
        let opacity = match paint.get(opacity_key) {
            Some(value) => match Expr::parse(value) {
                Some(expr) => expr,
                None => return,
            },
            None => Expr::Lit(Data::Number(1.0)),
        };
        let outline = if kind == Kind::Fill {
            match paint.get("fill-outline-color") {
                Some(value) => match Expr::parse(value) {
                    Some(expr) => Some(expr),
                    None => return,
                },
                None => None,
            }
        } else {
            None
        };
        let width = if kind == Kind::Line {
            match paint.get("line-width") {
                Some(value) => match Expr::parse(value) {
                    Some(expr) => expr,
                    None => return,
                },
                None => Expr::Lit(Data::Number(1.0)),
            }
        } else {
            Expr::Lit(Data::Number(1.0))
        };
        let dash = if kind == Kind::Line {
            match paint.get("line-dasharray") {
                Some(value) => match Expr::parse(value) {
                    Some(expr) => Some(expr),
                    None => return,
                },
                None => None,
            }
        } else {
            None
        };
        let layout = layer.get("layout");
        let cap = parse_cap(layout.and_then(|l| l.get("line-cap")));
        let join = parse_join(layout.and_then(|l| l.get("line-join")));
        let min_zoom = layer.get("minzoom").and_then(Json::as_f64).unwrap_or(0.0);
        let max_zoom = layer.get("maxzoom").and_then(Json::as_f64).unwrap_or(24.0);
        self.layers.push(Layer {
            source: source_layer.to_owned(),
            kind,
            filter,
            min_zoom,
            max_zoom,
            color,
            opacity,
            outline,
            width,
            dash,
            cap,
            join,
        });
    }

    #[allow(clippy::too_many_lines)]
    fn add_symbol_layer(&mut self, layer: &Json) {
        let id = layer
            .get("id")
            .and_then(Json::as_str)
            .unwrap_or("<unnamed>");
        if layer
            .get("layout")
            .and_then(|l| l.get("visibility"))
            .and_then(Json::as_str)
            == Some("none")
        {
            return;
        }
        let Some(source_layer) = layer.get("source-layer").and_then(Json::as_str) else {
            return;
        };
        let Some(layout) = layer.get("layout").and_then(Json::as_object) else {
            return;
        };
        let Some(text_field) = layout.get("text-field").and_then(Expr::parse) else {
            return;
        };
        let filter = match layer.get("filter") {
            Some(value) => {
                let Some(filter) = Filter::parse(value) else {
                    tracing::debug!(layer = id, "style layer skipped: unsupported filter");
                    return;
                };
                Some(filter)
            }
            None => None,
        };
        let paint = layer.get("paint").and_then(Json::as_object);
        let Some(size) = property_expr(Some(layout), "text-size", Expr::Lit(Data::Number(16.0)))
        else {
            tracing::debug!(layer = id, "style layer skipped: bad text-size");
            return;
        };
        let Some(color) = property_expr(
            paint,
            "text-color",
            Expr::Lit(Data::String("#000000".to_owned())),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-color");
            return;
        };
        let Some(opacity) = property_expr(paint, "text-opacity", Expr::Lit(Data::Number(1.0)))
        else {
            tracing::debug!(layer = id, "style layer skipped: bad text-opacity");
            return;
        };
        let Some(halo_color) = optional_property_expr(paint, "text-halo-color") else {
            tracing::debug!(layer = id, "style layer skipped: bad text-halo-color");
            return;
        };
        let Some(halo_width) =
            property_expr(paint, "text-halo-width", Expr::Lit(Data::Number(0.0)))
        else {
            tracing::debug!(layer = id, "style layer skipped: bad text-halo-width");
            return;
        };
        let Some(anchor) = property_expr(
            Some(layout),
            "text-anchor",
            Expr::Lit(Data::String("center".to_owned())),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-anchor");
            return;
        };
        let Some(offset) = property_expr(
            Some(layout),
            "text-offset",
            Expr::Lit(Data::Array(vec![Data::Number(0.0), Data::Number(0.0)])),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-offset");
            return;
        };
        let Some(max_width) = property_expr(
            Some(layout),
            "text-max-width",
            Expr::Lit(Data::Number(10.0)),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-max-width");
            return;
        };
        let Some(line_height) = property_expr(
            Some(layout),
            "text-line-height",
            Expr::Lit(Data::Number(1.2)),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-line-height");
            return;
        };
        let Some(letter_spacing) = property_expr(
            Some(layout),
            "text-letter-spacing",
            Expr::Lit(Data::Number(0.0)),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-letter-spacing");
            return;
        };
        let Some(transform) = property_expr(
            Some(layout),
            "text-transform",
            Expr::Lit(Data::String("none".to_owned())),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad text-transform");
            return;
        };
        let Some(placement) = property_expr(
            Some(layout),
            "symbol-placement",
            Expr::Lit(Data::String("point".to_owned())),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad symbol-placement");
            return;
        };
        let Some(spacing) = property_expr(
            Some(layout),
            "symbol-spacing",
            Expr::Lit(Data::Number(250.0)),
        ) else {
            tracing::debug!(layer = id, "style layer skipped: bad symbol-spacing");
            return;
        };
        let Some(sort_key) = optional_property_expr(Some(layout), "symbol-sort-key") else {
            tracing::debug!(layer = id, "style layer skipped: bad symbol-sort-key");
            return;
        };
        let Some(padding) =
            property_expr(Some(layout), "text-padding", Expr::Lit(Data::Number(2.0)))
        else {
            tracing::debug!(layer = id, "style layer skipped: bad text-padding");
            return;
        };
        let font_names = layout
            .get("text-font")
            .and_then(Json::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Json::as_str)
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let font = map_label::resolve_font_stack(&font_names);
        let order = layer
            .get("order")
            .and_then(Json::as_f64)
            .unwrap_or(self.symbols.len() as f64);
        let min_zoom = layer.get("minzoom").and_then(Json::as_f64).unwrap_or(0.0);
        let max_zoom = layer.get("maxzoom").and_then(Json::as_f64).unwrap_or(24.0);
        self.symbols.push(SymbolLayer {
            source: source_layer.to_owned(),
            filter,
            min_zoom,
            max_zoom,
            order,
            text_field,
            font,
            size,
            color,
            opacity,
            halo_color,
            halo_width,
            anchor,
            offset,
            max_width,
            line_height,
            letter_spacing,
            transform,
            placement,
            spacing,
            sort_key,
            padding,
        });
    }

    /// The optional map center `(lon, lat)` the style names.
    #[must_use]
    pub const fn center(&self) -> Option<(f64, f64)> {
        self.center
    }

    /// The optional opening zoom the style names.
    #[must_use]
    pub const fn zoom(&self) -> Option<f64> {
        self.zoom
    }

    /// The background color at `zoom`.
    #[must_use]
    pub fn background(&self, zoom: f64) -> Color {
        let ctx = Eval {
            zoom,
            layer: None,
            feature: None,
        };
        self.background
            .as_ref()
            .and_then(|expr| expr.eval(&ctx).as_str().and_then(parse_color))
            .unwrap_or(Color::new(0x1a, 0x1a, 0x1a, 0xff))
    }

    /// Append the styled geometry of one decoded tile to `out`.
    ///
    /// Coordinates land in world-zero units: the whole Web-Mercator world is
    /// 256 units wide, and `scale` is the frame's screen pixels per unit.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_tile(
        &self,
        tile: &Tile,
        tile_zoom: u8,
        x: u32,
        y: u32,
        zoom: f64,
        scale: f64,
        out: &mut Vec<Primitive>,
    ) {
        for index in 0..self.layers.len() {
            self.paint_tile_layer(index, tile, tile_zoom, x, y, zoom, scale, out);
        }
    }

    /// The number of renderable fill and line layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Append one style layer of one decoded tile to `out`.
    ///
    /// The map assembles tiles layer by layer, so it asks for one layer at a
    /// time and keeps the style order across tile boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_tile_layer(
        &self,
        layer_index: usize,
        tile: &Tile,
        tile_zoom: u8,
        x: u32,
        y: u32,
        zoom: f64,
        scale: f64,
        out: &mut Vec<Primitive>,
    ) {
        if scale <= 0.0 {
            return;
        }
        let Some(style_layer) = self.layers.get(layer_index) else {
            return;
        };
        if zoom < style_layer.min_zoom || zoom >= style_layer.max_zoom {
            return;
        }
        let tile_span = 256.0 / 2_f64.powi(i32::from(tile_zoom));
        let origin_x = f64::from(x) * tile_span;
        let origin_y = f64::from(y) * tile_span;
        let Some(source_layer) = tile.layer(&style_layer.source) else {
            return;
        };
        let place = (origin_x, origin_y, tile_span);
        match style_layer.kind {
            Kind::Fill => paint_fill_layer(style_layer, source_layer, zoom, place, scale, out),
            Kind::Line => paint_line_layer(style_layer, source_layer, zoom, place, scale, out),
        }
    }

    /// Collect the text-label candidates of one decoded tile.
    ///
    /// Coordinates land in world-zero units and sizes in surface units at the
    /// frame's `scale`, so the map can place the candidates upright and reject
    /// overlaps across the tile boundaries. `pixel_ratio` is the host window's
    /// scale factor: logical style pixels multiply by it while em measures stay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint_symbols(
        &self,
        tile: &Tile,
        tile_zoom: u8,
        x: u32,
        y: u32,
        zoom: f64,
        scale: f64,
        pixel_ratio: f64,
        out: &mut Vec<MapLabel>,
    ) {
        let pixel_ratio = if pixel_ratio.is_finite() && pixel_ratio > 0.0 {
            pixel_ratio
        } else {
            1.0
        };
        for layer in &self.symbols {
            paint_symbol_layer(layer, tile, tile_zoom, x, y, zoom, scale, pixel_ratio, out);
        }
    }
}

fn property_expr(
    object: Option<&serde_json::Map<String, Json>>,
    key: &str,
    default: Expr,
) -> Option<Expr> {
    match object.and_then(|object| object.get(key)) {
        None => Some(default),
        Some(value) => Expr::parse(value),
    }
}

#[allow(
    clippy::option_option,
    reason = "the outer None refuses a bad expression and the inner None names a missing key"
)]
fn optional_property_expr(
    object: Option<&serde_json::Map<String, Json>>,
    key: &str,
) -> Option<Option<Expr>> {
    match object.and_then(|object| object.get(key)) {
        None => Some(None),
        Some(value) => Expr::parse(value).map(Some),
    }
}

fn parse_cap(value: Option<&Json>) -> Cap {
    match value.and_then(Json::as_str) {
        Some("round") => Cap::Round,
        Some("square") => Cap::Square,
        _ => Cap::Butt,
    }
}

fn parse_join(value: Option<&Json>) -> Join {
    match value.and_then(Json::as_str) {
        Some("round") => Join::Round,
        Some("bevel") => Join::Bevel,
        _ => Join::Miter,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn paint_symbol_layer(
    layer: &SymbolLayer,
    tile: &Tile,
    tile_zoom: u8,
    x: u32,
    y: u32,
    zoom: f64,
    scale: f64,
    pixel_ratio: f64,
    out: &mut Vec<MapLabel>,
) {
    if scale <= 0.0 || zoom < layer.min_zoom || zoom >= layer.max_zoom {
        return;
    }
    let Some(font) = layer.font.as_ref() else {
        return;
    };
    let Some(source_layer) = tile.layer(&layer.source) else {
        return;
    };
    let tile_span = 256.0 / 2_f64.powi(i32::from(tile_zoom));
    let place = (
        f64::from(x) * tile_span,
        f64::from(y) * tile_span,
        tile_span,
    );
    let extent = f64::from(source_layer.extent);
    for feature in &source_layer.features {
        if !layer.accepts(source_layer, feature, zoom) {
            continue;
        }
        let ctx = Eval {
            zoom,
            layer: Some(source_layer),
            feature: Some(feature),
        };
        let text = layer.text_field.eval(&ctx).text();
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let Some(color) = layer
            .color
            .eval(&ctx)
            .as_text()
            .and_then(|text| parse_color(&text))
        else {
            continue;
        };
        let opacity = layer.opacity.eval(&ctx).as_f64().unwrap_or(1.0);
        let color = apply_opacity(color, opacity);
        if color.a == 0 {
            continue;
        }
        let halo_width = layer.halo_width.eval(&ctx).as_f64().unwrap_or(0.0);
        let halo_width_px = if halo_width.is_finite() && halo_width > 0.0 {
            (halo_width.min(32.0) * pixel_ratio) as f32
        } else {
            0.0
        };
        let halo = layer
            .halo_color
            .as_ref()
            .and_then(|expr| {
                expr.eval(&ctx)
                    .as_text()
                    .and_then(|text| parse_color(&text))
            })
            .map(|color| apply_opacity(color, opacity))
            .filter(|color| color.a != 0);
        let halo = if halo_width_px > 0.0 { halo } else { None };
        let size_px = layer.size.eval(&ctx).as_f64().unwrap_or(16.0) * pixel_ratio;
        let max_width = layer.max_width.eval(&ctx).as_f64().unwrap_or(10.0);
        let line_height = layer.line_height.eval(&ctx).as_f64().unwrap_or(1.2);
        let letter_spacing = layer.letter_spacing.eval(&ctx).as_f64().unwrap_or(0.0);
        let anchor = layer
            .anchor
            .eval(&ctx)
            .as_text()
            .and_then(|text| Anchor::parse(&text))
            .unwrap_or(Anchor::Center);
        let case = layer
            .transform
            .eval(&ctx)
            .as_text()
            .and_then(|text| TextCase::parse(&text))
            .unwrap_or(TextCase::None);
        let offset = layer
            .offset
            .eval(&ctx)
            .as_numbers()
            .map_or([0.0, 0.0], |values| {
                if values.len() >= 2 {
                    [values[0], values[1]]
                } else {
                    [0.0, 0.0]
                }
            });
        let padding_px = layer.padding.eval(&ctx).as_f64().unwrap_or(2.0).max(0.0) * pixel_ratio;
        let sort_key = layer
            .sort_key
            .as_ref()
            .and_then(|expr| expr.eval(&ctx).as_f64())
            .unwrap_or(0.0);
        let Some(layout) = map_label::layout_text(
            font,
            text,
            size_px,
            max_width,
            line_height,
            letter_spacing,
            anchor,
            case,
        ) else {
            continue;
        };
        let size_px = f64::from(layout.size);
        let offset_px = (offset[0] * size_px, offset[1] * size_px);
        let make_label = |anchor: (f64, f64), angle: f64, follow_line: bool| MapLabel {
            layer_order: layer.order,
            sort_key,
            anchor,
            angle,
            follow_line,
            glyphs: std::sync::Arc::clone(&layout.glyphs),
            size: layout.size,
            font: std::sync::Arc::clone(&font.bytes),
            face: font.face,
            bounds: layout.bounds,
            offset: offset_px,
            color,
            halo,
            halo_width_px,
            padding_px,
            text: text.to_owned(),
        };
        let placement = layer.placement.eval(&ctx).text();
        if placement == "line" {
            let Geometry::Lines(lines) = &feature.geometry else {
                continue;
            };
            let spacing_px = layer
                .spacing
                .eval(&ctx)
                .as_f64()
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(250.0)
                * pixel_ratio;
            let spacing_surface = spacing_px / scale;
            let width = (layout.bounds.2 - layout.bounds.0).max(0.0) / scale;
            for line in lines {
                if line.len() < 2 {
                    continue;
                }
                let points: Vec<(f64, f64)> = line
                    .iter()
                    .map(|point| point_in_world(*point, extent, place))
                    .collect();
                let mut lengths = Vec::with_capacity(points.len() - 1);
                let mut total = 0.0;
                for pair in points.windows(2) {
                    let dx = pair[1].0 - pair[0].0;
                    let dy = pair[1].1 - pair[0].1;
                    let len = dx.hypot(dy);
                    lengths.push(len);
                    total += len;
                }
                if total <= 0.0 || total < width {
                    continue;
                }
                let count = ((total / spacing_surface).floor() as usize).clamp(1, 64);
                for index in 0..count {
                    let t = if count == 1 {
                        0.5
                    } else {
                        (index as f64 + 0.5) / count as f64
                    };
                    let Some((point, mut angle)) = sample_line(&points, &lengths, t * total) else {
                        continue;
                    };
                    if angle > std::f64::consts::FRAC_PI_2 || angle <= -std::f64::consts::FRAC_PI_2
                    {
                        angle -= std::f64::consts::PI;
                    }
                    out.push(make_label(point, angle, true));
                }
            }
        } else {
            match &feature.geometry {
                Geometry::Points(points) => {
                    for point in points {
                        let world = point_in_world(*point, extent, place);
                        out.push(make_label(world, 0.0, false));
                    }
                }
                Geometry::Polygons(rings) => {
                    let Some(ring) = rings.first() else {
                        continue;
                    };
                    if ring.is_empty() {
                        continue;
                    }
                    let mut center = (0.0, 0.0);
                    for point in ring {
                        let world = point_in_world(*point, extent, place);
                        center.0 += world.0;
                        center.1 += world.1;
                    }
                    let n = ring.len() as f64;
                    out.push(make_label((center.0 / n, center.1 / n), 0.0, false));
                }
                Geometry::Lines(_) => {}
            }
        }
    }
}

fn sample_line(points: &[(f64, f64)], lengths: &[f64], dist: f64) -> Option<((f64, f64), f64)> {
    let mut remaining = dist.max(0.0);
    for (index, &len) in lengths.iter().enumerate() {
        if remaining <= len || index + 1 == lengths.len() {
            let t = if len > 0.0 {
                (remaining / len).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let a = points[index];
            let b = points[index + 1];
            return Some((
                (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t),
                (b.1 - a.1).atan2(b.0 - a.0),
            ));
        }
        remaining -= len;
    }
    None
}

impl Layer {
    fn accepts(&self, source: &SourceLayer, feature: &Feature, zoom: f64) -> bool {
        let geometry_ok = match self.kind {
            Kind::Fill => matches!(feature.geometry, Geometry::Polygons(_)),
            Kind::Line => matches!(feature.geometry, Geometry::Lines(_) | Geometry::Polygons(_)),
        };
        if !geometry_ok {
            return false;
        }
        self.filter.as_ref().is_none_or(|filter| {
            filter.matches(Eval {
                zoom,
                layer: Some(source),
                feature: Some(feature),
            })
        })
    }
}

impl SymbolLayer {
    fn accepts(&self, source: &SourceLayer, feature: &Feature, zoom: f64) -> bool {
        self.filter.as_ref().is_none_or(|filter| {
            filter.matches(Eval {
                zoom,
                layer: Some(source),
                feature: Some(feature),
            })
        })
    }
}

type TilePlacement = (f64, f64, f64);

fn point_in_world(point: [f32; 2], extent: f64, place: TilePlacement) -> (f64, f64) {
    let (origin_x, origin_y, span) = place;
    (
        origin_x + f64::from(point[0]) / extent * span,
        origin_y + f64::from(point[1]) / extent * span,
    )
}

/// Adjacent features of one fill layer and style, merged into one path so a
/// dense layer such as buildings costs one primitive per tile instead of one per
/// footprint, while a style change keeps its paint order.
struct FillGroup {
    color: Color,
    outline: Option<Color>,
    path: BezPath,
}

fn paint_fill_layer(
    style_layer: &Layer,
    source: &SourceLayer,
    zoom: f64,
    place: TilePlacement,
    scale: f64,
    out: &mut Vec<Primitive>,
) {
    let extent = f64::from(source.extent);
    let mut groups: Vec<FillGroup> = Vec::new();
    for feature in &source.features {
        if !style_layer.accepts(source, feature, zoom) {
            continue;
        }
        let Geometry::Polygons(rings) = &feature.geometry else {
            continue;
        };
        if !rings.iter().any(|ring| ring.len() >= 3) {
            continue;
        }
        let ctx = Eval {
            zoom,
            layer: Some(source),
            feature: Some(feature),
        };
        let Some(mut color) = style_layer.color.eval(&ctx).as_str().and_then(parse_color) else {
            continue;
        };
        let opacity = style_layer.opacity.eval(&ctx).as_f64().unwrap_or(1.0);
        color = apply_opacity(color, opacity);
        if color.a == 0 {
            continue;
        }
        let outline = style_layer
            .outline
            .as_ref()
            .and_then(|expr| expr.eval(&ctx).as_str().and_then(parse_color))
            .map(|outline| apply_opacity(outline, opacity))
            .filter(|outline| outline.a != 0);
        let same = groups
            .last()
            .is_some_and(|group| group.color == color && group.outline == outline);
        if !same {
            groups.push(FillGroup {
                color,
                outline,
                path: BezPath::new(),
            });
        }
        let path = &mut groups.last_mut().expect("a group just landed").path;
        for ring in rings {
            if ring.len() < 3 {
                continue;
            }
            let (x, y) = point_in_world(ring[0], extent, place);
            path.move_to((x, y));
            for point in &ring[1..] {
                let (x, y) = point_in_world(*point, extent, place);
                path.line_to((x, y));
            }
            path.close_path();
        }
    }
    for group in groups {
        if group.path.is_empty() {
            continue;
        }
        let mut outline_primitives = Vec::new();
        if let Some(outline) = group.outline {
            let style = kurbo::Stroke::new(1.0 / scale);
            push_expanded_stroke(&group.path, &style, outline, scale, &mut outline_primitives);
        }
        out.push(Primitive::Path {
            path: std::sync::Arc::new(group.path),
            transform: Affine::IDENTITY,
            fill: Some(Paint::Solid(group.color)),
            // MVT exterior rings share a winding and holes reverse it, so the
            // merged rings union and a hole stays a hole.
            fill_rule: FillRule::NonZero,
            stroke: None,
        });
        out.extend(outline_primitives);
    }
}

/// Adjacent features of one line layer and style, merged into one path before
/// the stroke is expanded, so a road layer costs one primitive per tile while a
/// style change keeps its paint order.
struct LineGroup {
    color: Color,
    width_px: f64,
    dash: Option<Vec<f64>>,
    path: BezPath,
}

fn same_dash(left: Option<&[f64]>, right: Option<&[f64]>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| left.to_bits() == right.to_bits())
        }
        _ => false,
    }
}

fn paint_line_layer(
    style_layer: &Layer,
    source: &SourceLayer,
    zoom: f64,
    place: TilePlacement,
    scale: f64,
    out: &mut Vec<Primitive>,
) {
    let extent = f64::from(source.extent);
    let mut groups: Vec<LineGroup> = Vec::new();
    for feature in &source.features {
        if !style_layer.accepts(source, feature, zoom) {
            continue;
        }
        let ctx = Eval {
            zoom,
            layer: Some(source),
            feature: Some(feature),
        };
        let Some(mut color) = style_layer.color.eval(&ctx).as_str().and_then(parse_color) else {
            continue;
        };
        let opacity = style_layer.opacity.eval(&ctx).as_f64().unwrap_or(1.0);
        color = apply_opacity(color, opacity);
        let width_px = style_layer.width.eval(&ctx).as_f64().unwrap_or(1.0);
        if color.a == 0 || !width_px.is_finite() || width_px <= 0.0 {
            continue;
        }
        let dash = style_layer
            .dash
            .as_ref()
            .and_then(|dash| dash.eval(&ctx).as_numbers())
            .filter(|values| {
                values.len() >= 2 && values.iter().all(|value| value.is_finite() && *value > 0.0)
            });
        let has_geometry = match &feature.geometry {
            Geometry::Lines(lines) => lines.iter().any(|line| line.len() >= 2),
            Geometry::Polygons(rings) => rings.iter().any(|ring| ring.len() >= 2),
            Geometry::Points(_) => false,
        };
        if !has_geometry {
            continue;
        }
        let same = groups.last().is_some_and(|group| {
            group.color == color
                && group.width_px.to_bits() == width_px.to_bits()
                && same_dash(group.dash.as_deref(), dash.as_deref())
        });
        if !same {
            groups.push(LineGroup {
                color,
                width_px,
                dash,
                path: BezPath::new(),
            });
        }
        let path = &mut groups.last_mut().expect("a group just landed").path;
        match &feature.geometry {
            Geometry::Lines(lines) => {
                for line in lines {
                    if line.len() < 2 {
                        continue;
                    }
                    let (x, y) = point_in_world(line[0], extent, place);
                    path.move_to((x, y));
                    for point in &line[1..] {
                        let (x, y) = point_in_world(*point, extent, place);
                        path.line_to((x, y));
                    }
                }
            }
            Geometry::Polygons(rings) => {
                for ring in rings {
                    if ring.len() < 2 {
                        continue;
                    }
                    let (x, y) = point_in_world(ring[0], extent, place);
                    path.move_to((x, y));
                    for point in &ring[1..] {
                        let (x, y) = point_in_world(*point, extent, place);
                        path.line_to((x, y));
                    }
                    path.close_path();
                }
            }
            Geometry::Points(_) => {}
        }
    }
    for group in groups {
        if group.path.is_empty() {
            continue;
        }
        let mut style = kurbo::Stroke::new(group.width_px / scale)
            .with_caps(style_layer.cap)
            .with_join(style_layer.join);
        if let Some(values) = group.dash {
            let converted: Vec<f64> = values
                .iter()
                .map(|value| value * group.width_px / scale)
                .collect();
            style = style.with_dashes(0.0, converted);
        }
        push_expanded_stroke(&group.path, &style, group.color, scale, out);
    }
}

/// The deviation, in screen pixels, an expanded stroke may show when flattened.
pub(crate) const STROKE_FLATTEN_PX: f64 = 0.25;

/// Expand one stroke to a flattened filled outline.
pub(crate) fn flattened_stroke(
    path: &BezPath,
    style: &kurbo::Stroke,
    tolerance: f64,
) -> Option<BezPath> {
    let outline = kurbo::stroke(path.iter(), style, &kurbo::StrokeOpts::default(), tolerance);
    let mut flat = BezPath::new();
    kurbo::flatten(outline.iter(), tolerance, |element| match element {
        kurbo::PathEl::MoveTo(point) => flat.move_to(point),
        kurbo::PathEl::LineTo(point) => flat.line_to(point),
        kurbo::PathEl::ClosePath => flat.close_path(),
        kurbo::PathEl::QuadTo(..) | kurbo::PathEl::CurveTo(..) => {}
    });
    (!flat.is_empty()).then_some(flat)
}

/// Expand a stroke to a flattened filled outline.
///
/// The display pass counts a stroke's every vertex as a fixed floor of curve
/// work, which makes a map of thousands of road vertices look far heavier than
/// the ink `vello` flattens. Expanding and flattening at the current scale turns
/// the stroke into the polygon it paints, so the estimate follows the real
/// geometry and the map stays under the line buffer.
pub(crate) fn push_expanded_stroke(
    path: &BezPath,
    style: &kurbo::Stroke,
    color: Color,
    scale: f64,
    out: &mut Vec<Primitive>,
) {
    let Some(flat) = flattened_stroke(path, style, STROKE_FLATTEN_PX / scale) else {
        return;
    };
    out.push(Primitive::Path {
        path: std::sync::Arc::new(flat),
        transform: Affine::IDENTITY,
        fill: Some(Paint::Solid(color)),
        fill_rule: FillRule::NonZero,
        stroke: None,
    });
}

pub(crate) fn apply_opacity(color: Color, opacity: f64) -> Color {
    let opacity = if opacity.is_finite() {
        opacity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let alpha = (f64::from(color.a) * opacity).round().clamp(0.0, 255.0) as u8;
    Color::new(color.r, color.g, color.b, alpha)
}

#[derive(Debug, Clone, PartialEq)]
enum Data {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Data>),
}

impl Data {
    fn from_json(value: &Json) -> Self {
        match value {
            Json::Bool(value) => Self::Bool(*value),
            Json::Number(value) => Self::Number(value.as_f64().unwrap_or(0.0)),
            Json::String(value) => Self::String(value.clone()),
            Json::Array(values) => Self::Array(values.iter().map(Self::from_json).collect()),
            Json::Null | Json::Object(_) => Self::Null,
        }
    }

    fn from_source(value: &SourceValue) -> Self {
        match value {
            SourceValue::String(value) => Self::String(value.clone()),
            SourceValue::Number(value) => Self::Number(*value),
            SourceValue::Bool(value) => Self::Bool(*value),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Null | Self::Bool(_) | Self::String(_) | Self::Array(_) => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::Array(_) => None,
        }
    }

    fn as_numbers(&self) -> Option<Vec<f64>> {
        match self {
            Self::Array(values) => values.iter().map(Self::as_f64).collect(),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) => None,
        }
    }

    fn as_text(&self) -> Option<String> {
        match self {
            Self::String(value) => Some(value.clone()),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::Array(_) => None,
        }
    }

    fn text(&self) -> String {
        match self {
            Self::String(value) => value.clone(),
            Self::Number(value) => format!("{value}"),
            Self::Bool(value) => value.to_string(),
            Self::Null => String::new(),
            Self::Array(values) => values.iter().map(Self::text).collect(),
        }
    }

    fn truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Number(value) => *value != 0.0 && !value.is_nan(),
            Self::String(value) => !value.is_empty(),
            Self::Array(values) => !values.is_empty(),
        }
    }

    #[allow(clippy::float_cmp, reason = "style values compare exactly")]
    fn equals(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Number(a), Self::Number(b)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.equals(y))
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
enum Label {
    One(Data),
    Any(Vec<Data>),
}

impl Label {
    fn matches(&self, value: &Data) -> bool {
        match self {
            Self::One(data) => value.equals(data),
            Self::Any(values) => values.iter().any(|data| value.equals(data)),
        }
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(Data),
    Zoom,
    Get(String),
    Has(String),
    All(Vec<Self>),
    Any(Vec<Self>),
    Not(Box<Self>),
    Compare(Compare, Box<Self>, Box<Self>),
    In(Box<Self>, Box<Self>),
    Interpolate {
        base: f64,
        input: Box<Self>,
        stops: Vec<(Self, Self)>,
    },
    Step {
        input: Box<Self>,
        base: Box<Self>,
        stops: Vec<(Self, Self)>,
    },
    Match {
        input: Box<Self>,
        cases: Vec<(Label, Self)>,
        fallback: Box<Self>,
    },
    Case {
        branches: Vec<(Self, Self)>,
        fallback: Box<Self>,
    },
    Coalesce(Vec<Self>),
    Concat(Vec<Self>),
    ToStr(Box<Self>),
    Format(Vec<Self>),
    ToNumber(Box<Self>),
    Legacy {
        base: f64,
        stops: Vec<(f64, Self)>,
    },
    Array(Vec<Self>),
}

#[derive(Debug, Clone, Copy)]
enum Compare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

fn parse_template(text: &str) -> Expr {
    if !(text.contains('{') && text.contains('}')) {
        return Expr::Lit(Data::String(text.to_owned()));
    }
    let mut parts = Vec::new();
    let mut literal = String::new();
    let mut rest = text;
    let mut found = false;
    while let Some(open) = rest.find('{') {
        let Some(close_rel) = rest[open + 1..].find('}') else {
            break;
        };
        let close = open + 1 + close_rel;
        let key = &rest[open + 1..close];
        if key.is_empty() || key.contains('{') || key.contains('}') {
            break;
        }
        literal.push_str(&rest[..open]);
        if !literal.is_empty() {
            parts.push(Expr::Lit(Data::String(std::mem::take(&mut literal))));
        }
        parts.push(Expr::Get(key.to_owned()));
        rest = &rest[close + 1..];
        found = true;
    }
    if !found {
        return Expr::Lit(Data::String(text.to_owned()));
    }
    literal.push_str(rest);
    if !literal.is_empty() {
        parts.push(Expr::Lit(Data::String(std::mem::take(&mut literal))));
    }
    match parts.len() {
        0 => Expr::Lit(Data::String(text.to_owned())),
        1 => parts.remove(0),
        _ => Expr::Concat(parts),
    }
}

impl Expr {
    fn parse(value: &Json) -> Option<Self> {
        match value {
            Json::Null | Json::Bool(_) | Json::Number(_) => Some(Self::Lit(Data::from_json(value))),
            Json::String(text) => Some(parse_template(text)),
            Json::Object(object) => {
                let stops = object.get("stops")?.as_array()?;
                let base = object.get("base").and_then(Json::as_f64).unwrap_or(1.0);
                let mut parsed = Vec::with_capacity(stops.len());
                for stop in stops {
                    let pair = stop.as_array()?;
                    let zoom = pair.first()?.as_f64()?;
                    let output = Self::parse(pair.get(1)?)?;
                    parsed.push((zoom, output));
                }
                Some(Self::Legacy {
                    base,
                    stops: parsed,
                })
            }
            Json::Array(array) => Self::parse_array(array),
        }
    }

    fn parse_array(array: &[Json]) -> Option<Self> {
        if let Some(first) = array.first().and_then(Json::as_str)
            && !matches!(first, "linear" | "exponential")
        {
            return Self::parse_operator(first, &array[1..]);
        }
        let mut items = Vec::with_capacity(array.len());
        for item in array {
            items.push(Self::parse(item)?);
        }
        Some(Self::Array(items))
    }

    #[allow(clippy::too_many_lines)]
    fn parse_operator(op: &str, args: &[Json]) -> Option<Self> {
        let arg = |index: usize| args.get(index).and_then(Self::parse);
        match op {
            "get" => Some(Self::Get(args.first()?.as_str()?.to_owned())),
            "has" => Some(Self::Has(args.first()?.as_str()?.to_owned())),
            "zoom" => Some(Self::Zoom),
            "literal" => Some(Self::Lit(args.first().map(Data::from_json)?)),
            "all" => Some(Self::All(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "any" => Some(Self::Any(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "!" => Some(Self::Not(Box::new(arg(0)?))),
            "==" | "!=" | "<" | "<=" | ">" | ">=" => {
                let compare = match op {
                    "==" => Compare::Eq,
                    "!=" => Compare::Ne,
                    "<" => Compare::Lt,
                    "<=" => Compare::Le,
                    ">" => Compare::Gt,
                    _ => Compare::Ge,
                };
                Some(Self::Compare(compare, Box::new(arg(0)?), Box::new(arg(1)?)))
            }
            "in" | "!in" => {
                let needle = arg(0)?;
                let haystack = arg(1)?;
                let expr = Self::In(Box::new(needle), Box::new(haystack));
                Some(if op == "!in" {
                    Self::Not(Box::new(expr))
                } else {
                    expr
                })
            }
            "interpolate" => {
                let interpolation = args.first()?.as_array()?;
                let kind = interpolation.first()?.as_str()?;
                let base = match kind {
                    "linear" => 1.0,
                    "exponential" => interpolation.get(1).and_then(Json::as_f64).unwrap_or(1.0),
                    _ => return None,
                };
                let input = Box::new(Self::parse(args.get(1)?)?);
                let rest = args.get(2..)?;
                if rest.len() < 2 || !rest.len().is_multiple_of(2) {
                    return None;
                }
                let mut stops = Vec::with_capacity(rest.len() / 2);
                for [stop, output] in rest.as_chunks::<2>().0 {
                    stops.push((Self::parse(stop)?, Self::parse(output)?));
                }
                Some(Self::Interpolate { base, input, stops })
            }
            "step" => {
                let input = Box::new(Self::parse(args.first()?)?);
                let base = Box::new(Self::parse(args.get(1)?)?);
                let rest = args.get(2..)?;
                if !rest.len().is_multiple_of(2) {
                    return None;
                }
                let mut stops = Vec::with_capacity(rest.len() / 2);
                for [stop, output] in rest.as_chunks::<2>().0 {
                    stops.push((Self::parse(stop)?, Self::parse(output)?));
                }
                Some(Self::Step { input, base, stops })
            }
            "match" => {
                if args.len() < 2 || !args.len().is_multiple_of(2) {
                    return None;
                }
                let input = Box::new(Self::parse(args.first()?)?);
                let fallback = Box::new(Self::parse(args.last()?)?);
                let middle = &args[1..args.len() - 1];
                let mut cases = Vec::with_capacity(middle.len() / 2);
                for [label_value, output] in middle.as_chunks::<2>().0 {
                    let label = if let Json::Array(values) = label_value {
                        Label::Any(values.iter().map(Data::from_json).collect())
                    } else {
                        Label::One(Data::from_json(label_value))
                    };
                    cases.push((label, Self::parse(output)?));
                }
                Some(Self::Match {
                    input,
                    cases,
                    fallback,
                })
            }
            "case" => {
                if args.is_empty() {
                    return None;
                }
                let fallback = Box::new(Self::parse(args.last()?)?);
                let middle = &args[..args.len() - 1];
                if middle.is_empty() || !middle.len().is_multiple_of(2) {
                    return None;
                }
                let mut branches = Vec::with_capacity(middle.len() / 2);
                for [condition, output] in middle.as_chunks::<2>().0 {
                    branches.push((Self::parse(condition)?, Self::parse(output)?));
                }
                Some(Self::Case { branches, fallback })
            }
            "coalesce" => Some(Self::Coalesce(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "concat" => Some(Self::Concat(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "to-string" | "string" => Some(Self::ToStr(Box::new(arg(0)?))),
            "format" => {
                let mut parts = Vec::new();
                for arg in args {
                    if arg.is_object() {
                        continue;
                    }
                    parts.push(Self::parse(arg)?);
                }
                Some(match parts.len() {
                    0 => Self::Lit(Data::String(String::new())),
                    1 => parts.remove(0),
                    _ => Self::Format(parts),
                })
            }
            "to-number" => Some(Self::ToNumber(Box::new(arg(0)?))),
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn eval(&self, ctx: &Eval<'_>) -> Data {
        match self {
            Self::Lit(value) => value.clone(),
            Self::Zoom => Data::Number(ctx.zoom),
            Self::Get(key) => {
                if key == "$type" {
                    return ctx.feature.map_or(Data::Null, |feature| {
                        Data::String(feature.geometry.type_name().to_owned())
                    });
                }
                ctx.layer
                    .zip(ctx.feature)
                    .and_then(|(layer, feature)| layer.property(feature, key))
                    .map_or(Data::Null, Data::from_source)
            }
            Self::Has(key) => Data::Bool(
                key == "$type"
                    || ctx
                        .layer
                        .zip(ctx.feature)
                        .is_some_and(|(layer, feature)| layer.has_property(feature, key)),
            ),
            Self::All(values) => Data::Bool(values.iter().all(|v| v.eval(ctx).truthy())),
            Self::Any(values) => Data::Bool(values.iter().any(|v| v.eval(ctx).truthy())),
            Self::Not(value) => Data::Bool(!value.eval(ctx).truthy()),
            Self::Compare(op, left, right) => {
                let left = left.eval(ctx);
                let right = right.eval(ctx);
                match op {
                    Compare::Eq => Data::Bool(left.equals(&right)),
                    Compare::Ne => Data::Bool(!left.equals(&right)),
                    Compare::Lt | Compare::Le | Compare::Gt | Compare::Ge => {
                        let (Some(a), Some(b)) = (left.as_f64(), right.as_f64()) else {
                            return Data::Bool(false);
                        };
                        Data::Bool(match op {
                            Compare::Lt => a < b,
                            Compare::Le => a <= b,
                            Compare::Gt => a > b,
                            Compare::Ge => a >= b,
                            Compare::Eq | Compare::Ne => false,
                        })
                    }
                }
            }
            Self::In(needle, haystack) => {
                let needle = needle.eval(ctx);
                let haystack = haystack.eval(ctx);
                let found = match haystack {
                    Data::Array(values) => values.iter().any(|value| needle.equals(value)),
                    Data::String(text) => {
                        needle.as_str().is_some_and(|needle| text.contains(needle))
                    }
                    Data::Null | Data::Bool(_) | Data::Number(_) => false,
                };
                Data::Bool(found)
            }
            Self::Interpolate { base, input, stops } => {
                let Some(input) = input.eval(ctx).as_f64() else {
                    return Data::Null;
                };
                interpolate(*base, input, stops, ctx)
            }
            Self::Step { input, base, stops } => {
                let Some(input) = input.eval(ctx).as_f64() else {
                    return Data::Null;
                };
                let mut answer = base.eval(ctx);
                for (stop, output) in stops {
                    if let Some(stop) = stop.eval(ctx).as_f64()
                        && input >= stop
                    {
                        answer = output.eval(ctx);
                    }
                }
                answer
            }
            Self::Match {
                input,
                cases,
                fallback,
            } => {
                let input = input.eval(ctx);
                for (label, output) in cases {
                    if label.matches(&input) {
                        return output.eval(ctx);
                    }
                }
                fallback.eval(ctx)
            }
            Self::Case { branches, fallback } => {
                for (condition, output) in branches {
                    if condition.eval(ctx).truthy() {
                        return output.eval(ctx);
                    }
                }
                fallback.eval(ctx)
            }
            Self::Coalesce(values) => {
                for value in values {
                    let answer = value.eval(ctx);
                    if !matches!(answer, Data::Null) {
                        return answer;
                    }
                }
                Data::Null
            }
            Self::Concat(values) | Self::Format(values) => {
                Data::String(values.iter().map(|value| value.eval(ctx).text()).collect())
            }
            Self::ToStr(value) => Data::String(value.eval(ctx).text()),
            Self::ToNumber(value) => match value.eval(ctx) {
                Data::Number(number) => Data::Number(number),
                Data::String(text) => text.parse::<f64>().map_or(Data::Null, Data::Number),
                Data::Null | Data::Bool(_) | Data::Array(_) => Data::Null,
            },
            Self::Legacy { base, stops } => {
                let mut answer = stops
                    .first()
                    .map_or(Data::Null, |(_, output)| output.eval(ctx));
                for (index, (stop, output)) in stops.iter().enumerate() {
                    if ctx.zoom >= *stop {
                        answer = output.eval(ctx);
                        if let Some((next_stop, next_output)) = stops.get(index + 1)
                            && ctx.zoom < *next_stop
                        {
                            let a = *stop;
                            let b = *next_stop;
                            let t = interpolation_factor(*base, ctx.zoom, a, b);
                            answer = mix(&output.eval(ctx), &next_output.eval(ctx), t);
                            break;
                        }
                    }
                }
                answer
            }
            Self::Array(items) => Data::Array(items.iter().map(|item| item.eval(ctx)).collect()),
        }
    }
}

fn interpolate(base: f64, input: f64, stops: &[(Expr, Expr)], ctx: &Eval<'_>) -> Data {
    let mut evaluated = Vec::with_capacity(stops.len());
    for (stop, output) in stops {
        let Some(stop) = stop.eval(ctx).as_f64() else {
            return Data::Null;
        };
        evaluated.push((stop, output.eval(ctx)));
    }
    let Some(first) = evaluated.first() else {
        return Data::Null;
    };
    if input <= first.0 {
        return first.1.clone();
    }
    for pair in evaluated.windows(2) {
        let (a, from) = &pair[0];
        let (b, to) = &pair[1];
        if input <= *b {
            let t = interpolation_factor(base, input, *a, *b);
            return mix(from, to, t);
        }
    }
    evaluated
        .last()
        .map_or(Data::Null, |(_, output)| output.clone())
}

fn interpolation_factor(base: f64, x: f64, x0: f64, x1: f64) -> f64 {
    if (x1 - x0).abs() < f64::EPSILON {
        return 1.0;
    }
    if (base - 1.0).abs() < f64::EPSILON {
        return ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
    }
    let numerator = base.powf(x - x0) - 1.0;
    let denominator = base.powf(x1 - x0) - 1.0;
    if denominator.abs() < f64::EPSILON {
        ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    } else {
        (numerator / denominator).clamp(0.0, 1.0)
    }
}

fn mix(from: &Data, to: &Data, t: f64) -> Data {
    match (from, to) {
        (Data::Number(a), Data::Number(b)) => Data::Number(a + (b - a) * t),
        (Data::String(a), Data::String(b)) => match (parse_color(a), parse_color(b)) {
            (Some(a), Some(b)) => Data::String(mix_color(a, b, t)),
            _ => from.clone(),
        },
        (Data::Array(a), Data::Array(b)) if a.len() == b.len() => {
            Data::Array(a.iter().zip(b).map(|(x, y)| mix(x, y, t)).collect())
        }
        _ => from.clone(),
    }
}

fn mix_color(from: Color, to: Color, t: f64) -> String {
    let channel = |a: u8, b: u8| -> u8 {
        (f64::from(a) + (f64::from(b) - f64::from(a)) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    format!(
        "#{:02x}{:02x}{:02x}{:02x}",
        channel(from.r, to.r),
        channel(from.g, to.g),
        channel(from.b, to.b),
        channel(from.a, to.a)
    )
}

#[derive(Clone, Copy)]
struct Eval<'a> {
    zoom: f64,
    layer: Option<&'a SourceLayer>,
    feature: Option<&'a Feature>,
}

#[derive(Debug, Clone)]
enum Filter {
    Expr(Expr),
    All(Vec<Self>),
    Any(Vec<Self>),
    Has(String),
    NotHas(String),
    Eq(String, Data),
    Ne(String, Data),
    In(String, Vec<Data>),
    NotIn(String, Vec<Data>),
    Gt(String, f64),
    Ge(String, f64),
    Lt(String, f64),
    Le(String, f64),
}

impl Filter {
    fn parse(value: &Json) -> Option<Self> {
        Self::parse_legacy(value).or_else(|| Expr::parse(value).map(Self::Expr))
    }

    fn parse_legacy(value: &Json) -> Option<Self> {
        let array = value.as_array()?;
        let op = array.first()?.as_str()?;
        let args = &array[1..];
        match op {
            "all" => Some(Self::All(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "any" => Some(Self::Any(
                args.iter().map(Self::parse).collect::<Option<_>>()?,
            )),
            "has" => Some(Self::Has(args.first()?.as_str()?.to_owned())),
            "!has" => Some(Self::NotHas(args.first()?.as_str()?.to_owned())),
            "==" => Some(Self::Eq(
                args.first()?.as_str()?.to_owned(),
                Data::from_json(args.get(1)?),
            )),
            "!=" => Some(Self::Ne(
                args.first()?.as_str()?.to_owned(),
                Data::from_json(args.get(1)?),
            )),
            "in" => Some(Self::In(
                args.first()?.as_str()?.to_owned(),
                args[1..].iter().map(Data::from_json).collect(),
            )),
            "!in" => Some(Self::NotIn(
                args.first()?.as_str()?.to_owned(),
                args[1..].iter().map(Data::from_json).collect(),
            )),
            ">" | ">=" | "<" | "<=" => {
                let key = args.first()?.as_str()?.to_owned();
                let value = args.get(1)?.as_f64()?;
                Some(match op {
                    ">" => Self::Gt(key, value),
                    ">=" => Self::Ge(key, value),
                    "<" => Self::Lt(key, value),
                    _ => Self::Le(key, value),
                })
            }
            _ => None,
        }
    }

    fn matches(&self, ctx: Eval<'_>) -> bool {
        let property = |key: &str| -> Data {
            if key == "$type" {
                return ctx.feature.map_or(Data::Null, |feature| {
                    Data::String(feature.geometry.type_name().to_owned())
                });
            }
            ctx.layer
                .zip(ctx.feature)
                .and_then(|(layer, feature)| layer.property(feature, key))
                .map_or(Data::Null, Data::from_source)
        };
        match self {
            Self::Expr(expr) => expr.eval(&ctx).truthy(),
            Self::All(filters) => filters.iter().all(|f| f.matches(Eval { ..ctx })),
            Self::Any(filters) => filters.iter().any(|f| f.matches(Eval { ..ctx })),
            Self::Has(key) => {
                key == "$type"
                    || ctx
                        .layer
                        .zip(ctx.feature)
                        .is_some_and(|(layer, feature)| layer.has_property(feature, key))
            }
            Self::NotHas(key) => {
                !(key == "$type"
                    || ctx
                        .layer
                        .zip(ctx.feature)
                        .is_some_and(|(layer, feature)| layer.has_property(feature, key)))
            }
            Self::Eq(key, value) => property(key).equals(value),
            Self::Ne(key, value) => !property(key).equals(value),
            Self::In(key, values) => {
                let got = property(key);
                values.iter().any(|value| got.equals(value))
            }
            Self::NotIn(key, values) => {
                let got = property(key);
                !values.iter().any(|value| got.equals(value))
            }
            Self::Gt(key, value) => property(key).as_f64().is_some_and(|v| v > *value),
            Self::Ge(key, value) => property(key).as_f64().is_some_and(|v| v >= *value),
            Self::Lt(key, value) => property(key).as_f64().is_some_and(|v| v < *value),
            Self::Le(key, value) => property(key).as_f64().is_some_and(|v| v <= *value),
        }
    }
}

/// Parse a CSS color string the `MapLibre` style uses.
#[must_use]
pub fn parse_color(text: &str) -> Option<Color> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix('#') {
        return parse_hex(hex);
    }
    if let Some(inner) = text
        .strip_prefix("rgb(")
        .or_else(|| text.strip_prefix("rgba("))
        .and_then(|s| s.strip_suffix(')'))
    {
        return parse_rgb(inner);
    }
    if let Some(inner) = text
        .strip_prefix("hsl(")
        .or_else(|| text.strip_prefix("hsla("))
        .and_then(|s| s.strip_suffix(')'))
    {
        return parse_hsl(inner);
    }
    match text.to_ascii_lowercase().as_str() {
        "transparent" => Some(Color::new(0, 0, 0, 0)),
        "black" => Some(Color::new(0, 0, 0, 255)),
        "white" => Some(Color::new(255, 255, 255, 255)),
        _ => None,
    }
}

fn parse_hex(hex: &str) -> Option<Color> {
    let digit = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let bytes = hex.as_bytes();
    let byte = |i: usize| -> Option<u8> {
        Some((digit(*bytes.get(i)?)? << 4) | digit(*bytes.get(i + 1)?)?)
    };
    match bytes.len() {
        3 | 4 => {
            let expand = |i: usize| -> Option<u8> {
                let d = digit(*bytes.get(i)?)?;
                Some(d * 17)
            };
            Some(Color::new(
                expand(0)?,
                expand(1)?,
                expand(2)?,
                if bytes.len() == 4 { expand(3)? } else { 255 },
            ))
        }
        6 | 8 => Some(Color::new(
            byte(0)?,
            byte(2)?,
            byte(4)?,
            if bytes.len() == 8 { byte(6)? } else { 255 },
        )),
        _ => None,
    }
}

fn parse_rgb(inner: &str) -> Option<Color> {
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != 3 && parts.len() != 4 {
        return None;
    }
    let channel = |part: &str| -> Option<u8> {
        let value = if let Some(percent) = part.strip_suffix('%') {
            percent.parse::<f64>().ok()? * 2.55
        } else {
            part.parse::<f64>().ok()?
        };
        Some(value.round().clamp(0.0, 255.0) as u8)
    };
    let alpha = if parts.len() == 4 {
        parse_alpha(parts[3])?
    } else {
        255
    };
    Some(Color::new(
        channel(parts[0])?,
        channel(parts[1])?,
        channel(parts[2])?,
        alpha,
    ))
}

fn parse_hsl(inner: &str) -> Option<Color> {
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != 3 && parts.len() != 4 {
        return None;
    }
    let hue_degrees = parts[0].parse::<f64>().ok()?;
    let saturation = parts[1].strip_suffix('%')?.parse::<f64>().ok()? / 100.0;
    let lightness = parts[2].strip_suffix('%')?.parse::<f64>().ok()? / 100.0;
    let alpha = if parts.len() == 4 {
        parse_alpha(parts[3])?
    } else {
        255
    };
    let hue = hue_degrees.rem_euclid(360.0) / 60.0;
    let chroma = (1.0 - (2.0 * lightness - 1.0).abs()) * saturation;
    let second = chroma * (1.0 - ((hue % 2.0) - 1.0).abs());
    let (red, green, blue) = match hue as u32 {
        0 => (chroma, second, 0.0),
        1 => (second, chroma, 0.0),
        2 => (0.0, chroma, second),
        3 => (0.0, second, chroma),
        4 => (second, 0.0, chroma),
        _ => (chroma, 0.0, second),
    };
    let offset = lightness - chroma / 2.0;
    let channel = |value: f64| ((value + offset) * 255.0).round().clamp(0.0, 255.0) as u8;
    Some(Color::new(
        channel(red),
        channel(green),
        channel(blue),
        alpha,
    ))
}

fn parse_alpha(part: &str) -> Option<u8> {
    let value = if let Some(percent) = part.strip_suffix('%') {
        percent.parse::<f64>().ok()? / 100.0
    } else {
        part.parse::<f64>().ok()?
    };
    Some((value.clamp(0.0, 1.0) * 255.0).round() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_style_parses_with_labels() {
        let Some(path) = crate::map::default_style_path() else {
            eprintln!("no VV_DEFAULT_STYLE file, so its parse is skipped");
            return;
        };
        let style = Style::open(&path).expect("the default style parses");
        assert!(
            style.layer_count() >= 190,
            "the full upstream geometry lands"
        );
        assert!(style.center().is_none(), "upstream center is stripped");
        assert!(style.zoom().is_none(), "upstream zoom is stripped");
        assert!(!style.symbols.is_empty(), "symbol labels land");
        assert!(
            style
                .symbols
                .iter()
                .any(|layer| layer.source == "housenumber"),
            "house number labels land"
        );
        if !style
            .symbols
            .iter()
            .any(|layer| layer.source == "housenumber" && layer.font.is_some())
        {
            eprintln!("no font resolves, so the house number label is skipped");
            return;
        }
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "housenumber".into(),
                extent: 4096,
                keys: vec!["housenumber".into()],
                values: vec![SourceValue::String("12".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[1024.0, 1024.0]]),
                }],
            }],
        };
        let mut labels = Vec::new();
        style.paint_symbols(&tile, 19, 0, 0, 18.0, 2_f64.powf(19.0), 1.0, &mut labels);
        assert_eq!(labels.len(), 1, "a house number label lands");
        assert_eq!(labels[0].text, "12");
    }

    #[test]
    fn the_dark_default_style_parses_onto_the_naysayer_paper() {
        let Some(path) = crate::map::default_dark_style_path() else {
            eprintln!("no VV_DEFAULT_DARK_STYLE file, so its parse is skipped");
            return;
        };
        let style = Style::open(&path).expect("the dark style parses");
        assert!(
            style.layer_count() >= 190,
            "the full upstream geometry lands"
        );
        assert!(!style.symbols.is_empty(), "symbol labels land");
        assert!(
            style.symbols.iter().all(|layer| {
                layer.halo_color.is_some()
                    && layer
                        .halo_width
                        .eval(&Eval {
                            zoom: 16.0,
                            layer: None,
                            feature: None,
                        })
                        .as_f64()
                        .is_some_and(|width| width > 0.0)
            }),
            "every dark label carries a halo, road shields included"
        );
        assert_eq!(style.background(0.0), Color::from_hex("#062329"));
    }

    #[test]
    fn colors_parse_the_style_forms() {
        assert_eq!(parse_color("#fff"), Some(Color::new(255, 255, 255, 255)));
        assert_eq!(
            parse_color("rgba(10, 20, 30, 0.5)"),
            Some(Color::new(10, 20, 30, 128))
        );
        assert_eq!(
            parse_color("hsl(0, 0%, 100%)"),
            Some(Color::new(255, 255, 255, 255))
        );
        let red = parse_color("hsl(0, 100%, 50%)").expect("red");
        assert_eq!((red.r, red.g, red.b), (255, 0, 0));
    }

    #[test]
    fn a_legacy_in_filter_and_zoom_interpolation_evaluate() {
        let style = r##"{
            "layers": [
                {"id":"bg","type":"background","paint":{"background-color":"#102030"}},
                {"id":"land","type":"fill","source-layer":"landuse",
                 "filter":["in","class","residential","retail"],
                 "paint":{"fill-color":["interpolate",["exponential",1.2],["zoom"],10,"#000000",14,"#ffffff"],"fill-opacity":0.5}},
                {"id":"ignored","type":"symbol","source-layer":"place"},
                {"id":"pattern","type":"fill","source-layer":"landcover","paint":{"fill-color":"#000000","fill-pattern":"x"}}
            ]
        }"##;
        let style = Style::parse(style).expect("style parses");
        assert_eq!(style.background(12.0), Color::new(0x10, 0x20, 0x30, 255));
        assert_eq!(style.layers.len(), 1);
        let layer = &style.layers[0];
        assert!(matches!(layer.kind, Kind::Fill));
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "landuse".into(),
                extent: 4096,
                keys: vec!["class".into()],
                values: vec![SourceValue::String("forest".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Polygons(vec![]),
                }],
            }],
        };
        let ctx = Eval {
            zoom: 12.0,
            layer: Some(&tile.layers[0]),
            feature: Some(&tile.layers[0].features[0]),
        };
        let filter = layer.filter.as_ref().expect("filter");
        assert!(!filter.matches(ctx));
        let color = layer.color.eval(&Eval {
            zoom: 12.0,
            layer: None,
            feature: None,
        });
        assert!(matches!(color, Data::String(_)));
    }

    #[test]
    fn color_stops_interpolate_and_modern_filters_apply() {
        let value: Json = serde_json::from_str(
            r##"["interpolate",["linear"],["zoom"],0,"#000000",10,"#ffffff"]"##,
        )
        .expect("json");
        let expr = Expr::parse(&value).expect("expression");
        let ctx = Eval {
            zoom: 5.0,
            layer: None,
            feature: None,
        };
        let data = expr.eval(&ctx);
        let color = parse_color(data.as_str().expect("color")).expect("parsed color");
        assert_eq!(color, Color::new(128, 128, 128, 255));

        let style = Style::parse(
            r##"{"layers":[
                {"id":"land","type":"fill","source-layer":"landuse",
                 "filter":["==",["get","class"],"forest"],
                 "maxzoom":5,"paint":{"fill-color":"#00ff00"}}
            ]}"##,
        )
        .expect("style");
        assert_eq!(style.layer_count(), 1);
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "landuse".into(),
                extent: 4096,
                keys: vec!["class".into()],
                values: vec![SourceValue::String("forest".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Polygons(vec![vec![
                        [0.0, 0.0],
                        [100.0, 0.0],
                        [100.0, 100.0],
                        [0.0, 100.0],
                    ]]),
                }],
            }],
        };
        let mut at_four = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 4.0, 2.0, &mut at_four);
        assert_eq!(at_four.len(), 1);
        let mut at_five = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 5.0, 2.0, &mut at_five);
        assert!(at_five.is_empty(), "maxzoom is exclusive");
    }

    #[test]
    fn a_tile_renders_to_fill_and_stroke_primitives() {
        let style = Style::parse(
            r##"{"layers":[
                {"id":"land","type":"fill","source-layer":"landuse",
                 "filter":["==","$type","Polygon"],
                 "paint":{"fill-color":"#00ff00"}},
                {"id":"roads","type":"line","source-layer":"roads",
                 "paint":{"line-color":"#ff0000","line-width":2,"line-dasharray":[2,1]}}
            ]}"##,
        )
        .expect("style");
        let land = SourceLayer {
            name: "landuse".into(),
            extent: 4096,
            keys: vec![],
            values: vec![],
            features: vec![Feature {
                tags: vec![],
                geometry: Geometry::Polygons(vec![vec![
                    [0.0, 0.0],
                    [100.0, 0.0],
                    [100.0, 100.0],
                    [0.0, 100.0],
                ]]),
            }],
        };
        let roads = SourceLayer {
            name: "roads".into(),
            extent: 4096,
            keys: vec![],
            values: vec![],
            features: vec![Feature {
                tags: vec![],
                geometry: Geometry::Lines(vec![vec![[0.0, 0.0], [100.0, 100.0]]]),
            }],
        };
        let tile = Tile {
            layers: vec![land, roads],
        };
        let mut out = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 0.0, 1.0, &mut out);
        assert_eq!(out.len(), 2);
        assert!(matches!(
            out[0],
            Primitive::Path {
                fill: Some(_),
                stroke: None,
                ..
            }
        ));
        assert!(matches!(
            out[1],
            Primitive::Path {
                fill: Some(_),
                stroke: None,
                ..
            }
        ));
        assert_eq!(style.background(0.0), Color::new(0x1a, 0x1a, 0x1a, 255));
    }

    #[test]
    fn same_style_features_merge_into_one_primitive() {
        let style = Style::parse(
            r##"{"layers":[
                {"id":"land","type":"fill","source-layer":"landuse",
                 "paint":{"fill-color":"#00ff00","fill-outline-color":"#000000"}},
                {"id":"roads","type":"line","source-layer":"roads",
                 "paint":{"line-color":"#ff0000","line-width":2}}
            ]}"##,
        )
        .expect("style");
        let square = |x: f32| {
            Geometry::Polygons(vec![vec![
                [x, 0.0],
                [x + 10.0, 0.0],
                [x + 10.0, 10.0],
                [x, 10.0],
            ]])
        };
        let tile = Tile {
            layers: vec![
                SourceLayer {
                    name: "landuse".into(),
                    extent: 4096,
                    keys: vec![],
                    values: vec![],
                    features: vec![
                        Feature {
                            tags: vec![],
                            geometry: square(0.0),
                        },
                        Feature {
                            tags: vec![],
                            geometry: square(20.0),
                        },
                    ],
                },
                SourceLayer {
                    name: "roads".into(),
                    extent: 4096,
                    keys: vec![],
                    values: vec![],
                    features: vec![
                        Feature {
                            tags: vec![],
                            geometry: Geometry::Lines(vec![vec![[0.0, 0.0], [100.0, 0.0]]]),
                        },
                        Feature {
                            tags: vec![],
                            geometry: Geometry::Lines(vec![vec![[0.0, 10.0], [100.0, 10.0]]]),
                        },
                    ],
                },
            ],
        };
        let mut out = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 0.0, 1.0, &mut out);
        assert_eq!(
            out.len(),
            3,
            "one fill, one outline and one road outline carry every feature"
        );
        let Primitive::Path {
            path, fill_rule, ..
        } = &out[0]
        else {
            panic!("the fill is one path");
        };
        assert_eq!(*fill_rule, FillRule::NonZero);
        let moves = path
            .elements()
            .iter()
            .filter(|element| matches!(element, kurbo::PathEl::MoveTo(_)))
            .count();
        assert_eq!(moves, 2, "both polygons share one fill path");
    }

    #[test]
    fn a_style_change_keeps_the_feature_paint_order() {
        let style = Style::parse(
            r##"{"layers":[
                {"id":"land","type":"fill","source-layer":"landuse",
                 "paint":{"fill-color":["match",["get","class"],"a","#ff0000","#0000ff"]}}
            ]}"##,
        )
        .expect("style");
        let polygon = || {
            Geometry::Polygons(vec![vec![
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
            ]])
        };
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "landuse".into(),
                extent: 4096,
                keys: vec!["class".into()],
                values: vec![
                    SourceValue::String("a".into()),
                    SourceValue::String("b".into()),
                ],
                features: vec![
                    Feature {
                        tags: vec![0, 0],
                        geometry: polygon(),
                    },
                    Feature {
                        tags: vec![0, 1],
                        geometry: polygon(),
                    },
                    Feature {
                        tags: vec![0, 0],
                        geometry: polygon(),
                    },
                ],
            }],
        };
        let mut out = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 0.0, 1.0, &mut out);
        let colors: Vec<Color> = out
            .iter()
            .map(|primitive| match primitive {
                Primitive::Path {
                    fill: Some(Paint::Solid(color)),
                    ..
                } => *color,
                Primitive::Rect { .. }
                | Primitive::Path { .. }
                | Primitive::Image { .. }
                | Primitive::Glyphs { .. }
                | Primitive::PushClip { .. }
                | Primitive::PopClip
                | Primitive::PushLayer { .. }
                | Primitive::PopLayer => panic!("a solid fill lands"),
            })
            .collect();
        assert_eq!(
            colors,
            vec![
                Color::new(255, 0, 0, 255),
                Color::new(0, 0, 255, 255),
                Color::new(255, 0, 0, 255),
            ],
            "an alternating style keeps each feature in source order"
        );
    }

    #[test]
    fn a_fill_layer_keeps_a_hole_in_the_non_zero_fill() {
        let style = Style::parse(
            r##"{"layers":[
                {"id":"land","type":"fill","source-layer":"landuse",
                 "paint":{"fill-color":"#00ff00"}}
            ]}"##,
        )
        .expect("style");
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "landuse".into(),
                extent: 4096,
                keys: vec![],
                values: vec![],
                features: vec![Feature {
                    tags: vec![],
                    geometry: Geometry::Polygons(vec![
                        vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
                        vec![[2.0, 2.0], [2.0, 4.0], [4.0, 4.0], [4.0, 2.0]],
                    ]),
                }],
            }],
        };
        let mut out = Vec::new();
        style.paint_tile(&tile, 0, 0, 0, 0.0, 1.0, &mut out);
        assert_eq!(out.len(), 1);
        let Primitive::Path {
            path, fill_rule, ..
        } = &out[0]
        else {
            panic!("the fill is one path");
        };
        assert_eq!(*fill_rule, FillRule::NonZero);
        let moves = path
            .elements()
            .iter()
            .filter(|element| matches!(element, kurbo::PathEl::MoveTo(_)))
            .count();
        assert_eq!(moves, 2, "the hole stays a separate ring");
    }

    #[test]
    fn a_symbol_layer_places_point_text_with_style_properties() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the label layout is skipped");
            return;
        }
        let style = Style::parse(
            r##"{"layers":[
                {"id":"place","type":"symbol","source-layer":"place",
                 "minzoom":3,
                 "layout":{"text-field":["coalesce",["get","name:en"],["get","name"]],
                   "text-size":{"base":1.2,"stops":[[0,10],[4,20]]},
                   "text-anchor":"bottom","text-offset":[1,-1],"text-max-width":6,
                   "text-transform":"uppercase"},
                 "paint":{"text-color":"#ff0000","text-halo-color":"#ffffff",
                   "text-halo-width":1.5}}
            ]}"##,
        )
        .expect("style parses");
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![SourceValue::String("Paris".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                }],
            }],
        };
        let mut out = Vec::new();
        style.paint_symbols(&tile, 0, 0, 0, 4.0, 32.0, 1.0, &mut out);
        assert_eq!(out.len(), 1, "one point label lands");
        let label = &out[0];
        assert_eq!(label.text, "Paris");
        assert!((label.anchor.0 - 128.0).abs() < 1e-9);
        assert!((label.anchor.1 - 128.0).abs() < 1e-9);
        assert!(!label.glyphs.is_empty());
        assert_eq!(label.color, Color::new(255, 0, 0, 255));
        assert_eq!(label.halo, Some(Color::new(255, 255, 255, 255)));
        assert!(label.halo_width_px > 0.0);
        assert!(label.size > 0.0);
        assert!(label.offset.0 > 0.0 && label.offset.1 < 0.0);
    }

    #[test]
    fn a_pixel_ratio_scales_label_pixel_metrics() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the label scale test is skipped");
            return;
        }
        let style = Style::parse(
            r##"{"layers":[
                {"id":"place","type":"symbol","source-layer":"place",
                 "layout":{"text-field":"{name}","text-size":10,
                   "text-offset":[1,-1],"text-max-width":10,"text-padding":3},
                 "paint":{"text-color":"#000000","text-halo-color":"#ffffff",
                   "text-halo-width":1.5}}
            ]}"##,
        )
        .expect("style parses");
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![SourceValue::String("Paris".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                }],
            }],
        };
        let mut base = Vec::new();
        style.paint_symbols(&tile, 0, 0, 0, 4.0, 32.0, 1.0, &mut base);
        let mut hidpi = Vec::new();
        style.paint_symbols(&tile, 0, 0, 0, 4.0, 32.0, 5.0 / 3.0, &mut hidpi);
        let (base, hidpi) = (&base[0], &hidpi[0]);
        let ratio = 5.0 / 3.0;
        let close = |actual: f64, expected: f64| {
            assert!(
                (actual - expected).abs() < 1e-4,
                "{actual} against {expected}"
            );
        };
        close(f64::from(hidpi.size), f64::from(base.size) * ratio);
        close(
            f64::from(hidpi.halo_width_px),
            f64::from(base.halo_width_px) * ratio,
        );
        close(hidpi.padding_px, base.padding_px * ratio);
        close(hidpi.offset.0, base.offset.0 * ratio);
        close(hidpi.offset.1, base.offset.1 * ratio);
        close(
            hidpi.bounds.2 - hidpi.bounds.0,
            (base.bounds.2 - base.bounds.0) * ratio,
        );
        close(
            f64::from(hidpi.glyphs[0].x),
            f64::from(base.glyphs[0].x) * ratio,
        );
    }

    #[test]
    fn a_line_symbol_layer_places_spaced_labels_with_an_angle() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the line label layout is skipped");
            return;
        }
        let style = Style::parse(
            r##"{"layers":[
                {"id":"road","type":"symbol","source-layer":"road",
                 "layout":{"symbol-placement":"line","symbol-spacing":80,
                   "text-field":"{name}","text-size":12,"text-anchor":"center"},
                 "paint":{"text-color":"#000000"}}
            ]}"##,
        )
        .expect("style parses");
        let tile = Tile {
            layers: vec![SourceLayer {
                name: "road".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![SourceValue::String("Main".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Lines(vec![vec![[0.0, 2048.0], [4096.0, 2048.0]]]),
                }],
            }],
        };
        let mut out = Vec::new();
        style.paint_symbols(&tile, 12, 0, 0, 12.0, 8192.0, 1.0, &mut out);
        assert!(
            out.len() >= 2,
            "a 512 px road repeats labels every 80 px, got {}",
            out.len()
        );
        for label in &out {
            assert_eq!(label.text, "Main");
            assert!(
                label.angle.abs() < 1e-9,
                "a horizontal road overflows no turn"
            );
        }
    }
}
