//! The file-backed vector map: `PMTiles` archive, style, projection and tile
//! cache.
//!
//! One archive holds every tile; no tile server, network worker or disk cache
//! sits behind it. Tile parsing and styling newly landed tiles run on the shared
//! Rayon pool, and the frame thread only drains ready tiles and asks for styled
//! primitives. Low zoom levels within the preload budget decode at map open and
//! stay pinned in the cache outside the LRU cap.
//!
//! The map's plane is the Web-Mercator world at zoom zero: 256 units per side,
//! in `f64`. Map zoom follows the `MapLibre` convention, where one tile spans 512
//! pixels at its own level, so the camera scale is `2^(zoom + 1)`. Tile levels
//! are chosen from that zoom, clamped to the archive range, and vectors overzoom
//! cleanly past the archive's deepest level. Geometry and text labels answer
//! separate display lists: [`Map::scene`] draws the styled vectors and
//! [`Map::labels`] places the symbol text across the requested tiles. Label
//! sizes and their pixel metrics multiply by the host window's scale factor, so
//! a `HiDPI` display keeps the style's logical text size.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, Sender},
    },
};

use derive_more::{Display, Error, From};
use kurbo::{Affine, BezPath, PathEl};
use vv_core::wake::Wake;

use crate::{
    draw::Color,
    map_label::{self, Anchor, Label, TextCase},
    mvt::{self, Tile},
    pmtiles::{Archive, PmTilesError},
    scene::{FillRule, GlyphRun, Paint, Primitive, Stroke},
    style::{Style, StyleError},
};

/// The Web-Mercator latitude limit, in degrees.
pub const MAX_LAT: f64 = 85.051_128_779_806_6;

/// The world side at zoom zero, in map units.
pub const WORLD: f64 = 256.0;

/// The credit line the map view paints over the tiles.
pub const ATTRIBUTION_TEXT: &str = "© OpenMapTiles © OpenStreetMap contributors";

/// How many parsed tiles above the preloaded low-zoom set the session keeps.
const TILE_CAP: usize = 256;

/// The deepest zoom level the map preloads when it opens.
const PRELOAD_MAX_ZOOM: u8 = 12;

/// The largest number of low-zoom tiles the map preloads.
const PRELOAD_TILE_BUDGET: usize = 256;

/// The spatial grid cell used to test label rectangle overlap.
const COLLISION_CELL_PX: f64 = 128.0;

/// How far past the archive's deepest tile level the camera may zoom.
const OVERZOOM: f64 = 3.0;

/// Why a map archive could not open.
#[derive(Debug, Display, Error, From)]
pub enum MapError {
    /// The `PMTiles` archive could not be read.
    #[display("{_0}")]
    PmTiles(#[from] PmTilesError),
    /// The style file could not be read.
    #[display("{_0}")]
    Style(#[from] StyleError),
    /// No sidecar style file exists and none was named.
    #[display("no style file found for {_0}; name one with --style")]
    #[from(ignore)]
    MissingStyle(#[error(ignore)] String),
}

/// One slippy tile coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub z: u8,
    pub x: u32,
    pub y: u32,
}

/// The archive center where `g` returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Home {
    /// The camera zoom in style levels.
    pub zoom: f64,
    /// The center, in world-zero units.
    pub center: (f64, f64),
}

/// One completed tile decode.
struct TileMsg {
    key: TileKey,
    /// `None` when the archive holds no tile at that coordinate.
    tile: Result<Option<Tile>, String>,
}

#[derive(Default)]
struct Cache {
    tiles: HashMap<TileKey, Arc<Tile>>,
    order: VecDeque<TileKey>,
    pending: HashSet<TileKey>,
    failed: HashSet<TileKey>,
    missing: HashSet<TileKey>,
    styled_key: Option<StyledKey>,
    styled: HashMap<TileKey, Arc<Styled>>,
}

type TileRect = (f64, f64, f64, f64);
type SourceLabels = (TileKey, Vec<TileRect>);

struct Styled {
    layers: Vec<(usize, Arc<[Primitive]>)>,
    labels: Arc<[Label]>,
}

struct Styles {
    light: Arc<Style>,
    dark: Option<Arc<Style>>,
    dark_active: bool,
    revision: u64,
}

impl Styles {
    fn active(&self) -> Arc<Style> {
        Arc::clone(
            self.dark
                .as_ref()
                .filter(|_| self.dark_active)
                .unwrap_or(&self.light),
        )
    }

    fn active_ref(&self) -> &Style {
        self.dark
            .as_ref()
            .filter(|_| self.dark_active)
            .map_or_else(|| self.light.as_ref(), Arc::as_ref)
    }
}

struct Inner {
    archive: Arc<Archive>,
    styles: Mutex<Styles>,
    min_zoom: u8,
    max_zoom: u8,
    preload_zoom: Option<u8>,
    bounds: (f64, f64, f64, f64),
    home: Home,
    cache: Mutex<Cache>,
    tx: Sender<TileMsg>,
    rx: Mutex<Receiver<TileMsg>>,
    wake: Mutex<Wake>,
}

/// One open local map.
#[derive(Clone)]
pub struct Map {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Map {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Map")
            .field("min_zoom", &self.inner.min_zoom)
            .field("max_zoom", &self.inner.max_zoom)
            .finish_non_exhaustive()
    }
}

impl Map {
    /// Open a `PMTiles` archive and its sidecar style.
    ///
    /// The style is the explicit `style` when given; otherwise the reader looks
    /// for `<archive-stem>.style.json`, then `style.json`, beside the archive,
    /// and falls back to the bundled `OpenMapTiles` style when neither exists.
    ///
    /// # Errors
    ///
    /// The function errors when the archive is not a vector `PMTiles` v3 file, no
    /// style exists, or the style JSON is malformed.
    pub fn open(path: &Path, style: Option<&Path>) -> Result<Self, MapError> {
        let sidecar = if style.is_none() {
            find_style(path)
        } else {
            None
        };
        let using_default = style.is_none() && sidecar.is_none();
        let style_path = match style {
            Some(style) => style.to_path_buf(),
            None => match sidecar {
                Some(sidecar) => sidecar,
                None => default_style_path()
                    .ok_or_else(|| MapError::MissingStyle(path.display().to_string()))?,
            },
        };
        if using_default {
            tracing::info!(style = %style_path.display(), "map default style");
        }
        let archive = Archive::open(path)?;
        let style = Style::open(&style_path)?;
        let dark = if using_default {
            default_dark_style_path().and_then(|path| match Style::open(&path) {
                Ok(style) => Some(Arc::new(style)),
                Err(err) => {
                    tracing::warn!(path = %path.display(), err = %err, "map dark style");
                    None
                }
            })
        } else {
            None
        };
        let header = *archive.header();
        let bounds = if header.max_lon > header.min_lon && header.max_lat > header.min_lat {
            (
                lon_to_world0(header.min_lon),
                lat_to_world0(header.max_lat),
                lon_to_world0(header.max_lon),
                lat_to_world0(header.min_lat),
            )
        } else {
            (0.0, 0.0, WORLD, WORLD)
        };
        let (center_lon, center_lat) = style
            .center()
            .unwrap_or((header.center_lon, header.center_lat));
        let center = (
            lon_to_world0(center_lon).clamp(bounds.0, bounds.2),
            lat_to_world0(center_lat).clamp(bounds.1, bounds.3),
        );
        let min_zoom = f64::from(header.min_zoom);
        let max_zoom = f64::from(header.max_zoom) + OVERZOOM;
        let home_zoom = style
            .zoom()
            .unwrap_or(f64::from(header.center_zoom))
            .clamp(min_zoom, max_zoom);
        let home = Home {
            zoom: home_zoom,
            center,
        };
        let preload_zoom = preload_zoom(bounds, header.min_zoom, header.max_zoom);
        let (tx, rx) = std::sync::mpsc::channel();
        Ok(Self {
            inner: Arc::new(Inner {
                archive: Arc::new(archive),
                styles: Mutex::new(Styles {
                    light: Arc::new(style),
                    dark,
                    dark_active: false,
                    revision: 0,
                }),
                min_zoom: header.min_zoom,
                max_zoom: header.max_zoom,
                preload_zoom,
                bounds,
                home,
                cache: Mutex::new(Cache::default()),
                tx,
                rx: Mutex::new(rx),
                wake: Mutex::new(Wake::default()),
            }),
        })
    }

    /// Install the host callback the tile workers call when a decode lands.
    pub fn set_wake(&self, wake: Wake) {
        if let Ok(mut slot) = self.inner.wake.lock() {
            *slot = wake;
        }
    }

    /// Decode and pin the low-zoom levels the archive bounds allow.
    ///
    /// Whole levels load from the archive floor up to the deepest one whose
    /// bounding tile count fits [`PRELOAD_TILE_BUDGET`], never past
    /// [`PRELOAD_MAX_ZOOM`]. The pinned tiles stay in the cache while newer
    /// tiles age out, so a zoom out finds an ancestor already on screen.
    pub fn preload_low_zoom(&self) {
        let Some(top) = self.inner.preload_zoom else {
            return;
        };
        let mut keys = Vec::new();
        for z in self.inner.min_zoom..=top {
            let (x0, x1, y0, y1) = tile_bounds(self.inner.bounds, z);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    keys.push(TileKey { z, x, y });
                }
            }
        }
        self.request(&keys);
    }

    /// The smallest and largest camera zoom this map allows.
    #[must_use]
    pub fn zoom_range(&self) -> (f64, f64) {
        (
            f64::from(self.inner.min_zoom),
            f64::from(self.inner.max_zoom) + OVERZOOM,
        )
    }

    /// The tile zoom of the archive, clamped for a camera zoom.
    #[must_use]
    pub fn tile_zoom(&self, zoom: f64) -> u8 {
        let floored = zoom.floor().clamp(
            f64::from(self.inner.min_zoom),
            f64::from(self.inner.max_zoom),
        );
        floor_to_u8(floored).unwrap_or(self.inner.min_zoom)
    }

    /// The archive bounds in world-zero units: `(x0, y0, x1, y1)`.
    #[must_use]
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        self.inner.bounds
    }

    /// The archive home position.
    #[must_use]
    pub fn home(&self) -> Home {
        self.inner.home
    }

    /// Switch the bundled default style to its dark variant, or back.
    ///
    /// An explicit style or archive sidecar is never changed, and a build with
    /// no bundled dark variant answers `false`. A real switch drops the styled
    /// tile cache and bumps the style revision; decoded tiles and the camera
    /// stay.
    pub fn set_dark(&self, dark: bool) -> bool {
        let Ok(mut styles) = self.inner.styles.lock() else {
            return false;
        };
        if styles.dark.is_none() || styles.dark_active == dark {
            return false;
        }
        styles.dark_active = dark;
        styles.revision = styles.revision.wrapping_add(1);
        drop(styles);
        if let Ok(mut cache) = self.inner.cache.lock() {
            cache.styled_key = None;
            cache.styled.clear();
        }
        tracing::debug!(dark, "map dark style");
        true
    }

    /// The background color at `zoom`.
    #[must_use]
    pub fn background(&self, zoom: f64) -> Color {
        let Ok(styles) = self.inner.styles.lock() else {
            return Color::new(0x1a, 0x1a, 0x1a, 0xff);
        };
        styles.active_ref().background(zoom)
    }

    /// Latitude and longitude, in degrees, of a world-zero point.
    #[must_use]
    pub fn latlon(point: (f64, f64)) -> (f64, f64) {
        (world0_to_lat(point.1), world0_to_lon(point.0))
    }

    /// Ask for the tiles the frame needs, and their ancestors down to the
    /// archive's shallowest level.
    ///
    /// The ancestors are what a frame draws while a new zoom level's tiles
    /// decode, so a zoom or a pan never leaves a tile-shaped hole. A tile already
    /// cached, pending or failed is not asked for again.
    pub fn request(&self, keys: &[TileKey]) {
        let min_zoom = self.inner.min_zoom;
        let mut ready = Vec::new();
        if let Ok(mut cache) = self.inner.cache.lock() {
            for key in keys {
                let mut current = *key;
                loop {
                    if !cache.tiles.contains_key(&current)
                        && !cache.pending.contains(&current)
                        && !cache.failed.contains(&current)
                        && !cache.missing.contains(&current)
                    {
                        cache.pending.insert(current);
                        ready.push(current);
                    }
                    if current.z <= min_zoom {
                        break;
                    }
                    current = TileKey {
                        z: current.z - 1,
                        x: current.x / 2,
                        y: current.y / 2,
                    };
                }
            }
        }
        for key in ready {
            let inner = Arc::clone(&self.inner);
            rayon::spawn(move || {
                let tile = match inner.archive.tile(key.z, key.x, key.y) {
                    Ok(Some(bytes)) => mvt::decode(&bytes).map(Some).map_err(|err| err.to_string()),
                    Ok(None) => Ok(None),
                    Err(err) => Err(err.to_string()),
                };
                let _ = inner.tx.send(TileMsg { key, tile });
                if let Ok(wake) = inner.wake.lock() {
                    wake.wake();
                }
            });
        }
    }

    /// Move finished decodes into the cache, answering whether anything new
    /// landed.
    pub fn poll(&self) -> bool {
        let mut messages = Vec::new();
        if let Ok(rx) = self.inner.rx.lock() {
            while let Ok(message) = rx.try_recv() {
                messages.push(message);
            }
        }
        if messages.is_empty() {
            return false;
        }
        let Ok(mut cache) = self.inner.cache.lock() else {
            return false;
        };
        let mut changed = false;
        for TileMsg { key, tile } in messages {
            cache.pending.remove(&key);
            match tile {
                Ok(Some(tile)) => {
                    let tile = Arc::new(tile);
                    cache.tiles.insert(key, tile);
                    let pinned = is_preloaded_tile(
                        self.inner.bounds,
                        self.inner.min_zoom,
                        self.inner.preload_zoom,
                        key,
                    );
                    if !pinned {
                        cache.order.push_back(key);
                        while cache.order.len() > TILE_CAP {
                            let Some(old) = cache.order.pop_front() else {
                                break;
                            };
                            cache.tiles.remove(&old);
                            cache.styled.remove(&old);
                        }
                    }
                    changed = true;
                }
                Ok(None) => {
                    cache.missing.insert(key);
                }
                Err(err) => {
                    tracing::warn!(tile = ?key, err = %err, "map tile");
                    cache.failed.insert(key);
                }
            }
        }
        changed
    }

    /// Combine the styled primitives of `keys` into one list local to `origin`.
    ///
    /// Style layers run in style order across every ready tile, and each requested
    /// tile's ink is clipped to its own extent so buffer strips of neighbouring
    /// tiles never overlap or double their alpha. A tile that is not ready yet
    /// paints cached descendants that cover it whole, else its nearest cached
    /// ancestor, or any partial cached descendants when no ancestor is cached, so
    /// a zoom level change keeps the old level on screen until the new tiles land.
    /// Several requested tiles that share one ancestor emit that ancestor once,
    /// clipped to the union of their extents.
    ///
    /// Paths are rebased into coordinates local to `origin` instead of carrying
    /// a world-zero translation in their transform: `vello` casts path points to
    /// `f32` before applying a transform, and world coordinates near 133 snap to
    /// several screen pixels at a deep zoom.
    #[must_use]
    pub fn scene(
        &self,
        keys: &[TileKey],
        zoom: f64,
        origin: (f64, f64),
        pixel_ratio: f64,
    ) -> Arc<[Primitive]> {
        let mut groups: Vec<(TileKey, BezPath)> = Vec::new();
        let mut by_source: HashMap<TileKey, usize> = HashMap::new();
        for key in keys {
            for (source, rect) in self.resolve(*key) {
                let slot = if let Some(&slot) = by_source.get(&source) {
                    slot
                } else {
                    let slot = groups.len();
                    groups.push((source, BezPath::new()));
                    by_source.insert(source, slot);
                    slot
                };
                let x0 = rect.0 - origin.0;
                let y0 = rect.1 - origin.1;
                let x1 = rect.2 - origin.0;
                let y1 = rect.3 - origin.1;
                let clip = &mut groups[slot].1;
                clip.move_to((x0, y0));
                clip.line_to((x1, y0));
                clip.line_to((x1, y1));
                clip.line_to((x0, y1));
                clip.close_path();
            }
        }
        let sources: Vec<TileKey> = groups.iter().map(|(source, _)| *source).collect();
        self.prefetch_styled(&sources, zoom, pixel_ratio, origin);
        let mut tiles = Vec::new();
        for (source, clip) in groups {
            if let Some(styled) = self.styled_layers(source, zoom, pixel_ratio, origin) {
                tiles.push((clip, styled));
            }
        }
        let layer_count = self
            .inner
            .styles
            .lock()
            .map_or(0, |styles| styles.active_ref().layer_count());
        let background = crate::world::enabled().then(|| self.background(zoom));
        let mut out = background.map_or_else(Vec::new, |background| {
            crate::world::backdrop(self.inner.bounds, zoom, origin, background)
        });
        for layer_index in 0..layer_count {
            for (clip, styled) in &tiles {
                let Some((_, primitives)) = styled
                    .layers
                    .iter()
                    .find(|(index, _)| *index == layer_index)
                else {
                    continue;
                };
                out.push(Primitive::PushClip {
                    path: clip.clone(),
                    transform: Affine::IDENTITY,
                    fill_rule: FillRule::NonZero,
                });
                out.extend(primitives.iter().cloned());
                out.push(Primitive::PopClip);
            }
        }
        if let Some(background) = background {
            out.extend(crate::world::marker(
                self.inner.bounds,
                zoom,
                origin,
                background,
            ));
        }
        Arc::from(out)
    }

    /// Place and emit the text labels of `keys`, rebased into `origin`-local
    /// coordinates and kept upright against a map rotated by `angle_deg`.
    ///
    /// Labels are resolved across all requested tiles before collision runs, so
    /// two labels from neighbouring tiles reject each other. Only labels whose
    /// screen box meets `visible`, the world-zero box the window reaches, are
    /// kept, so the overscan of the requested tile range never bills the label
    /// pass past the display budget. Later style layers win placement, and
    /// glyphs get an inverse map rotation around their own anchor so the map
    /// turns under upright text.
    #[must_use]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn labels(
        &self,
        keys: &[TileKey],
        zoom: f64,
        origin: (f64, f64),
        angle_deg: f32,
        visible: (f64, f64, f64, f64),
        pixel_ratio: f64,
    ) -> Arc<[Primitive]> {
        let mut groups: Vec<SourceLabels> = Vec::new();
        let mut by_source: HashMap<TileKey, usize> = HashMap::new();
        for key in keys {
            for (source, rect) in self.resolve(*key) {
                let slot = if let Some(&slot) = by_source.get(&source) {
                    slot
                } else {
                    let slot = groups.len();
                    groups.push((source, Vec::new()));
                    by_source.insert(source, slot);
                    slot
                };
                groups[slot].1.push(rect);
            }
        }
        let mut sources = Vec::new();
        for (source, extents) in groups {
            if let Some(styled) = self.styled_layers(source, zoom, pixel_ratio, origin) {
                sources.push((styled, extents));
            }
        }
        let scale = 2_f64.powf(zoom + 1.0);
        if !(scale.is_finite() && scale > 0.0) {
            return Arc::from(Vec::new());
        }
        let angle_rad = f64::from(angle_deg).to_radians();
        let visible = world_rect_to_screen(visible, origin, scale, angle_rad);
        let world_labels = if crate::world::labels_enabled(self.inner.bounds) {
            crate::world::labels(self.inner.bounds, zoom, self.background(zoom), pixel_ratio)
        } else {
            Vec::new()
        };
        let mut candidates: Vec<(&Label, TileRect)> = Vec::new();
        for (styled, extents) in &sources {
            for label in styled.labels.iter() {
                let anchor = label.anchor;
                if !extents.iter().any(|rect| {
                    anchor.0 >= rect.0
                        && anchor.0 <= rect.2
                        && anchor.1 >= rect.1
                        && anchor.1 <= rect.3
                }) {
                    continue;
                }
                let rect = label_screen_rect(label, origin, scale, angle_rad);
                if rect.0 <= visible.2
                    && visible.0 <= rect.2
                    && rect.1 <= visible.3
                    && visible.1 <= rect.3
                {
                    candidates.push((label, rect));
                }
            }
        }
        for label in &world_labels {
            let rect = label_screen_rect(label, origin, scale, angle_rad);
            if rect.0 <= visible.2
                && visible.0 <= rect.2
                && rect.1 <= visible.3
                && visible.1 <= rect.3
            {
                candidates.push((label, rect));
            }
        }
        if candidates.is_empty() {
            return Arc::from(Vec::new());
        }
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| {
            let left = candidates[a].0;
            let right = candidates[b].0;
            right
                .layer_order
                .total_cmp(&left.layer_order)
                .then_with(|| left.sort_key.total_cmp(&right.sort_key))
                .then_with(|| a.cmp(&b))
        });
        let mut placed: Vec<&Label> = Vec::new();
        let mut rects: Vec<TileRect> = Vec::new();
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut dedupe: HashSet<(&str, i64, i64, u64)> = HashSet::new();
        for index in order {
            let (label, rect) = candidates[index];
            let key = (
                label.text.as_str(),
                (label.anchor.0 * 1e5).round() as i64,
                (label.anchor.1 * 1e5).round() as i64,
                label.layer_order.to_bits(),
            );
            if !dedupe.insert(key) {
                continue;
            }
            if grid_overlaps(rect, &rects, &cells) {
                continue;
            }
            let slot = rects.len();
            rects.push(rect);
            grid_insert(rect, slot, &mut cells);
            placed.push(label);
        }
        let mut out = Vec::with_capacity(placed.len() * 2);
        for label in placed.into_iter().rev() {
            emit_label(label, origin, scale, angle_rad, &mut out);
        }
        Arc::from(out)
    }

    /// The cached tiles whose geometry stands in for `key`, each with the
    /// world-zero rectangle its ink is clipped to.
    ///
    /// The exact tile wins. Otherwise cached descendants that cover the whole
    /// extent replace the tile. When they cover only part of it, the nearest
    /// cached ancestor still covers the tile whole; without one, the cached
    /// descendants paint their own extents and leave the rest to the pending
    /// tile.
    fn resolve(&self, key: TileKey) -> Vec<(TileKey, TileRect)> {
        let Ok(cache) = self.inner.cache.lock() else {
            return Vec::new();
        };
        if cache.tiles.contains_key(&key) {
            return vec![(key, tile_rect(key))];
        }
        let descendants = cached_descendants(&cache, key);
        if !descendants.is_empty() && descendants_cover(&descendants, key) {
            return descendants
                .into_iter()
                .map(|child| (child, tile_rect(child)))
                .collect();
        }
        let mut z = key.z;
        let mut x = key.x;
        let mut y = key.y;
        while z > self.inner.min_zoom {
            z -= 1;
            x /= 2;
            y /= 2;
            let ancestor = TileKey { z, x, y };
            if cache.tiles.contains_key(&ancestor) {
                return vec![(ancestor, tile_rect(key))];
            }
        }
        descendants
            .into_iter()
            .map(|child| (child, tile_rect(child)))
            .collect()
    }

    fn prefetch_styled(&self, keys: &[TileKey], zoom: f64, pixel_ratio: f64, origin: (f64, f64)) {
        let Ok(styles) = self.inner.styles.lock() else {
            return;
        };
        let revision = styles.revision;
        let style = styles.active();
        drop(styles);
        let styled_key = styled_key(revision, zoom, pixel_ratio, origin);
        let mut missing = Vec::new();
        {
            let Ok(mut cache) = self.inner.cache.lock() else {
                return;
            };
            if cache.styled_key != Some(styled_key) {
                cache.styled_key = Some(styled_key);
                cache.styled.clear();
            }
            for key in keys {
                if cache.styled.contains_key(key) {
                    continue;
                }
                if let Some(tile) = cache.tiles.get(key) {
                    missing.push((*key, Arc::clone(tile)));
                }
            }
        }
        if missing.is_empty() {
            return;
        }
        let scale = 2_f64.powf(zoom + 1.0);
        // One tile stays here; a pan usually lands a handful at once, and those
        // paint across the pool instead of serially on the scene worker.
        let painted: Vec<(TileKey, Arc<Styled>)> = if missing.len() == 1 {
            let (key, tile) = missing.pop().expect("one missing tile");
            let styled = style_tile(&style, &tile, key, zoom, scale, pixel_ratio, origin);
            vec![(key, Arc::new(styled))]
        } else {
            use rayon::prelude::*;
            missing
                .into_par_iter()
                .map(|(key, tile)| {
                    let styled = style_tile(&style, &tile, key, zoom, scale, pixel_ratio, origin);
                    (key, Arc::new(styled))
                })
                .collect()
        };
        if let Ok(mut cache) = self.inner.cache.lock()
            && cache.styled_key == Some(styled_key)
        {
            for (key, styled) in painted {
                // A tile evicted while it styled drops its styled entry with it.
                if cache.tiles.contains_key(&key) {
                    cache.styled.insert(key, styled);
                }
            }
        }
    }

    fn styled_layers(
        &self,
        key: TileKey,
        zoom: f64,
        pixel_ratio: f64,
        origin: (f64, f64),
    ) -> Option<Arc<Styled>> {
        let (revision, style) = {
            let styles = self.inner.styles.lock().ok()?;
            (styles.revision, styles.active())
        };
        let styled_key = styled_key(revision, zoom, pixel_ratio, origin);
        {
            let cache = self.inner.cache.lock().ok()?;
            if cache.styled_key == Some(styled_key)
                && let Some(styled) = cache.styled.get(&key)
            {
                return Some(Arc::clone(styled));
            }
        }
        let tile = {
            let cache = self.inner.cache.lock().ok()?;
            Arc::clone(cache.tiles.get(&key)?)
        };
        let scale = 2_f64.powf(zoom + 1.0);
        let styled = Arc::new(style_tile(
            &style,
            &tile,
            key,
            zoom,
            scale,
            pixel_ratio,
            origin,
        ));
        let mut cache = self.inner.cache.lock().ok()?;
        if cache.styled_key != Some(styled_key) {
            cache.styled_key = Some(styled_key);
            cache.styled.clear();
        }
        cache.styled.insert(key, Arc::clone(&styled));
        Some(styled)
    }
}

fn tile_rect(key: TileKey) -> TileRect {
    let span = 256.0 / 2_f64.powi(i32::from(key.z));
    let x0 = f64::from(key.x) * span;
    let y0 = f64::from(key.y) * span;
    (x0, y0, x0 + span, y0 + span)
}

fn ancestor_at(key: TileKey, z: u8) -> TileKey {
    let shift = u32::from(key.z - z);
    TileKey {
        z,
        x: key.x >> shift,
        y: key.y >> shift,
    }
}

fn cached_descendants(cache: &Cache, key: TileKey) -> Vec<TileKey> {
    let mut candidates: Vec<TileKey> = cache
        .tiles
        .keys()
        .copied()
        .filter(|tile| tile.z > key.z && ancestor_at(*tile, key.z) == key)
        .collect();
    candidates.sort_unstable_by_key(|tile| (tile.z, tile.y, tile.x));
    let mut selected: Vec<TileKey> = Vec::new();
    for tile in candidates {
        let covered = selected
            .iter()
            .any(|chosen| chosen.z < tile.z && ancestor_at(tile, chosen.z) == *chosen);
        if !covered {
            selected.push(tile);
        }
    }
    selected
}

fn descendants_cover(descendants: &[TileKey], key: TileKey) -> bool {
    let (x0, y0, x1, y1) = tile_rect(key);
    let area = (x1 - x0) * (y1 - y0);
    let covered: f64 = descendants
        .iter()
        .map(|child| {
            let (x0, y0, x1, y1) = tile_rect(*child);
            (x1 - x0) * (y1 - y0)
        })
        .sum();
    (covered - area).abs() <= area * 1e-9
}

fn tile_bounds(bounds: TileRect, z: u8) -> (u32, u32, u32, u32) {
    let side = 1_u32 << z;
    let coord = |value: f64| -> u32 {
        let scaled = (value.clamp(0.0, WORLD) / WORLD) * f64::from(side);
        scaled.floor().clamp(0.0, f64::from(side - 1)) as u32
    };
    let x0 = coord(bounds.0);
    let x1 = coord(bounds.2);
    let y0 = coord(bounds.1);
    let y1 = coord(bounds.3);
    (x0, x1, y0, y1)
}

fn is_preloaded_tile(
    bounds: TileRect,
    min_zoom: u8,
    preload_zoom: Option<u8>,
    key: TileKey,
) -> bool {
    let Some(top) = preload_zoom else {
        return false;
    };
    if key.z < min_zoom || key.z > top {
        return false;
    }
    let (x0, x1, y0, y1) = tile_bounds(bounds, key.z);
    x0 <= key.x && key.x <= x1 && y0 <= key.y && key.y <= y1
}

fn preload_zoom(bounds: TileRect, min_zoom: u8, max_zoom: u8) -> Option<u8> {
    let top = max_zoom.min(PRELOAD_MAX_ZOOM);
    let mut total = 0_u64;
    let mut chosen = None;
    for z in min_zoom..=top {
        let (x0, x1, y0, y1) = tile_bounds(bounds, z);
        let count = u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1);
        let Some(next) = total.checked_add(count) else {
            break;
        };
        if next > PRELOAD_TILE_BUDGET as u64 {
            break;
        }
        total = next;
        chosen = Some(z);
    }
    chosen
}

type StyledKey = (u64, u64, u64, u64, u64);

fn styled_key(revision: u64, zoom: f64, pixel_ratio: f64, origin: (f64, f64)) -> StyledKey {
    (
        revision,
        zoom.to_bits(),
        pixel_ratio.to_bits(),
        origin.0.to_bits(),
        origin.1.to_bits(),
    )
}

fn style_tile(
    style: &Style,
    tile: &Tile,
    key: TileKey,
    zoom: f64,
    scale: f64,
    pixel_ratio: f64,
    origin: (f64, f64),
) -> Styled {
    let mut layers = Vec::new();
    for index in 0..style.layer_count() {
        let mut primitives = Vec::new();
        style.paint_tile_layer(
            index,
            tile,
            key.z,
            key.x,
            key.y,
            zoom,
            scale,
            &mut primitives,
        );
        if !primitives.is_empty() {
            let local: Vec<Primitive> = primitives
                .iter()
                .map(|primitive| local_primitive(primitive, origin))
                .collect();
            layers.push((index, Arc::from(local)));
        }
    }
    let mut labels = Vec::new();
    style.paint_symbols(
        tile,
        key.z,
        key.x,
        key.y,
        zoom,
        scale,
        pixel_ratio,
        &mut labels,
    );
    Styled {
        layers,
        labels: Arc::from(labels),
    }
}

fn upright_angle(mut angle: f64) -> f64 {
    let turn = std::f64::consts::TAU;
    angle = angle.rem_euclid(turn);
    if angle > std::f64::consts::PI {
        angle -= turn;
    }
    if angle > std::f64::consts::FRAC_PI_2 {
        angle -= std::f64::consts::PI;
    } else if angle <= -std::f64::consts::FRAC_PI_2 {
        angle += std::f64::consts::PI;
    }
    angle
}

fn label_screen_angle(label: &Label, map_angle: f64) -> f64 {
    if label.follow_line {
        upright_angle(label.angle + map_angle)
    } else {
        0.0
    }
}

fn world_rect_to_screen(
    rect: TileRect,
    origin: (f64, f64),
    scale: f64,
    map_angle: f64,
) -> TileRect {
    let (sin, cos) = map_angle.sin_cos();
    let corners = [
        (rect.0, rect.1),
        (rect.2, rect.1),
        (rect.2, rect.3),
        (rect.0, rect.3),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (x, y) in corners {
        let local_x = x - origin.0;
        let local_y = y - origin.1;
        let px = (local_x * cos - local_y * sin) * scale;
        let py = (local_x * sin + local_y * cos) * scale;
        min_x = min_x.min(px);
        min_y = min_y.min(py);
        max_x = max_x.max(px);
        max_y = max_y.max(py);
    }
    (min_x, min_y, max_x, max_y)
}

fn label_screen_rect(label: &Label, origin: (f64, f64), scale: f64, map_angle: f64) -> TileRect {
    let (sin, cos) = map_angle.sin_cos();
    let local_x = label.anchor.0 - origin.0;
    let local_y = label.anchor.1 - origin.1;
    let anchor_x = (local_x * cos - local_y * sin) * scale;
    let anchor_y = (local_x * sin + local_y * cos) * scale;
    let (sin_t, cos_t) = label_screen_angle(label, map_angle).sin_cos();
    let (x0, y0, x1, y1) = label.bounds;
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (x, y) in corners {
        let rotated_x = x * cos_t - y * sin_t;
        let rotated_y = x * sin_t + y * cos_t;
        let px = anchor_x + label.offset.0 + rotated_x;
        let py = anchor_y + label.offset.1 + rotated_y;
        min_x = min_x.min(px);
        min_y = min_y.min(py);
        max_x = max_x.max(px);
        max_y = max_y.max(py);
    }
    let halo = if label.halo.is_some() {
        f64::from(label.halo_width_px)
    } else {
        0.0
    };
    let pad = label.padding_px + halo;
    (min_x - pad, min_y - pad, max_x + pad, max_y + pad)
}

fn grid_bounds(rect: TileRect) -> ((i64, i64), (i64, i64)) {
    let to_cell = |value: f64| (value / COLLISION_CELL_PX).floor() as i64;
    (
        (to_cell(rect.0), to_cell(rect.1)),
        (to_cell(rect.2), to_cell(rect.3)),
    )
}

fn grid_insert(rect: TileRect, index: usize, cells: &mut HashMap<(i64, i64), Vec<usize>>) {
    let ((x0, y0), (x1, y1)) = grid_bounds(rect);
    for y in y0..=y1 {
        for x in x0..=x1 {
            cells.entry((x, y)).or_default().push(index);
        }
    }
}

fn grid_overlaps(
    rect: TileRect,
    placed: &[TileRect],
    cells: &HashMap<(i64, i64), Vec<usize>>,
) -> bool {
    let ((x0, y0), (x1, y1)) = grid_bounds(rect);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let Some(indices) = cells.get(&(x, y)) else {
                continue;
            };
            for &index in indices {
                let other = placed[index];
                if other.0 <= rect.2 && rect.0 <= other.2 && other.1 <= rect.3 && rect.1 <= other.3
                {
                    return true;
                }
            }
        }
    }
    false
}

fn emit_label(
    label: &Label,
    origin: (f64, f64),
    scale: f64,
    map_angle: f64,
    out: &mut Vec<Primitive>,
) {
    let anchor = (label.anchor.0 - origin.0, label.anchor.1 - origin.1);
    let run = || GlyphRun {
        font: Arc::clone(&label.font),
        face: label.face,
        size: label.size,
        glyphs: Arc::clone(&label.glyphs),
    };
    let transform = |dx_px: f64, dy_px: f64| {
        let offset = (label.offset.0 + dx_px, label.offset.1 + dy_px);
        let screen_angle = label_screen_angle(label, map_angle);
        Affine::translate(anchor)
            * Affine::rotate(-map_angle)
            * Affine::scale(1.0 / scale)
            * Affine::translate(offset)
            * Affine::rotate(screen_angle)
    };
    if let Some(halo) = label.halo {
        let radius = f64::from(label.halo_width_px);
        let diagonal = std::f64::consts::FRAC_1_SQRT_2 * radius;
        let directions = [
            (radius, 0.0),
            (-radius, 0.0),
            (0.0, radius),
            (0.0, -radius),
            (diagonal, diagonal),
            (-diagonal, diagonal),
            (diagonal, -diagonal),
            (-diagonal, -diagonal),
        ];
        for (dx, dy) in directions {
            out.push(Primitive::Glyphs {
                run: run(),
                transform: transform(dx, dy),
                paint: Paint::Solid(halo),
            });
        }
    }
    out.push(Primitive::Glyphs {
        run: run(),
        transform: transform(0.0, 0.0),
        paint: Paint::Solid(label.color),
    });
}

/// Rebase one styled primitive from world-zero units into `origin`-local ones.
///
/// The style painter answers identity-transformed paths in world coordinates.
/// Translating their points directly keeps the shape coordinates small, so the
/// renderer's `f32` path conversion has sub-pixel precision at a deep zoom.
pub(crate) fn local_primitive(primitive: &Primitive, origin: (f64, f64)) -> Primitive {
    let translate = Affine::translate((-origin.0, -origin.1));
    match primitive {
        Primitive::Path {
            path,
            transform,
            fill,
            fill_rule,
            stroke,
        } if *transform == Affine::IDENTITY => Primitive::Path {
            path: Arc::new(translated_path(path, -origin.0, -origin.1)),
            transform: *transform,
            fill: fill.as_ref().map(|paint| paint.placed(translate)),
            fill_rule: *fill_rule,
            stroke: stroke.as_ref().map(|outline| Stroke {
                style: outline.style.clone(),
                paint: outline.paint.placed(translate),
            }),
        },
        Primitive::PushClip {
            path,
            transform,
            fill_rule,
        } if *transform == Affine::IDENTITY => Primitive::PushClip {
            path: translated_path(path, -origin.0, -origin.1),
            transform: *transform,
            fill_rule: *fill_rule,
        },
        Primitive::Rect { rect, paint } => Primitive::Path {
            path: Arc::new(translated_path(
                &kurbo::Shape::to_path(rect, 0.1),
                -origin.0,
                -origin.1,
            )),
            transform: Affine::IDENTITY,
            fill: Some(paint.placed(translate)),
            fill_rule: FillRule::NonZero,
            stroke: None,
        },
        Primitive::Path { .. }
        | Primitive::Image { .. }
        | Primitive::Glyphs { .. }
        | Primitive::PushClip { .. }
        | Primitive::PopClip
        | Primitive::PushLayer { .. }
        | Primitive::PopLayer => primitive.placed(translate),
    }
}

pub(crate) fn translated_path(path: &BezPath, dx: f64, dy: f64) -> BezPath {
    let shift = Affine::translate((dx, dy));
    let mut out = BezPath::new();
    for element in path.elements() {
        match *element {
            PathEl::MoveTo(point) => out.move_to(shift * point),
            PathEl::LineTo(point) => out.line_to(shift * point),
            PathEl::QuadTo(control, end) => out.quad_to(shift * control, shift * end),
            PathEl::CurveTo(a, b, end) => out.curve_to(shift * a, shift * b, shift * end),
            PathEl::ClosePath => out.close_path(),
        }
    }
    out
}

const DEFAULT_STYLE: Option<&str> = option_env!("VV_DEFAULT_STYLE");
const DEFAULT_DARK_STYLE: Option<&str> = option_env!("VV_DEFAULT_DARK_STYLE");

fn baked_style_path(path: Option<&str>) -> Option<PathBuf> {
    let path = PathBuf::from(path?);
    path.is_file().then_some(path)
}

/// The style the viewer falls back to when the archive carries none.
///
/// The packaged build bakes the store path in through `VV_DEFAULT_STYLE`; a
/// direct build bakes the same variable when set at compile time, or has no
/// fallback.
pub(crate) fn default_style_path() -> Option<PathBuf> {
    baked_style_path(DEFAULT_STYLE)
}

/// The dark naysayer variant of the bundled style, toggled with `Shift+T`.
pub(crate) fn default_dark_style_path() -> Option<PathBuf> {
    baked_style_path(DEFAULT_DARK_STYLE)
}

/// Lay out a screen-space text label for the map overlay.
///
/// The list is in window pixels with its anchor at the bottom-left of the text
/// box, so an identity frame places it directly; halo offsets use the same
/// pixel space. The host sans-serif face resolves the run, and `None` answers
/// when no face resolves or the text has no glyphs.
#[must_use]
pub fn screen_label(
    text: &str,
    size_px: f64,
    color: Color,
    halo: Option<(Color, f64)>,
) -> Option<Arc<[Primitive]>> {
    let font = map_label::resolve_font_stack(&[])?;
    let layout = map_label::layout_text(
        &font,
        text,
        size_px,
        f64::INFINITY,
        1.2,
        0.0,
        Anchor::BottomLeft,
        TextCase::None,
    )?;
    let run = || GlyphRun {
        font: Arc::clone(&font.bytes),
        face: font.face,
        size: layout.size,
        glyphs: Arc::clone(&layout.glyphs),
    };
    let mut out = Vec::new();
    if let Some((halo_color, radius)) = halo.filter(|(_, width)| width.is_finite() && *width > 0.0)
    {
        let diagonal = std::f64::consts::FRAC_1_SQRT_2 * radius;
        for (dx, dy) in [
            (radius, 0.0),
            (-radius, 0.0),
            (0.0, radius),
            (0.0, -radius),
            (diagonal, diagonal),
            (-diagonal, diagonal),
            (diagonal, -diagonal),
            (-diagonal, -diagonal),
        ] {
            out.push(Primitive::Glyphs {
                run: run(),
                transform: Affine::translate((dx, dy)),
                paint: Paint::Solid(halo_color),
            });
        }
    }
    out.push(Primitive::Glyphs {
        run: run(),
        transform: Affine::IDENTITY,
        paint: Paint::Solid(color),
    });
    Some(Arc::from(out))
}

fn find_style(path: &Path) -> Option<PathBuf> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path.file_stem()?.to_str()?;
    let named = dir.join(format!("{stem}.style.json"));
    if named.is_file() {
        return Some(named);
    }
    let common = dir.join("style.json");
    common.is_file().then_some(common)
}

fn floor_to_u8(value: f64) -> Option<u8> {
    if !value.is_finite() || !(0.0..=255.0).contains(&value) {
        return None;
    }
    Some(value.floor() as u8)
}

/// The world-zero x of a longitude in degrees.
#[must_use]
pub fn lon_to_world0(lon: f64) -> f64 {
    WORLD * (lon + 180.0) / 360.0
}

/// The world-zero y of a latitude in degrees.
#[must_use]
pub fn lat_to_world0(lat: f64) -> f64 {
    let lat = lat.clamp(-MAX_LAT, MAX_LAT).to_radians();
    WORLD * (1.0 - (lat.tan() + 1.0 / lat.cos()).ln() / std::f64::consts::PI) / 2.0
}

/// The longitude in degrees of a world-zero x.
#[must_use]
pub fn world0_to_lon(x: f64) -> f64 {
    x / WORLD * 360.0 - 180.0
}

/// The latitude in degrees of a world-zero y.
#[must_use]
pub fn world0_to_lat(y: f64) -> f64 {
    (std::f64::consts::PI * (1.0 - 2.0 * y / WORLD))
        .sinh()
        .atan()
        .to_degrees()
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use std::{fs, io::Write as _};

    use super::*;
    use crate::{
        mvt::{Feature, Geometry, Layer as MvtLayer, Value as MvtValue},
        scene::{Paint, Spread, Stop},
    };

    fn test_map() -> (tempfile::TempDir, Map) {
        test_map_with_style(
            r##"{"layers":[{"id":"land","type":"fill","source-layer":"land","paint":{"fill-color":"#00ff00"}}]}"##,
        )
    }

    fn test_map_with_style(style_text: &str) -> (tempfile::TempDir, Map) {
        fn varint(out: &mut Vec<u8>, mut value: u64) {
            while value >= 0x80 {
                out.push((value as u8 & 0x7f) | 0x80);
                value >>= 7;
            }
            out.push(value as u8);
        }

        let dir = tempfile::tempdir().expect("temp dir");
        let mut root = Vec::new();
        varint(&mut root, 1);
        varint(&mut root, 0);
        varint(&mut root, 1);
        varint(&mut root, 0);
        varint(&mut root, 1);
        let mut header = [0_u8; 127];
        header[..7].copy_from_slice(b"PMTiles");
        header[7] = 3;
        header[8..16].copy_from_slice(&127_u64.to_le_bytes());
        header[16..24].copy_from_slice(&(root.len() as u64).to_le_bytes());
        header[56..64].copy_from_slice(&((127 + root.len()) as u64).to_le_bytes());
        header[64..72].copy_from_slice(&0_u64.to_le_bytes());
        header[96] = 1;
        header[97] = 1;
        header[98] = 1;
        header[99] = 1;
        header[100] = 0;
        header[101] = 2;
        header[102..106].copy_from_slice(&(-1_800_000_000_i32).to_le_bytes());
        header[106..110].copy_from_slice(&(-850_000_000_i32).to_le_bytes());
        header[110..114].copy_from_slice(&1_800_000_000_i32.to_le_bytes());
        header[114..118].copy_from_slice(&850_000_000_i32.to_le_bytes());
        header[118] = 1;
        let mut archive = header.to_vec();
        archive.extend_from_slice(&root);
        let path = dir.path().join("test.pmtiles");
        let mut file = fs::File::create(&path).expect("create archive");
        file.write_all(&archive).expect("write archive");
        let style = dir.path().join("test.style.json");
        fs::write(&style, style_text).expect("write style");
        let map = Map::open(&path, Some(&style)).expect("map opens");
        (dir, map)
    }

    fn land_tile() -> Tile {
        Tile {
            layers: vec![MvtLayer {
                name: "land".to_owned(),
                extent: 4096,
                keys: Vec::new(),
                values: Vec::new(),
                features: vec![Feature {
                    tags: Vec::new(),
                    geometry: Geometry::Polygons(vec![vec![
                        [0.0, 0.0],
                        [4096.0, 0.0],
                        [4096.0, 4096.0],
                    ]]),
                }],
            }],
        }
    }

    fn gradient(from: (f64, f64), to: (f64, f64)) -> Paint {
        let stops: Arc<[Stop]> = Arc::from([
            Stop {
                offset: 0.0,
                color: Color::new(255, 0, 0, 255),
            },
            Stop {
                offset: 1.0,
                color: Color::new(0, 0, 255, 255),
            },
        ]);
        Paint::Linear {
            from,
            to,
            stops,
            spread: Spread::Pad,
        }
    }

    fn assert_close(actual: kurbo::Point, expected: (f64, f64)) {
        assert!((actual.x - expected.0).abs() < 1e-12);
        assert!((actual.y - expected.1).abs() < 1e-12);
    }

    fn assert_gradient(
        paint: Option<&Paint>,
        origin: (f64, f64),
        from: (f64, f64),
        to: (f64, f64),
    ) {
        let Some(Paint::Linear {
            from: got_from,
            to: got_to,
            ..
        }) = paint
        else {
            panic!("the gradient stays a gradient");
        };
        assert!((got_from.0 - (from.0 - origin.0)).abs() < 1e-12);
        assert!((got_from.1 - (from.1 - origin.1)).abs() < 1e-12);
        assert!((got_to.0 - (to.0 - origin.0)).abs() < 1e-12);
        assert!((got_to.1 - (to.1 - origin.1)).abs() < 1e-12);
    }

    #[test]
    fn preload_zoom_fits_the_tile_budget() {
        let saarland = (
            lon_to_world0(6.350_17),
            lat_to_world0(49.641_456),
            lon_to_world0(7.406_287),
            lat_to_world0(49.040_133),
        );
        assert_eq!(preload_zoom(saarland, 0, 19), Some(12));
        let mut count = 0_u32;
        for z in 0..=12 {
            let (x0, x1, y0, y1) = tile_bounds(saarland, z);
            count += (x1 - x0 + 1) * (y1 - y0 + 1);
        }
        assert_eq!(count, 215);
        let (x0, _, y0, _) = tile_bounds(saarland, 12);
        assert!(is_preloaded_tile(
            saarland,
            0,
            Some(12),
            TileKey {
                z: 12,
                x: x0,
                y: y0
            }
        ));
        assert!(!is_preloaded_tile(
            saarland,
            0,
            Some(12),
            TileKey {
                z: 12,
                x: x0 - 1,
                y: y0,
            }
        ));
        assert!(!is_preloaded_tile(
            saarland,
            0,
            Some(12),
            TileKey {
                z: 13,
                x: x0 * 2,
                y: y0 * 2,
            }
        ));
        assert_eq!(preload_zoom((0.0, 0.0, WORLD, WORLD), 0, 19), Some(3));
    }

    #[test]
    fn preload_asks_for_the_low_zoom_tiles() {
        let (_dir, map) = test_map();
        map.preload_low_zoom();
        let cache = map.inner.cache.lock().expect("cache");
        assert_eq!(cache.pending.len(), 21);
        assert!(cache.pending.contains(&TileKey { z: 2, x: 3, y: 3 }));
        assert!(cache.pending.iter().all(|key| key.z <= 2));
    }

    #[test]
    fn preloaded_low_zoom_tiles_do_not_age_out() {
        let (_dir, map) = test_map();
        let pinned = TileKey { z: 0, x: 0, y: 0 };
        map.inner
            .tx
            .send(TileMsg {
                key: pinned,
                tile: Ok(Some(Tile::default())),
            })
            .expect("send pinned tile");
        for x in 0..=256 {
            map.inner
                .tx
                .send(TileMsg {
                    key: TileKey { z: 9, x, y: 0 },
                    tile: Ok(Some(Tile::default())),
                })
                .expect("send high zoom tile");
        }
        assert!(map.poll());
        let cache = map.inner.cache.lock().expect("cache");
        assert!(cache.tiles.contains_key(&pinned));
        assert!(!cache.tiles.contains_key(&TileKey { z: 9, x: 0, y: 0 }));
        assert!(cache.tiles.contains_key(&TileKey { z: 9, x: 256, y: 0 }));
        assert_eq!(cache.order.len(), TILE_CAP);
        assert_eq!(cache.tiles.len(), TILE_CAP + 1);
    }

    #[test]
    fn projection_round_trips_and_scales_by_zoom() {
        for lon in [-180.0, -74.006, 0.0, 13.405, 179.9] {
            assert!((world0_to_lon(lon_to_world0(lon)) - lon).abs() < 1e-9);
        }
        for lat in [-85.0, -33.8688, 0.0, 52.52, 85.0] {
            assert!((world0_to_lat(lat_to_world0(lat)) - lat).abs() < 1e-9);
        }
        assert_eq!(lon_to_world0(-180.0), 0.0);
        assert_eq!(lon_to_world0(180.0), WORLD);
        assert_eq!(lat_to_world0(0.0), WORLD / 2.0);
    }

    #[test]
    fn request_asks_for_the_ancestor_chain() {
        let (_dir, map) = test_map();
        map.request(&[TileKey { z: 2, x: 1, y: 1 }]);
        let cache = map.inner.cache.lock().expect("cache");
        for key in [
            TileKey { z: 2, x: 1, y: 1 },
            TileKey { z: 1, x: 0, y: 0 },
            TileKey { z: 0, x: 0, y: 0 },
        ] {
            assert!(cache.pending.contains(&key), "pending {key:?}");
        }
    }

    #[test]
    fn a_missing_tile_draws_its_cached_ancestor() {
        let (_dir, map) = test_map();
        let ancestor = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "land".to_owned(),
                extent: 4096,
                keys: Vec::new(),
                values: Vec::new(),
                features: vec![Feature {
                    tags: Vec::new(),
                    geometry: Geometry::Polygons(vec![vec![
                        [0.0, 0.0],
                        [4096.0, 0.0],
                        [0.0, 4096.0],
                    ]]),
                }],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(ancestor, Arc::new(tile));
        let children = [TileKey { z: 2, x: 0, y: 0 }, TileKey { z: 2, x: 1, y: 0 }];
        assert_eq!(
            map.resolve(children[0])
                .into_iter()
                .map(|(source, _)| source)
                .collect::<Vec<_>>(),
            vec![ancestor]
        );
        let list = map.scene(&children, 2.0, (0.0, 0.0), 1.0);
        assert!(!list.is_empty(), "the ancestor paints the child's hole");
        let clips = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::PushClip { .. }))
            .count();
        assert_eq!(clips, 1, "two children share one ancestor clip");
    }

    #[test]
    fn a_missing_tile_draws_its_covering_cached_descendants() {
        let (_dir, map) = test_map();
        let parent = TileKey { z: 0, x: 0, y: 0 };
        let children = [
            TileKey { z: 1, x: 0, y: 0 },
            TileKey { z: 1, x: 1, y: 0 },
            TileKey { z: 1, x: 0, y: 1 },
            TileKey { z: 1, x: 1, y: 1 },
        ];
        {
            let mut cache = map.inner.cache.lock().expect("cache");
            for child in children {
                cache.tiles.insert(child, Arc::new(land_tile()));
            }
        }
        let resolved: Vec<TileKey> = map
            .resolve(parent)
            .into_iter()
            .map(|(source, _)| source)
            .collect();
        assert_eq!(resolved, children);
        let list = map.scene(&[parent], 0.0, (0.0, 0.0), 1.0);
        let clips = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::PushClip { .. }))
            .count();
        assert_eq!(clips, 4, "each cached child is clipped to its own extent");
    }

    #[test]
    fn partial_descendants_keep_the_ancestor_fallback() {
        let (_dir, map) = test_map();
        let parent = TileKey { z: 1, x: 0, y: 0 };
        let child = TileKey { z: 2, x: 0, y: 0 };
        let ancestor = TileKey { z: 0, x: 0, y: 0 };
        {
            let mut cache = map.inner.cache.lock().expect("cache");
            cache.tiles.insert(child, Arc::new(land_tile()));
            cache.tiles.insert(ancestor, Arc::new(land_tile()));
        }
        assert_eq!(map.resolve(parent), vec![(ancestor, tile_rect(parent))]);
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .remove(&ancestor);
        assert_eq!(map.resolve(parent), vec![(child, tile_rect(child))]);
    }

    #[test]
    fn map_labels_draw_from_cached_descendants() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the descendant label test is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#000000"}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let parent = TileKey { z: 0, x: 0, y: 0 };
        let child = TileKey { z: 1, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("A".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                }],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(child, Arc::new(tile));
        let list = map.labels(
            &[parent],
            4.0,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0, 256.0, 256.0),
            1.0,
        );
        assert_eq!(list.len(), 1, "the cached child carries its parent's label");
    }

    #[test]
    fn a_scene_rebases_styled_primitives_when_the_origin_changes() {
        let (_dir, map) = test_map();
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "land".to_owned(),
                extent: 4096,
                keys: Vec::new(),
                values: Vec::new(),
                features: vec![Feature {
                    tags: Vec::new(),
                    geometry: Geometry::Polygons(vec![vec![
                        [0.0, 0.0],
                        [4096.0, 0.0],
                        [4096.0, 4096.0],
                    ]]),
                }],
            }],
        };
        {
            let mut cache = map.inner.cache.lock().expect("cache");
            cache.tiles.insert(key, Arc::new(tile));
        }
        let first = |origin: (f64, f64)| {
            let list = map.scene(&[key], 0.0, origin, 1.0);
            list.iter()
                .find_map(|primitive| match primitive {
                    Primitive::Path { path, .. } => path.elements().first().copied(),
                    Primitive::Rect { .. }
                    | Primitive::Image { .. }
                    | Primitive::Glyphs { .. }
                    | Primitive::PushClip { .. }
                    | Primitive::PopClip
                    | Primitive::PushLayer { .. }
                    | Primitive::PopLayer => None,
                })
                .expect("a fill path")
        };
        let PathEl::MoveTo(at_zero) = first((0.0, 0.0)) else {
            panic!("the path starts with a line");
        };
        let PathEl::MoveTo(at_five) = first((5.0, 0.0)) else {
            panic!("the path starts with a line");
        };
        assert_close(at_zero, (0.0, 0.0));
        assert_close(at_five, (-5.0, 0.0));
    }

    #[test]
    fn an_absent_tile_is_not_requested_again() {
        let (_dir, map) = test_map();
        let key = TileKey { z: 1, x: 1, y: 1 };
        map.inner
            .tx
            .send(TileMsg {
                key,
                tile: Ok(None),
            })
            .expect("send tile message");
        assert!(!map.poll(), "an absent tile changes nothing");
        assert!(
            map.inner
                .cache
                .lock()
                .expect("cache")
                .missing
                .contains(&key)
        );
        map.request(&[key]);
        assert!(
            !map.inner
                .cache
                .lock()
                .expect("cache")
                .pending
                .contains(&key)
        );
    }

    #[test]
    fn a_screen_label_lays_out_glyphs() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the screen label is skipped");
            return;
        }
        let list = screen_label(
            ATTRIBUTION_TEXT,
            12.0,
            Color::new(35, 35, 35, 235),
            Some((Color::new(255, 255, 255, 220), 1.0)),
        )
        .expect("a screen label lays out");
        assert_eq!(list.len(), 9, "the halo and the fill carry the run");
        assert!(matches!(
            list.last(),
            Some(Primitive::Glyphs {
                transform,
                ..
            }) if *transform == Affine::IDENTITY
        ));
    }

    #[test]
    fn map_open_falls_back_to_the_default_style() {
        if default_style_path().is_none() {
            eprintln!("no default style file, so the fallback is skipped");
            return;
        }
        let (dir, _map) = test_map();
        std::fs::remove_file(dir.path().join("test.style.json")).expect("remove sidecar");
        let map = Map::open(&dir.path().join("test.pmtiles"), None).expect("default style opens");
        assert!(
            map.inner
                .styles
                .lock()
                .expect("styles")
                .active()
                .layer_count()
                >= 8
        );
    }

    #[test]
    fn map_switches_the_bundled_style_to_dark() {
        if default_style_path().is_none() || default_dark_style_path().is_none() {
            eprintln!("no bundled dark style, so the dark switch is skipped");
            return;
        }
        let (dir, _map) = test_map();
        std::fs::remove_file(dir.path().join("test.style.json")).expect("remove sidecar");
        let map = Map::open(&dir.path().join("test.pmtiles"), None).expect("default style opens");
        let light = map.background(0.0);
        assert!(map.set_dark(true), "the bundled style switches dark");
        assert_eq!(map.background(0.0), Color::from_hex("#062329"));
        assert!(!map.set_dark(true), "the active style stays put");
        assert!(map.set_dark(false), "the light style comes back");
        assert_eq!(map.background(0.0), light);
    }

    #[test]
    fn an_explicit_style_ignores_the_dark_switch() {
        let (_dir, map) = test_map();
        let before = map.background(0.0);
        assert!(!map.set_dark(true));
        assert_eq!(map.background(0.0), before);
    }

    #[test]
    fn a_primitive_rebases_into_origin_local_coordinates() {
        let origin = (133.031_25, 87.656_25);
        let point = (133.061_25, 87.676_625);
        let to = (point.0 + 0.01, point.1 + 0.02);
        let mut path = BezPath::new();
        path.move_to(point);
        path.line_to(to);
        path.close_path();
        let primitive = Primitive::Path {
            path: Arc::new(path),
            transform: Affine::IDENTITY,
            fill: Some(gradient(point, to)),
            fill_rule: FillRule::NonZero,
            stroke: Some(Stroke {
                style: kurbo::Stroke::new(0.01),
                paint: gradient(point, to),
            }),
        };
        let Primitive::Path {
            path,
            transform,
            fill,
            stroke,
            ..
        } = local_primitive(&primitive, origin)
        else {
            panic!("a path stays a path");
        };
        assert_eq!(transform, Affine::IDENTITY);
        let elements: Vec<kurbo::Point> = path
            .elements()
            .iter()
            .filter_map(|element| match *element {
                PathEl::MoveTo(point) | PathEl::LineTo(point) => Some(point),
                PathEl::QuadTo(..) | PathEl::CurveTo(..) | PathEl::ClosePath => None,
            })
            .collect();
        assert_eq!(elements.len(), 2);
        assert_close(elements[0], (point.0 - origin.0, point.1 - origin.1));
        assert_close(elements[1], (to.0 - origin.0, to.1 - origin.1));
        assert_gradient(fill.as_ref(), origin, point, to);
        assert_gradient(
            stroke.as_ref().map(|outline| &outline.paint),
            origin,
            point,
            to,
        );

        let mut clip_path = BezPath::new();
        clip_path.move_to(point);
        clip_path.close_path();
        let clip = Primitive::PushClip {
            path: clip_path,
            transform: Affine::IDENTITY,
            fill_rule: FillRule::EvenOdd,
        };
        let Primitive::PushClip {
            path, transform, ..
        } = local_primitive(&clip, origin)
        else {
            panic!("a clip stays a clip");
        };
        assert_eq!(transform, Affine::IDENTITY);
        let Some(PathEl::MoveTo(actual)) = path.elements().first().copied() else {
            panic!("the clip keeps its first point");
        };
        assert_close(actual, (point.0 - origin.0, point.1 - origin.1));
    }

    #[test]
    fn a_rect_rebases_into_a_local_path() {
        let origin = (133.031_25, 87.656_25);
        let point = (133.061_25, 87.676_625);
        let to = (point.0 + 0.01, point.1 + 0.02);
        let rect = Primitive::Rect {
            rect: kurbo::Rect::new(point.0, point.1, to.0, to.1),
            paint: gradient(point, to),
        };
        let Primitive::Path {
            path,
            transform,
            fill,
            ..
        } = local_primitive(&rect, origin)
        else {
            panic!("a rect becomes a path");
        };
        assert_eq!(transform, Affine::IDENTITY);
        let Some(PathEl::MoveTo(actual)) = path.elements().first().copied() else {
            panic!("the rect keeps its corner");
        };
        assert_close(actual, (point.0 - origin.0, point.1 - origin.1));
        assert_gradient(fill.as_ref(), origin, point, to);
    }

    #[test]
    fn map_labels_counter_rotate_the_frame_and_keep_their_text() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so map label placement is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#000000"}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("Paris".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                }],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(key, Arc::new(tile));
        let visible = (0.0, 0.0, 256.0, 256.0);
        let flat = map.labels(&[key], 4.0, (0.0, 0.0), 0.0, visible, 1.0);
        assert_eq!(flat.len(), 1, "one label run lands");
        let turned = map.labels(&[key], 4.0, (0.0, 0.0), 90.0, visible, 1.0);
        assert_eq!(turned.len(), flat.len());
        let transform = |list: &Arc<[Primitive]>| {
            let Primitive::Glyphs { transform, .. } = &list[0] else {
                panic!("a label stays a glyph run");
            };
            *transform
        };
        let inv_scale = 1.0 / 2_f64.powf(4.0 + 1.0);
        let [xx, yx, xy, yy, _, _] = transform(&flat).as_coeffs();
        assert!((xx - inv_scale).abs() < 1e-9);
        assert!((yy - inv_scale).abs() < 1e-9);
        assert!(yx.abs() < 1e-9 && xy.abs() < 1e-9);
        let cancel = Affine::rotate(90_f64.to_radians()) * transform(&turned);
        let [xx, yx, xy, yy, _, _] = cancel.as_coeffs();
        assert!((xx - inv_scale).abs() < 1e-9);
        assert!((yy - inv_scale).abs() < 1e-9);
        assert!(yx.abs() < 1e-9 && xy.abs() < 1e-9);
    }

    #[test]
    fn map_labels_filter_an_ancestor_to_the_requested_tile_extent() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so the ancestor label filter is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#000000"}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let ancestor = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("A".into()), MvtValue::String("B".into())],
                features: vec![
                    Feature {
                        tags: vec![0, 0],
                        geometry: Geometry::Points(vec![[1024.0, 1024.0]]),
                    },
                    Feature {
                        tags: vec![0, 1],
                        geometry: Geometry::Points(vec![[3072.0, 3072.0]]),
                    },
                ],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(ancestor, Arc::new(tile));
        let child = TileKey { z: 1, x: 0, y: 0 };
        let list = map.labels(
            &[child],
            4.0,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0, 128.0, 128.0),
            1.0,
        );
        assert_eq!(
            list.len(),
            1,
            "only the label inside the child extent lands"
        );
        let Primitive::Glyphs { transform, .. } = &list[0] else {
            panic!("a label stays a glyph run");
        };
        let [_, _, _, _, x, y] = transform.as_coeffs();
        assert!((x - 64.0).abs() < 1e-6 && (y - 64.0).abs() < 1e-6);
    }

    #[test]
    fn map_line_labels_turn_with_the_map() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so map line orientation is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"road","type":"symbol","source-layer":"road","layout":{"symbol-placement":"line","symbol-spacing":200,"text-field":"{name}","text-size":12},"paint":{"text-color":"#000000"}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "road".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("Main".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Lines(vec![vec![[0.0, 2048.0], [4096.0, 2048.0]]]),
                }],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(key, Arc::new(tile));
        let turned = map.labels(&[key], 4.0, (0.0, 0.0), 90.0, (0.0, 0.0, 256.0, 256.0), 1.0);
        assert!(!turned.is_empty(), "the road carries labels");
        let Primitive::Glyphs { transform, .. } = &turned[0] else {
            panic!("a line label stays a glyph run");
        };
        let inv_scale = 1.0 / 2_f64.powf(4.0 + 1.0);
        let [xx, yx, xy, yy, _, _] = transform.as_coeffs();
        assert!(
            (xx - inv_scale).abs() < 1e-9
                && (yy - inv_scale).abs() < 1e-9
                && yx.abs() < 1e-9
                && xy.abs() < 1e-9,
            "a horizontal road turned 90 degrees keeps its screen orientation with the line"
        );
    }

    #[test]
    fn map_labels_reject_overlap_and_emit_their_halo() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so map label collision is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#ffffff","text-halo-color":"#000000","text-halo-width":1}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("A".into()), MvtValue::String("B".into())],
                features: vec![
                    Feature {
                        tags: vec![0, 0],
                        geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                    },
                    Feature {
                        tags: vec![0, 1],
                        geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                    },
                ],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(key, Arc::new(tile));
        let list = map.labels(&[key], 4.0, (0.0, 0.0), 0.0, (0.0, 0.0, 256.0, 256.0), 1.0);
        assert_eq!(
            list.len(),
            9,
            "one of two overlapping labels survives with eight halo copies and its fill"
        );
        assert!(matches!(list[0], Primitive::Glyphs { .. }));
    }

    #[test]
    fn map_labels_cull_to_the_visible_box() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so map label culling is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#000000"}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("A".into()), MvtValue::String("B".into())],
                features: vec![
                    Feature {
                        tags: vec![0, 0],
                        geometry: Geometry::Points(vec![[1024.0, 1024.0]]),
                    },
                    Feature {
                        tags: vec![0, 1],
                        geometry: Geometry::Points(vec![[3072.0, 3072.0]]),
                    },
                ],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(key, Arc::new(tile));
        let visible = map.labels(&[key], 4.0, (0.0, 0.0), 0.0, (0.0, 0.0, 128.0, 128.0), 1.0);
        assert_eq!(visible.len(), 1, "only the label in the visible box lands");
    }

    #[test]
    fn map_labels_scale_with_the_pixel_ratio() {
        if crate::svg::sans_serif_face().is_none() {
            eprintln!("no font resolves, so map label scaling is skipped");
            return;
        }
        let style = r##"{"layers":[{"id":"place","type":"symbol","source-layer":"place","layout":{"text-field":"{name}","text-size":16},"paint":{"text-color":"#000000","text-halo-color":"#ffffff","text-halo-width":1}}]}"##;
        let (_dir, map) = test_map_with_style(style);
        let key = TileKey { z: 0, x: 0, y: 0 };
        let tile = Tile {
            layers: vec![MvtLayer {
                name: "place".into(),
                extent: 4096,
                keys: vec!["name".into()],
                values: vec![MvtValue::String("Paris".into())],
                features: vec![Feature {
                    tags: vec![0, 0],
                    geometry: Geometry::Points(vec![[2048.0, 2048.0]]),
                }],
            }],
        };
        map.inner
            .cache
            .lock()
            .expect("cache")
            .tiles
            .insert(key, Arc::new(tile));
        let visible = (0.0, 0.0, 256.0, 256.0);
        let small = map.labels(&[key], 4.0, (0.0, 0.0), 0.0, visible, 1.0);
        let large = map.labels(&[key], 4.0, (0.0, 0.0), 0.0, visible, 5.0 / 3.0);
        let size = |list: &Arc<[Primitive]>| {
            let Primitive::Glyphs { run, .. } = &list[8] else {
                panic!("the fill label lands after the halo copies");
            };
            run.size
        };
        let ratio = size(&large) / size(&small);
        assert!(
            (ratio - 5.0 / 3.0).abs() < 1e-4,
            "the label size follows the pixel ratio, got {ratio}"
        );
    }
}
