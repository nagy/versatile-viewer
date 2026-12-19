//! The file-backed vector map: `PMTiles` archive, style, projection and tile
//! cache.
//!
//! One archive holds every tile; no tile server, network worker or disk cache
//! sits behind it. Tile parsing runs on the shared Rayon pool and the frame
//! thread only drains ready tiles and asks for styled primitives.
//!
//! The map's plane is the Web-Mercator world at zoom zero: 256 units per side,
//! in `f64`. Map zoom follows the `MapLibre` convention, where one tile spans 512
//! pixels at its own level, so the camera scale is `2^(zoom + 1)`. Tile levels
//! are chosen from that zoom, clamped to the archive range, and vectors overzoom
//! cleanly past the archive's deepest level.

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

use crate::{
    draw::Color,
    mvt::{self, Tile},
    pmtiles::{Archive, PmTilesError},
    scene::{FillRule, Primitive, Stroke},
    style::{Style, StyleError},
};

/// The Web-Mercator latitude limit, in degrees.
pub const MAX_LAT: f64 = 85.051_128_779_806_6;

/// The world side at zoom zero, in map units.
pub const WORLD: f64 = 256.0;

/// How many parsed tiles the session keeps.
const TILE_CAP: usize = 256;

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
    styled_zoom: Option<u64>,
    styled: HashMap<TileKey, Arc<Styled>>,
}

struct Styled {
    layers: Vec<(usize, Arc<[Primitive]>)>,
}

struct Inner {
    archive: Arc<Archive>,
    style: Style,
    min_zoom: u8,
    max_zoom: u8,
    bounds: (f64, f64, f64, f64),
    home: Home,
    cache: Mutex<Cache>,
    tx: Sender<TileMsg>,
    rx: Mutex<Receiver<TileMsg>>,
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
    /// for `<archive-stem>.style.json`, then `style.json`, beside the archive.
    ///
    /// # Errors
    ///
    /// The function errors when the archive is not a vector `PMTiles` v3 file, no
    /// style exists, or the style JSON is malformed.
    pub fn open(path: &Path, style: Option<&Path>) -> Result<Self, MapError> {
        let style_path = match style {
            Some(style) => style.to_path_buf(),
            None => find_style(path)
                .ok_or_else(|| MapError::MissingStyle(path.display().to_string()))?,
        };
        let archive = Archive::open(path)?;
        let style = Style::open(&style_path)?;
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
        let (tx, rx) = std::sync::mpsc::channel();
        Ok(Self {
            inner: Arc::new(Inner {
                archive: Arc::new(archive),
                style,
                min_zoom: header.min_zoom,
                max_zoom: header.max_zoom,
                bounds,
                home,
                cache: Mutex::new(Cache::default()),
                tx,
                rx: Mutex::new(rx),
            }),
        })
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

    /// The background color at `zoom`.
    #[must_use]
    pub fn background(&self, zoom: f64) -> Color {
        self.inner.style.background(zoom)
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
                    cache.order.push_back(key);
                    while cache.tiles.len() > TILE_CAP {
                        if let Some(old) = cache.order.pop_front() {
                            cache.tiles.remove(&old);
                            cache.styled.remove(&old);
                        } else {
                            break;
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
    /// paints its nearest cached ancestor at the current zoom, so a zoom level
    /// change keeps the old level on screen until the new tiles land. Several
    /// requested tiles that share one ancestor emit that ancestor once, clipped
    /// to the union of their extents.
    ///
    /// Paths are rebased into coordinates local to `origin` instead of carrying
    /// a world-zero translation in their transform: `vello` casts path points to
    /// `f32` before applying a transform, and world coordinates near 133 snap to
    /// several screen pixels at a deep zoom.
    #[must_use]
    pub fn scene(&self, keys: &[TileKey], zoom: f64, origin: (f64, f64)) -> Arc<[Primitive]> {
        let mut groups: Vec<(TileKey, BezPath)> = Vec::new();
        let mut by_source: HashMap<TileKey, usize> = HashMap::new();
        for key in keys {
            let Some(source) = self.resolve(*key) else {
                continue;
            };
            let slot = if let Some(&slot) = by_source.get(&source) {
                slot
            } else {
                let slot = groups.len();
                groups.push((source, BezPath::new()));
                by_source.insert(source, slot);
                slot
            };
            let span = 256.0 / 2_f64.powi(i32::from(key.z));
            let x0 = f64::from(key.x) * span - origin.0;
            let y0 = f64::from(key.y) * span - origin.1;
            let clip = &mut groups[slot].1;
            clip.move_to((x0, y0));
            clip.line_to((x0 + span, y0));
            clip.line_to((x0 + span, y0 + span));
            clip.line_to((x0, y0 + span));
            clip.close_path();
        }
        let mut tiles = Vec::new();
        for (source, clip) in groups {
            if let Some(styled) = self.styled_layers(source, zoom) {
                tiles.push((clip, styled));
            }
        }
        let mut out = Vec::new();
        for layer_index in 0..self.inner.style.layer_count() {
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
                for primitive in primitives.iter() {
                    out.push(local_primitive(primitive, origin));
                }
                out.push(Primitive::PopClip);
            }
        }
        Arc::from(out)
    }

    /// The tile whose geometry stands in for `key`: the tile itself when cached,
    /// otherwise its nearest cached ancestor down to the archive's floor.
    fn resolve(&self, key: TileKey) -> Option<TileKey> {
        let cache = self.inner.cache.lock().ok()?;
        if cache.tiles.contains_key(&key) {
            return Some(key);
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
                return Some(ancestor);
            }
        }
        None
    }

    fn styled_layers(&self, key: TileKey, zoom: f64) -> Option<Arc<Styled>> {
        let zoom_bits = zoom.to_bits();
        {
            let cache = self.inner.cache.lock().ok()?;
            if cache.styled_zoom == Some(zoom_bits)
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
        let mut layers = Vec::new();
        for index in 0..self.inner.style.layer_count() {
            let mut primitives = Vec::new();
            self.inner.style.paint_tile_layer(
                index,
                &tile,
                key.z,
                key.x,
                key.y,
                zoom,
                scale,
                &mut primitives,
            );
            if !primitives.is_empty() {
                layers.push((index, Arc::from(primitives)));
            }
        }
        let styled = Arc::new(Styled { layers });
        let mut cache = self.inner.cache.lock().ok()?;
        if cache.styled_zoom != Some(zoom_bits) {
            cache.styled_zoom = Some(zoom_bits);
            cache.styled.clear();
        }
        cache.styled.insert(key, Arc::clone(&styled));
        Some(styled)
    }
}

/// Rebase one styled primitive from world-zero units into `origin`-local ones.
///
/// The style painter answers identity-transformed paths in world coordinates.
/// Translating their points directly keeps the shape coordinates small, so the
/// renderer's `f32` path conversion has sub-pixel precision at a deep zoom.
fn local_primitive(primitive: &Primitive, origin: (f64, f64)) -> Primitive {
    let translate = Affine::translate((-origin.0, -origin.1));
    match primitive {
        Primitive::Path {
            path,
            transform,
            fill,
            fill_rule,
            stroke,
        } if *transform == Affine::IDENTITY => Primitive::Path {
            path: translated_path(path, -origin.0, -origin.1),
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
            path: translated_path(&kurbo::Shape::to_path(rect, 0.1), -origin.0, -origin.1),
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

fn translated_path(path: &BezPath, dx: f64, dy: f64) -> BezPath {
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
        mvt::{Feature, Geometry, Layer as MvtLayer},
        scene::{Paint, Spread, Stop},
    };

    fn test_map() -> (tempfile::TempDir, Map) {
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
        fs::write(
            &style,
            r##"{"layers":[{"id":"land","type":"fill","source-layer":"land","paint":{"fill-color":"#00ff00"}}]}"##,
        )
        .expect("write style");
        let map = Map::open(&path, Some(&style)).expect("map opens");
        (dir, map)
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
        assert_eq!(map.resolve(children[0]), Some(ancestor));
        let list = map.scene(&children, 2.0, (0.0, 0.0));
        assert!(!list.is_empty(), "the ancestor paints the child's hole");
        let clips = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::PushClip { .. }))
            .count();
        assert_eq!(clips, 1, "two children share one ancestor clip");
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
    fn a_primitive_rebases_into_origin_local_coordinates() {
        let origin = (133.031_25, 87.656_25);
        let point = (133.061_25, 87.676_625);
        let to = (point.0 + 0.01, point.1 + 0.02);
        let mut path = BezPath::new();
        path.move_to(point);
        path.line_to(to);
        path.close_path();
        let primitive = Primitive::Path {
            path,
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
}
