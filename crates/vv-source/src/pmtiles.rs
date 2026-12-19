//! The `PMTiles` v3 reader: one local archive holds a directory and tile bytes.
//!
//! The container carries no style. A vector archive answers the raw MVT bytes of
//! one tile; [`crate::mvt`] decodes them and [`crate::style`] styles them.
//! No network, tile server or on-disk cache sits here: the file is mapped once
//! and every range read comes from the map. Parsed leaf directories stay in a
//! bounded in-memory cache with per-leaf single-flight parsing, so a tile lookup
//! searches a block index over decompressed directory bytes instead of parsing
//! it again.

use std::{
    collections::HashMap,
    fmt,
    fs::File,
    io::Read as _,
    path::Path,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use derive_more::{Display, Error, From};
use memmap2::Mmap;

/// The seven-byte signature of a `PMTiles` archive.
pub const MAGIC: &[u8; 7] = b"PMTiles";

/// The fixed size of the v3 header, in bytes.
const HEADER_LEN: usize = 127;

/// The largest decompressed directory or tile this reader accepts.
///
/// A local archive is trusted data, but a compressed stream must still not
/// allocate without a bound.
const MAX_DECOMPRESSED: u64 = 64 << 20;

/// The payload budget for parsed leaf directories, in bytes.
///
/// One directory larger than the budget stays resident while it is the only
/// entry, so an oversized leaf is not parsed on every lookup.
const LEAF_CACHE_BYTES: usize = 64 << 20;

/// Estimated bookkeeping cost of one cached leaf beside its payload.
const CACHED_LEAF_OVERHEAD: usize = 128;

/// How many entries one directory lookup scans after the block search.
const BLOCK_SIZE: usize = 64;

/// Why a `PMTiles` archive could not be read.
#[derive(Debug, Display, Error, From)]
pub enum PmTilesError {
    /// The file could not be opened or mapped.
    #[display("failed to read archive")]
    Io(#[from] std::io::Error),
    /// The bytes are not a `PMTiles` archive.
    #[display("not a PMTiles archive")]
    Magic,
    /// The archive uses another specification version.
    #[display("unsupported PMTiles version {_0}")]
    #[from(ignore)]
    Version(#[error(ignore)] u8),
    /// The archive uses a compression this build does not decode.
    #[display("unsupported archive compression {_0}")]
    #[from(ignore)]
    Compression(#[error(ignore)] u8),
    /// The archive holds raster tiles, which this viewer does not draw.
    #[display("unsupported tile type {_0}; only vector MVT tiles are supported")]
    #[from(ignore)]
    TileType(#[error(ignore)] u8),
    /// The zoom range or a tile index is invalid.
    #[display("invalid tile coordinate or zoom: {_0}")]
    #[from(ignore)]
    Coordinate(#[error(ignore)] String),
    /// A header or directory range lies outside the file.
    #[display("archive range is outside the file")]
    Range,
    /// A directory, varint or compressed stream is malformed.
    #[display("malformed PMTiles data: {_0}")]
    #[from(ignore)]
    Format(#[error(ignore)] String),
    /// A compressed stream decompressed past the cap.
    #[display("decompressed data exceeds the limit")]
    TooLarge,
    /// A gzip stream failed to decode.
    #[display("gzip decode failed")]
    Gzip,
}

/// The compression byte of the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Unknown,
    None,
    Gzip,
    Other(u8),
}

impl Compression {
    const fn from_byte(byte: u8) -> Self {
        match byte {
            0 => Self::Unknown,
            1 => Self::None,
            2 => Self::Gzip,
            other => Self::Other(other),
        }
    }

    fn check(self) -> Result<Self, PmTilesError> {
        match self {
            Self::None | Self::Gzip => Ok(self),
            Self::Unknown => Err(PmTilesError::Compression(0)),
            Self::Other(byte) => Err(PmTilesError::Compression(byte)),
        }
    }
}

/// The archive-level facts of the header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Header {
    /// The archive specification version.
    pub version: u8,
    /// The number of addressed tiles.
    pub addressed_tiles: u64,
    /// The number of directory entries.
    pub tile_entries: u64,
    /// The number of distinct tile payloads.
    pub tile_contents: u64,
    /// Whether tile payloads are clustered in tile-id order.
    pub clustered: bool,
    /// The compression of directories and metadata.
    pub internal_compression: Compression,
    /// The compression of tile payloads.
    pub tile_compression: Compression,
    /// The tile payload kind.
    pub tile_type: u8,
    /// The smallest zoom level in the archive.
    pub min_zoom: u8,
    /// The largest zoom level in the archive.
    pub max_zoom: u8,
    /// The western longitude bound, in degrees.
    pub min_lon: f64,
    /// The southern latitude bound, in degrees.
    pub min_lat: f64,
    /// The eastern longitude bound, in degrees.
    pub max_lon: f64,
    /// The northern latitude bound, in degrees.
    pub max_lat: f64,
    /// The zoom level of the archive center.
    pub center_zoom: u8,
    /// The longitude of the archive center, in degrees.
    pub center_lon: f64,
    /// The latitude of the archive center, in degrees.
    pub center_lat: f64,
}

/// One tile or leaf-directory entry of a `PMTiles` directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// The first Hilbert tile id this entry covers.
    pub tile_id: u64,
    /// The byte offset inside the tile data or leaf directory section.
    pub offset: u64,
    /// The payload byte length.
    pub length: u64,
    /// How many consecutive tile ids share this payload; zero marks a leaf.
    pub run_length: u64,
}

/// One block start in a compact, byte-backed directory.
#[derive(Debug, Clone, Copy)]
struct Block {
    first_id: u64,
    tile_pos: u32,
    run_pos: u32,
    len_pos: u32,
    off_pos: u32,
    prev_offset: u64,
    prev_length: u64,
}

/// A parsed directory that keeps the decompressed varints and a block index.
///
/// An entry costs about eight bytes of raw directory plus one block pointer per
/// 64 entries, instead of a 32-byte `Entry` plus vector capacity, and values
/// stay full-width `u64` as the format encodes them.
#[derive(Debug)]
struct Directory {
    bytes: Vec<u8>,
    count: usize,
    blocks: Vec<Block>,
}

impl Directory {
    fn parse(bytes: Vec<u8>) -> Result<Self, PmTilesError> {
        let mut cursor = Cursor::new(&bytes);
        let count = usize::try_from(cursor.varint()?)
            .map_err(|_| PmTilesError::Format("directory count overflow".to_owned()))?;
        if count > 10_000_000 {
            return Err(PmTilesError::Format("directory is too large".to_owned()));
        }
        let remaining = bytes.len().saturating_sub(cursor.pos);
        let needed = count
            .checked_mul(4)
            .ok_or_else(|| PmTilesError::Format("directory count overflow".to_owned()))?;
        if needed > remaining {
            return Err(PmTilesError::Format("truncated directory".to_owned()));
        }
        let mut blocks = Vec::with_capacity(count.div_ceil(BLOCK_SIZE));
        let mut last_id = 0_u64;
        for index in 0..count {
            let block_start = index % BLOCK_SIZE == 0;
            if block_start {
                blocks.push(Block {
                    first_id: 0,
                    tile_pos: directory_pos(cursor.pos)?,
                    run_pos: 0,
                    len_pos: 0,
                    off_pos: 0,
                    prev_offset: 0,
                    prev_length: 0,
                });
            }
            let delta = cursor.varint()?;
            last_id = last_id
                .checked_add(delta)
                .ok_or_else(|| PmTilesError::Format("tile id overflow".to_owned()))?;
            if block_start {
                blocks[index / BLOCK_SIZE].first_id = last_id;
            }
        }
        for index in 0..count {
            if index % BLOCK_SIZE == 0 {
                blocks[index / BLOCK_SIZE].run_pos = directory_pos(cursor.pos)?;
            }
            cursor.varint()?;
        }
        let lengths_start = cursor.pos;
        for index in 0..count {
            if index % BLOCK_SIZE == 0 {
                blocks[index / BLOCK_SIZE].len_pos = directory_pos(cursor.pos)?;
            }
            cursor.varint()?;
        }
        let mut lengths = Cursor::at(&bytes, lengths_start);
        let mut prev_offset = 0_u64;
        let mut prev_length = 0_u64;
        for index in 0..count {
            if index % BLOCK_SIZE == 0 {
                let block = &mut blocks[index / BLOCK_SIZE];
                block.off_pos = directory_pos(cursor.pos)?;
                block.prev_offset = prev_offset;
                block.prev_length = prev_length;
            }
            let encoded = cursor.varint()?;
            let offset = if encoded == 0 && index > 0 {
                prev_offset
                    .checked_add(prev_length)
                    .ok_or_else(|| PmTilesError::Format("offset overflow".to_owned()))?
            } else {
                encoded
                    .checked_sub(1)
                    .ok_or_else(|| PmTilesError::Format("zero offset".to_owned()))?
            };
            let length = lengths.varint()?;
            prev_offset = offset;
            prev_length = length;
        }
        Ok(Self {
            bytes,
            count,
            blocks,
        })
    }

    fn lookup(&self, tile_id: u64) -> Result<Option<Entry>, PmTilesError> {
        let Some(block_index) = self
            .blocks
            .partition_point(|block| block.first_id <= tile_id)
            .checked_sub(1)
        else {
            return Ok(None);
        };
        let block = self.blocks[block_index];
        let start = block_index * BLOCK_SIZE;
        let end = (start + BLOCK_SIZE).min(self.count);
        let mut ids = Cursor::at(&self.bytes, block.tile_pos as usize);
        let mut runs = Cursor::at(&self.bytes, block.run_pos as usize);
        let mut lengths = Cursor::at(&self.bytes, block.len_pos as usize);
        let mut offsets = Cursor::at(&self.bytes, block.off_pos as usize);
        let mut current_id = block.first_id;
        let mut prev_offset = block.prev_offset;
        let mut prev_length = block.prev_length;
        let mut candidate = None;
        for index in start..end {
            let delta = ids.varint()?;
            if index > start {
                current_id = current_id
                    .checked_add(delta)
                    .ok_or_else(|| PmTilesError::Format("tile id overflow".to_owned()))?;
            }
            let run_length = runs.varint()?;
            let length = lengths.varint()?;
            let encoded = offsets.varint()?;
            let offset = if encoded == 0 && index > 0 {
                prev_offset
                    .checked_add(prev_length)
                    .ok_or_else(|| PmTilesError::Format("offset overflow".to_owned()))?
            } else {
                encoded
                    .checked_sub(1)
                    .ok_or_else(|| PmTilesError::Format("zero offset".to_owned()))?
            };
            prev_offset = offset;
            prev_length = length;
            if current_id > tile_id {
                break;
            }
            candidate = Some(Entry {
                tile_id: current_id,
                offset,
                length,
                run_length,
            });
        }
        let Some(entry) = candidate else {
            return Ok(None);
        };
        if entry.run_length == 0
            || tile_id >= entry.tile_id && tile_id - entry.tile_id < entry.run_length
        {
            Ok(Some(entry))
        } else {
            Ok(None)
        }
    }

    fn len(&self) -> usize {
        self.count
    }

    fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn heap_bytes(&self) -> usize {
        self.bytes.capacity().saturating_add(
            self.blocks
                .capacity()
                .saturating_mul(std::mem::size_of::<Block>()),
        )
    }
}

fn directory_pos(pos: usize) -> Result<u32, PmTilesError> {
    u32::try_from(pos).map_err(|_| PmTilesError::TooLarge)
}

struct CachedLeaf {
    directory: Arc<Directory>,
    used: u64,
}

struct LeafCache {
    entries: HashMap<(u64, u64), CachedLeaf>,
    loading: HashMap<(u64, u64), Weak<Mutex<()>>>,
    bytes: usize,
    clock: u64,
    limit: usize,
}

impl LeafCache {
    fn new(limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            loading: HashMap::new(),
            bytes: 0,
            clock: 0,
            limit,
        }
    }

    fn measure(directory: &Directory) -> usize {
        directory.heap_bytes().saturating_add(CACHED_LEAF_OVERHEAD)
    }

    fn get(&mut self, key: (u64, u64)) -> Option<Arc<Directory>> {
        let entry = self.entries.get_mut(&key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.used = self.clock;
        Some(Arc::clone(&entry.directory))
    }

    fn lock_for(&mut self, key: (u64, u64)) -> Arc<Mutex<()>> {
        if let Some(lock) = self.loading.get(&key).and_then(Weak::upgrade) {
            return lock;
        }
        self.loading.retain(|_, lock| lock.strong_count() > 0);
        let lock = Arc::new(Mutex::new(()));
        self.loading.insert(key, Arc::downgrade(&lock));
        lock
    }

    fn finish_load(&mut self, key: (u64, u64)) {
        self.loading.remove(&key);
    }

    fn insert(&mut self, key: (u64, u64), directory: Arc<Directory>) {
        if let Some(old) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(Self::measure(&old.directory));
        }
        self.clock = self.clock.wrapping_add(1);
        self.bytes = self.bytes.saturating_add(Self::measure(&directory));
        self.entries.insert(
            key,
            CachedLeaf {
                directory,
                used: self.clock,
            },
        );
        while self.bytes > self.limit && self.entries.len() > 1 {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, leaf)| leaf.used)
                .map(|(key, _)| *key);
            let Some(oldest) = oldest else {
                break;
            };
            if let Some(old) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(Self::measure(&old.directory));
            }
        }
    }
}

impl Default for LeafCache {
    fn default() -> Self {
        Self::new(LEAF_CACHE_BYTES)
    }
}

/// One local `PMTiles` v3 archive.
pub struct Archive {
    map: Mmap,
    header: Header,
    root: Directory,
    leaves: Mutex<LeafCache>,
}

impl fmt::Debug for Archive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Archive")
            .field("header", &self.header)
            .field("root_entries", &self.root.len())
            .finish_non_exhaustive()
    }
}

impl Archive {
    /// Map `path` and parse its header and root directory.
    ///
    /// # Errors
    ///
    /// The function errors when the file cannot be mapped, is not a v3 `PMTiles`
    /// archive, holds raster tiles, or carries a malformed header or root.
    pub fn open(path: &Path) -> Result<Self, PmTilesError> {
        let file = File::open(path)?;
        // SAFETY: the map is read-only and lives with the archive; a file
        // rewritten under it may fault, which is the same contract the streaming
        // JPEG XL reader keeps.
        let map = unsafe { Mmap::map(&file)? };
        if map.len() < HEADER_LEN {
            return Err(PmTilesError::Magic);
        }
        if &map[..MAGIC.len()] != MAGIC {
            return Err(PmTilesError::Magic);
        }
        let version = map[7];
        if version != 3 {
            return Err(PmTilesError::Version(version));
        }
        let header = parse_header(&map);
        header.internal_compression.check()?;
        header.tile_compression.check()?;
        if header.tile_type != 1 {
            return Err(PmTilesError::TileType(header.tile_type));
        }
        if header.min_zoom > header.max_zoom || header.max_zoom > 26 {
            return Err(PmTilesError::Coordinate(format!(
                "zoom range {}..={}",
                header.min_zoom, header.max_zoom
            )));
        }
        let offsets = header_offsets(&map);
        let root_bytes = read_range(&map, offsets.root_dir, offsets.root_dir_len)?;
        let root = Directory::parse(decompress(root_bytes, header.internal_compression)?)?;
        if root.is_empty() {
            return Err(PmTilesError::Format("empty root directory".to_owned()));
        }
        Ok(Self {
            map,
            header,
            root,
            leaves: Mutex::new(LeafCache::default()),
        })
    }

    /// The archive header.
    #[must_use]
    pub const fn header(&self) -> &Header {
        &self.header
    }

    /// The raw bytes of tile `(z, x, y)`, or `None` when the archive does not
    /// hold it.
    ///
    /// The answer is decompressed with the archive's tile compression, so the
    /// caller sees the MVT protobuf.
    ///
    /// # Errors
    ///
    /// The function errors when the coordinate is outside the world, the
    /// archive is malformed, or the tile fails to decompress.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, PmTilesError> {
        if z < self.header.min_zoom || z > self.header.max_zoom {
            return Ok(None);
        }
        let tile_id = zxy_to_tile_id(z, x, y)?;
        self.lookup(&self.root, tile_id, 0)
    }

    fn lookup(
        &self,
        entries: &Directory,
        tile_id: u64,
        depth: u8,
    ) -> Result<Option<Vec<u8>>, PmTilesError> {
        let Some(entry) = entries.lookup(tile_id)? else {
            return Ok(None);
        };
        let offsets = header_offsets(&self.map);
        if entry.run_length > 0 {
            let offset = offsets
                .tile_data
                .checked_add(entry.offset)
                .ok_or(PmTilesError::Range)?;
            let bytes = read_range(&self.map, offset, entry.length)?;
            return decompress(bytes, self.header.tile_compression).map(Some);
        }
        if depth == 3 {
            return Err(PmTilesError::Format(
                "directory nesting is deeper than four levels".to_owned(),
            ));
        }
        let offset = offsets
            .leaf_dirs
            .checked_add(entry.offset)
            .ok_or(PmTilesError::Range)?;
        let directory = self.leaf_directory(offset, entry.length)?;
        self.lookup(&directory, tile_id, depth + 1)
    }

    fn leaf_directory(&self, offset: u64, length: u64) -> Result<Arc<Directory>, PmTilesError> {
        let key = (offset, length);
        let parse_lock = {
            let mut cache = self.leaves.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(directory) = cache.get(key) {
                return Ok(directory);
            }
            cache.lock_for(key)
        };
        let _guard = parse_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let cached = {
            let mut cache = self.leaves.lock().unwrap_or_else(PoisonError::into_inner);
            cache.get(key)
        };
        if let Some(directory) = cached {
            return Ok(directory);
        }
        let bytes = read_range(&self.map, offset, length)?;
        let parsed = Arc::new(Directory::parse(decompress(
            bytes,
            self.header.internal_compression,
        )?)?);
        let mut cache = self.leaves.lock().unwrap_or_else(PoisonError::into_inner);
        cache.insert(key, Arc::clone(&parsed));
        cache.finish_load(key);
        Ok(parsed)
    }
}

/// Header offsets are read beside the header because only [`Archive`] owns the
/// byte offsets; keep them in one private value instead of repeating magic
/// numbers in the reader.
#[derive(Clone, Copy)]
struct Offsets {
    root_dir: u64,
    root_dir_len: u64,
    leaf_dirs: u64,
    tile_data: u64,
}

fn parse_header(map: &[u8]) -> Header {
    let min_lon = f64::from(i32_at(map, 102)) / 10_000_000.0;
    let min_lat = f64::from(i32_at(map, 106)) / 10_000_000.0;
    let max_lon = f64::from(i32_at(map, 110)) / 10_000_000.0;
    let max_lat = f64::from(i32_at(map, 114)) / 10_000_000.0;
    let center_lon = f64::from(i32_at(map, 119)) / 10_000_000.0;
    let center_lat = f64::from(i32_at(map, 123)) / 10_000_000.0;
    Header {
        version: map[7],
        addressed_tiles: u64_at(map, 72),
        tile_entries: u64_at(map, 80),
        tile_contents: u64_at(map, 88),
        clustered: map[96] == 1,
        internal_compression: Compression::from_byte(map[97]),
        tile_compression: Compression::from_byte(map[98]),
        tile_type: map[99],
        min_zoom: map[100],
        max_zoom: map[101],
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        center_zoom: map[118],
        center_lon,
        center_lat,
    }
}

/// Read the offsets that the reader needs from the header bytes.
fn header_offsets(map: &[u8]) -> Offsets {
    Offsets {
        root_dir: u64_at(map, 8),
        root_dir_len: u64_at(map, 16),
        leaf_dirs: u64_at(map, 40),
        tile_data: u64_at(map, 56),
    }
}

fn u64_at(map: &[u8], offset: usize) -> u64 {
    let bytes = &map[offset..offset + 8];
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn i32_at(map: &[u8], offset: usize) -> i32 {
    let bytes = &map[offset..offset + 4];
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_range(map: &[u8], offset: u64, length: u64) -> Result<&[u8], PmTilesError> {
    let start = usize::try_from(offset).map_err(|_| PmTilesError::Range)?;
    let len = usize::try_from(length).map_err(|_| PmTilesError::Range)?;
    let end = start.checked_add(len).ok_or(PmTilesError::Range)?;
    map.get(start..end).ok_or(PmTilesError::Range)
}

/// Convert `(z, x, y)` to the `PMTiles` Hilbert tile id.
///
/// # Errors
///
/// The function errors for a zoom past 26 or an index outside the level.
pub fn zxy_to_tile_id(zoom: u8, tile_x: u32, tile_y: u32) -> Result<u64, PmTilesError> {
    if zoom > 26 {
        return Err(PmTilesError::Coordinate(format!("zoom {zoom} exceeds 26")));
    }
    let side = 1_u64 << zoom;
    if u64::from(tile_x) >= side || u64::from(tile_y) >= side {
        return Err(PmTilesError::Coordinate(format!(
            "tile {zoom}/{tile_x}/{tile_y} is outside the world"
        )));
    }
    let mut acc = (side * side - 1) / 3;
    let mut tx = u64::from(tile_x);
    let mut ty = u64::from(tile_y);
    let mut bit = i32::from(zoom) - 1;
    let mut mask = if bit >= 0 { 1_u64 << bit } else { 0 };
    while mask > 0 {
        let rx = tx & mask;
        let ry = ty & mask;
        acc += ((3 * rx) ^ ry) * (1_u64 << bit);
        let (nx, ny) = if ry == 0 {
            if rx != 0 {
                (
                    mask.wrapping_sub(1).wrapping_sub(ty),
                    mask.wrapping_sub(1).wrapping_sub(tx),
                )
            } else {
                (ty, tx)
            }
        } else {
            (tx, ty)
        };
        tx = nx;
        ty = ny;
        bit -= 1;
        mask >>= 1;
    }
    Ok(acc)
}

fn decompress(bytes: &[u8], compression: Compression) -> Result<Vec<u8>, PmTilesError> {
    match compression {
        Compression::None => Ok(bytes.to_vec()),
        Compression::Unknown => Err(PmTilesError::Compression(0)),
        Compression::Gzip => {
            let mut out = Vec::new();
            let decoder = flate2::read::GzDecoder::new(bytes);
            decoder
                .take(MAX_DECOMPRESSED + 1)
                .read_to_end(&mut out)
                .map_err(|_| PmTilesError::Gzip)?;
            if out.len() as u64 > MAX_DECOMPRESSED {
                Err(PmTilesError::TooLarge)
            } else {
                Ok(out)
            }
        }
        Compression::Other(byte) => Err(PmTilesError::Compression(byte)),
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn at(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn varint(&mut self) -> Result<u64, PmTilesError> {
        let mut value = 0_u64;
        let mut shift = 0_u32;
        loop {
            let byte = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| PmTilesError::Format("truncated varint".to_owned()))?;
            self.pos += 1;
            if shift >= 64 {
                return Err(PmTilesError::Format("varint overflow".to_owned()));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }
}

/// Whether `path` starts with the `PMTiles` magic.
#[must_use]
pub fn is_pmtiles(path: &Path) -> bool {
    let mut magic = [0_u8; 7];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && &magic == MAGIC
}

#[cfg(test)]
mod tests {
    use std::{fs, io::Write as _};

    use flate2::{Compression as GzCompression, write::GzEncoder};

    use super::*;

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), GzCompression::default());
        encoder.write_all(bytes).expect("gzip writes");
        encoder.finish().expect("gzip finishes")
    }

    fn directory(entries: &[Entry]) -> Vec<u8> {
        let mut out = Vec::new();
        write_varint(&mut out, entries.len() as u64);
        let mut last = 0;
        for entry in entries {
            write_varint(&mut out, entry.tile_id - last);
            last = entry.tile_id;
        }
        for entry in entries {
            write_varint(&mut out, entry.run_length);
        }
        for entry in entries {
            write_varint(&mut out, entry.length);
        }
        for (i, entry) in entries.iter().enumerate() {
            let encoded = if i > 0 && entry.offset == entries[i - 1].offset + entries[i - 1].length
            {
                0
            } else {
                entry.offset + 1
            };
            write_varint(&mut out, encoded);
        }
        out
    }

    fn write_varint(out: &mut Vec<u8>, mut value: u64) {
        while value >= 0x80 {
            out.push((value as u8 & 0x7f) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }

    fn header(root: (u64, u64), leaf: (u64, u64), data: (u64, u64)) -> [u8; HEADER_LEN] {
        let mut bytes = [0_u8; HEADER_LEN];
        bytes[..7].copy_from_slice(MAGIC);
        bytes[7] = 3;
        bytes[8..16].copy_from_slice(&root.0.to_le_bytes());
        bytes[16..24].copy_from_slice(&root.1.to_le_bytes());
        bytes[40..48].copy_from_slice(&leaf.0.to_le_bytes());
        bytes[48..56].copy_from_slice(&leaf.1.to_le_bytes());
        bytes[56..64].copy_from_slice(&data.0.to_le_bytes());
        bytes[64..72].copy_from_slice(&data.1.to_le_bytes());
        bytes[96] = 1;
        bytes[97] = 1;
        bytes[98] = 2;
        bytes[99] = 1;
        bytes[100] = 0;
        bytes[101] = 2;
        bytes[118] = 1;
        bytes[119..123].copy_from_slice(&(13_405_000_i32).to_le_bytes());
        bytes[123..127].copy_from_slice(&(52_520_000_i32).to_le_bytes());
        bytes
    }

    #[test]
    fn tile_ids_follow_the_hilbert_order() {
        assert_eq!(zxy_to_tile_id(0, 0, 0).unwrap(), 0);
        assert_eq!(zxy_to_tile_id(1, 0, 0).unwrap(), 1);
        assert_eq!(zxy_to_tile_id(1, 0, 1).unwrap(), 2);
        assert_eq!(zxy_to_tile_id(1, 1, 1).unwrap(), 3);
        assert_eq!(zxy_to_tile_id(1, 1, 0).unwrap(), 4);
        assert_eq!(zxy_to_tile_id(2, 0, 0).unwrap(), 5);
        assert_eq!(zxy_to_tile_id(2, 3, 3).unwrap(), 15);
        assert!(zxy_to_tile_id(1, 2, 0).is_err());
        assert!(zxy_to_tile_id(27, 0, 0).is_err());
    }

    #[test]
    fn an_archive_reads_a_root_directory_tile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("one.pmtiles");
        let tile = gzip(b"mvt tile");
        let root = directory(&[Entry {
            tile_id: 0,
            offset: 0,
            length: tile.len() as u64,
            run_length: 1,
        }]);
        let mut bytes = header(
            (HEADER_LEN as u64, root.len() as u64),
            (0, 0),
            (HEADER_LEN as u64 + root.len() as u64, tile.len() as u64),
        )
        .to_vec();
        bytes.extend_from_slice(&root);
        bytes.extend_from_slice(&tile);
        fs::write(&path, bytes).expect("write archive");
        let archive = Archive::open(&path).expect("open archive");
        assert_eq!(archive.header().min_zoom, 0);
        assert!(is_pmtiles(&path));
        assert_eq!(archive.tile(0, 0, 0).unwrap().unwrap(), b"mvt tile");
        assert!(archive.tile(1, 0, 0).unwrap().is_none());
    }

    #[test]
    fn an_archive_follows_a_leaf_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("leaf.pmtiles");
        let tile = gzip(b"leaf tile");
        let leaf = directory(&[Entry {
            tile_id: zxy_to_tile_id(2, 1, 2).unwrap(),
            offset: 0,
            length: tile.len() as u64,
            run_length: 1,
        }]);
        let root = directory(&[Entry {
            tile_id: 5,
            offset: 0,
            length: leaf.len() as u64,
            run_length: 0,
        }]);
        let root_offset = HEADER_LEN as u64;
        let leaf_offset = root_offset + root.len() as u64;
        let data_offset = leaf_offset + leaf.len() as u64;
        let mut bytes = header(
            (root_offset, root.len() as u64),
            (leaf_offset, leaf.len() as u64),
            (data_offset, tile.len() as u64),
        )
        .to_vec();
        bytes.extend_from_slice(&root);
        bytes.extend_from_slice(&leaf);
        bytes.extend_from_slice(&tile);
        fs::write(&path, bytes).expect("write archive");
        let archive = Archive::open(&path).expect("open archive");
        assert_eq!(archive.tile(2, 1, 2).unwrap().unwrap(), b"leaf tile");
        let cached = archive.leaves.lock().expect("cache");
        assert_eq!(cached.entries.len(), 1);
        assert!(cached.bytes > 0);
        drop(cached);
        let before = archive.leaves.lock().expect("cache").clock;
        assert!(archive.tile(2, 0, 0).unwrap().is_none());
        assert!(archive.leaves.lock().expect("cache").clock > before);
    }

    #[test]
    fn concurrent_leaf_lookups_share_one_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("concurrent.pmtiles");
        let tile = gzip(b"leaf tile");
        let leaf = directory(&[Entry {
            tile_id: zxy_to_tile_id(2, 1, 2).unwrap(),
            offset: 0,
            length: tile.len() as u64,
            run_length: 1,
        }]);
        let root = directory(&[Entry {
            tile_id: 5,
            offset: 0,
            length: leaf.len() as u64,
            run_length: 0,
        }]);
        let root_offset = HEADER_LEN as u64;
        let leaf_offset = root_offset + root.len() as u64;
        let data_offset = leaf_offset + leaf.len() as u64;
        let mut bytes = header(
            (root_offset, root.len() as u64),
            (leaf_offset, leaf.len() as u64),
            (data_offset, tile.len() as u64),
        )
        .to_vec();
        bytes.extend_from_slice(&root);
        bytes.extend_from_slice(&leaf);
        bytes.extend_from_slice(&tile);
        fs::write(&path, bytes).expect("write archive");
        let archive = Arc::new(Archive::open(&path).expect("open archive"));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let archive = Arc::clone(&archive);
                std::thread::spawn(move || archive.tile(2, 1, 2).unwrap().unwrap())
            })
            .collect();
        for thread in threads {
            assert_eq!(thread.join().expect("lookup thread"), b"leaf tile");
        }
        let cache = archive.leaves.lock().expect("cache");
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.loading.is_empty());
    }

    #[test]
    fn an_unknown_compression_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("compression.pmtiles");
        let mut bytes = header((HEADER_LEN as u64, 1), (0, 0), (0, 0));
        bytes[97] = 0;
        fs::write(&path, bytes).expect("write archive");
        let err = Archive::open(&path).expect_err("unknown compression refused");
        assert!(matches!(err, PmTilesError::Compression(0)), "{err}");
    }

    #[test]
    fn a_truncated_directory_is_refused_before_allocating_it() {
        let err = Directory::parse(vec![0x05]).expect_err("truncated directory");
        assert!(matches!(err, PmTilesError::Format(_)), "{err}");
    }

    #[test]
    fn a_compact_directory_finds_entries_across_blocks_and_wide_values() {
        let mut entries = Vec::new();
        for index in 0..(BLOCK_SIZE * 2 + 3) {
            entries.push(Entry {
                tile_id: (1_u64 << 40) + index as u64 * 7,
                offset: 5_000_000_000 + index as u64 * 11,
                length: 4_000_000_000 + index as u64,
                run_length: 1,
            });
        }
        let parsed = Directory::parse(directory(&entries)).expect("directory parses");
        assert_eq!(parsed.len(), entries.len());
        for entry in &entries {
            assert_eq!(parsed.lookup(entry.tile_id).unwrap(), Some(*entry));
            assert_eq!(parsed.lookup(entry.tile_id + 1).unwrap(), None);
        }
        assert_eq!(parsed.lookup(0).unwrap(), None);
        assert_eq!(
            parsed
                .lookup(entries.last().expect("entries").tile_id + 7)
                .unwrap(),
            None
        );

        let run = Entry {
            tile_id: 10,
            offset: 5_000_000_000,
            length: 4_000_000_000,
            run_length: 5_000_000_000,
        };
        let parsed = Directory::parse(directory(&[run])).expect("run directory parses");
        assert_eq!(parsed.lookup(10).unwrap(), Some(run));
        assert_eq!(parsed.lookup(5_000_000_009).unwrap(), Some(run));
        assert_eq!(parsed.lookup(5_000_000_010).unwrap(), None);
    }

    #[test]
    fn a_compact_directory_continues_offsets_across_blocks() {
        let mut entries = Vec::new();
        let mut offset = 0_u64;
        for index in 0..(BLOCK_SIZE * 2 + 5) {
            let length = 3 + index as u64 % 7;
            entries.push(Entry {
                tile_id: 100 + index as u64 * 3,
                offset,
                length,
                run_length: 1,
            });
            offset += length;
        }
        let parsed = Directory::parse(directory(&entries)).expect("directory parses");
        for entry in &entries {
            assert_eq!(parsed.lookup(entry.tile_id).unwrap(), Some(*entry));
        }
    }

    #[test]
    fn the_leaf_cache_is_bounded_and_keeps_recent_entries() {
        let empty = || Arc::new(Directory::parse(directory(&[])).expect("empty directory parses"));
        let limit = (empty().heap_bytes() + CACHED_LEAF_OVERHEAD) * 2;
        let mut cache = LeafCache::new(limit);
        cache.insert((0, 1), empty());
        cache.insert((0, 2), empty());
        assert!(cache.get((0, 1)).is_some());
        cache.insert((0, 3), empty());
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.entries.contains_key(&(0, 1)));
        assert!(!cache.entries.contains_key(&(0, 2)));
        assert!(cache.entries.contains_key(&(0, 3)));
        assert!(cache.bytes <= cache.limit);
    }

    #[test]
    fn a_raster_archive_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("raster.pmtiles");
        let mut bytes = header((HEADER_LEN as u64, 1), (0, 0), (0, 0));
        bytes[99] = 2;
        let root = directory(&[Entry {
            tile_id: 0,
            offset: 0,
            length: 0,
            run_length: 1,
        }]);
        let mut all = bytes.to_vec();
        all.extend_from_slice(&root);
        fs::write(&path, all).expect("write archive");
        let err = Archive::open(&path).expect_err("raster is refused");
        assert!(matches!(err, PmTilesError::TileType(2)), "{err}");
    }
}
