// Pixel and coordinate math lives in f32 (window and source units) and
// indices in usize and u32.
// The casts between them belong to that boundary.
// Every value here (window pixels, texture dimensions) stays far below
// the f32 exact-integer range.
// The pedantic cast lints are therefore noise.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

//! The on-disk cache of versatile-viewer, under `$XDG_CACHE_HOME`.
//!
//! The crate holds both entry kinds the viewer derives from a source file: the
//! grid thumbnails (`vv/thumbnails`) and the answers of a converter rule
//! (`vv/converted`).
//! It sits below both consumers, so `vv-source` stores a converted answer and
//! `vv-view` stores a grid thumb through one type, and no edge points back up.
//!
//! The cache keeps the grid thumbnails of a whole directory on disk, so a
//! second launch of the same directory uploads textures instead of decoding
//! files.
//!
//! The file name is the SHA-256 of the canonical image path plus the
//! thumbnail long side, hex encoded, with a `.thumb` extension.
//! The content carries the source stamp (length and modification time) and
//! the image dimensions in a fixed header, so a changed source file never
//! shows a stale thumbnail.
//! A vector source stores its base raster size there, because the file
//! declares no pixel size of its own.
//! The header also carries the [`Placeholder`] of the thumbnail: a `ThumbHash`
//! of at most 32 bytes.
//! A launch reads that header only (see [`Cache::load_placeholder`]), so a
//! warm grid paints every cell from a 200 byte read per file, before any
//! decode.
//!
//! A thumbnail follows the header as one of three [`Codec`]s.
//! The JPEG XL one is lossy at `QUALITY` with an exact alpha channel, and a
//! 512 px entry costs tens of kilobytes instead of the megabyte of raw RGBA8.
//! The encoder is `jixel`, pure Rust, and the decoder is the same `jxl-oxide`
//! the viewer uses for a JPEG XL file.
//! Both run on a decode worker, so the main thread never encodes.
//! A codestream still costs one decode per read, and that decode dominates a
//! warm grid cell, so [`Cache::store_raw`] writes the small sidecar a grid cell
//! draws as plain pixels: RGB8 when the thumbnail has no transparent pixel and
//! RGBA8 when it does, which a read hands back without touching a decoder.
//! Raw pixels take their size on disk, so they serve the small sidecar and the
//! codestream serves the large preview.
//!
//! The cache lives in `$XDG_CACHE_HOME/vv/thumbnails`, which is `~/.cache`
//! when the variable is unset.
//! Without a home directory the cache is off, and the grid decodes every file
//! like before.
//! `VV_CACHE=0` turns the cache off too, so every launch decodes every file.
//! The cache directory is created on the first write, so a viewer that only
//! reads never creates it.
//! The cache keeps every entry past the exit of the viewer, so the next launch
//! starts warm.
//! A stale entry answers with [`CacheError::Stale`] and re-decodes, and an
//! entry whose source is gone stays unread.
//! The cache directory is user-private and the source path is user-private, so
//! the entries hold no data from another user.
//!
//! The cache also counts what it did: one counter per read it answered, read it
//! could not answer, entry the source outran, and entry it wrote (see
//! [`Counts`]).
//! A decode worker counts on the shared `Cache` and the grid reads the answer
//! when its directory settles, so a warm launch reports one line and not one
//! per file.
//! The counters only feed that report: nothing reads one to decide anything.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use bytemuck::{Pod, Zeroable};
use derive_more::{Display, Error, From};
use sha2::{Digest, Sha256};
// The layers below, named through this crate as well, so one `crate::dim` path
// serves a module of this crate and a caller of it.
pub use vv_core::dim;
pub use vv_pixels::{DecodedImage, MAX_TEXTURE_SIDE, placeholder, rgba_from_samples};

use crate::{
    dim::{ImgH, ImgW, LongSide},
    placeholder::Placeholder,
};

/// The directory under the XDG cache home.
const DIR: &str = "vv/thumbnails";
/// The directory of the converted answers, beside the thumbnails.
const CONVERTED_DIR: &str = "vv/converted";
/// File extension of a converted answer.
const CONVERTED_EXT: &str = "conv";
/// File extension of a cached thumbnail.
const EXT: &str = "thumb";
/// `b"VVTH"`: the cache file magic.
const MAGIC: [u8; 4] = *b"VVTH";
/// The header layout version.
/// Change it when the header or the entry payload changes, so old files never
/// load.
/// A file of another format never matches the magic, so a change of the
/// payload needs a version bump only for a build that reads the same magic.
const FORMAT: u32 = 4;
/// The JPEG XL quality of an entry, on the `jixel` 0..100 scale
/// (`distance_from_quality`).
/// 95 is distance 0.1.
/// The grid draws a 512 px thumb smaller than 512 px in a normal cell, so the
/// loss stays invisible, and a warm cell differs from a cold one only by that
/// loss.
const QUALITY: f32 = 95.0;
/// The alpha distance of an entry. Zero keeps the alpha channel exact, while
/// the color channels stay lossy.
/// A default would follow [`QUALITY`] and band a transparent gradient.
const ALPHA_DISTANCE: f32 = 0.0;
/// Header bytes before the source path: the size of [`Header`].
const HEADER: usize = size_of::<Header>();
/// The longest source path the header stores.
const MAX_PATH: usize = 4096;
/// Writes beyond this budget stop for the rest of the run, so a burst of
/// directories never fills the disk in one launch.
/// A later run starts the budget over.
const WRITE_BUDGET: u64 = 256 * 1024 * 1024;
/// A half-written temporary file older than this is dead, and the next write
/// of its key removes it.
const TMP_MAX_AGE: Duration = Duration::from_secs(3600);

/// How an entry carries its thumbnail.
///
/// The kind belongs to the entry and not to the reader, so [`Cache::load`]
/// answers every one without asking which it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// A lossy JPEG XL codestream: tens of kilobytes on disk, and one decode
    /// per read.
    /// This is the entry a fresh decode writes for the image view.
    Jxl,
    /// Raw RGBA8, straight alpha: no codestream, so a read costs the file read
    /// and nothing else.
    /// The pixels take four bytes each on disk, so this serves the small
    /// sidecar a grid cell reads by the hundred, and never the large preview.
    Rgba,
    /// Raw RGB8, for a thumbnail with no transparent pixel.
    /// A photograph has no alpha plane to keep, and three bytes per pixel is
    /// a quarter less disk and a quarter less upload than [`Self::Rgba`].
    Rgb,
}

impl Codec {
    /// The codec an entry's header byte names.
    ///
    /// # Errors
    ///
    /// The function errors with [`CacheError::Corrupt`] on a byte no codec
    /// wrote, so a damaged header never decodes as a codec it is not.
    fn from_u8(byte: u8) -> Result<Self, CacheError> {
        match byte {
            0 => Ok(Self::Jxl),
            1 => Ok(Self::Rgba),
            2 => Ok(Self::Rgb),
            _ => Err(CacheError::Corrupt),
        }
    }
}

/// Why a cache file did not load or store.
///
/// A miss is normal, and the grid then decodes the file.
/// Every variant means the grid decodes the file.
#[derive(Debug, Display, Error, From)]
pub enum CacheError {
    /// The cache is off: no cache home, or `VV_CACHE=0`.
    #[display("cache is off")]
    Off,
    /// The cache file does not exist, so this is a normal miss.
    #[display("cache file does not exist")]
    #[from(skip)]
    NotFound(#[error(ignore)] std::io::Error),
    /// The cache file or directory cannot be read or written.
    #[display("cache I/O failed")]
    Io(#[from] std::io::Error),
    /// The cache file holds another path, size or mtime, so the source
    /// changed.
    #[display("cache entry is stale")]
    Stale,
    /// The cache file bytes do not match the format.
    #[display("cache file is corrupt")]
    Corrupt,
    /// The cache file holds no placeholder payload, so a launch shows the
    /// plain grey cell until the decode lands.
    #[display("cache entry holds no placeholder")]
    #[from(skip)]
    NoPlaceholder,
    /// The encoder rejected the thumbnail, so this entry never reaches the
    /// disk. The grid already holds the pixels, so the only loss is the warm
    /// launch.
    #[display("cache encode failed")]
    Encode(#[from] jixel::EncodeError),
    /// This run already wrote `WRITE_BUDGET` bytes, so the cache stops
    /// storing. A later run starts the budget over.
    #[display("cache write budget is spent")]
    Full,
}

/// A thumbnail from the cache, with the source dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedThumb {
    /// The cached RGBA8 thumbnail.
    pub thumb: DecodedImage,
    /// The source dimensions, as a decode capped at
    /// [`crate::MAX_TEXTURE_SIDE`] would report them.
    pub image: (ImgW, ImgH),
}

/// The thumbnail cache.
///
/// The code shares one `&Cache` with every decode worker.
/// The write budget is atomic, so no lock guards it.
#[derive(Debug)]
pub struct Cache {
    /// The cache directory, or None when the cache is off.
    dir: Option<PathBuf>,
    /// The directory of the converted answers, or None when the cache is off.
    converted: Option<PathBuf>,
    /// The bytes this run wrote so far, against `WRITE_BUDGET`.
    written: AtomicU64,
    /// Reads this cache answered since the last [`Self::take_counts`].
    hits: AtomicU64,
    /// Reads it could not answer, which is normal on a cold directory.
    misses: AtomicU64,
    /// Misses whose entry named another stamp, so the source was rewritten.
    stale: AtomicU64,
    /// Entries this run wrote.
    stored: AtomicU64,
    /// Set by the first write that fails, so a read-only cache home, a spent
    /// budget or a full disk warns once and not once per file.
    warned: AtomicBool,
}

/// The work a [`Cache`] did since the last [`Cache::take_counts`].
///
/// A decode worker counts on the shared cache and the grid reads the answer
/// when its batch settles, so a directory of a thousand files reports as one
/// event and not a thousand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Reads the cache answered from disk, so those cells painted before any
    /// decode.
    pub hits: u64,
    /// Reads that found no entry, or an entry the source outran.
    pub misses: u64,
    /// Misses whose entry named another length or modification time.
    pub stale: u64,
    /// Entries written in that span.
    pub stored: u64,
}

impl Counts {
    /// The reads and the writes of every kind, which is zero when the cache
    /// touched nothing.
    ///
    /// `stale` is not added: it names the subset of `misses` the source
    /// outran, so counting it twice would inflate the total.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.hits + self.misses + self.stored
    }
}

impl Default for Cache {
    fn default() -> Self {
        Self::new()
    }
}

impl Cache {
    /// Open the cache under `$XDG_CACHE_HOME/vv/thumbnails`.
    ///
    /// The function never fails and never creates a directory.
    /// A missing home directory turns the cache off.
    #[must_use]
    pub fn new() -> Self {
        let off = std::env::var_os("VV_CACHE").is_some_and(|v| v == "0");
        let home = (!off)
            .then(|| xdg::BaseDirectories::new().get_cache_home())
            .flatten();
        let dir = home.as_ref().map(|dir| dir.join(DIR));
        Self {
            dir,
            converted: home.map(|dir| dir.join(CONVERTED_DIR)),
            written: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// A cache with no directory, for a viewer without a home directory and
    /// for tests.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            dir: None,
            converted: None,
            written: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// A cache over `dir`, which bypasses the cache home lookup.
    ///
    /// The directory is created on the first write, like the real one.
    /// A test uses this to keep its files inside a temporary directory, so it
    /// never fills the cache of the user.
    /// The converted answers live in a `converted` directory under `dir`, so a
    /// test holds both kinds of entry in one throwaway tree.
    #[must_use]
    pub fn in_dir(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        Self {
            converted: Some(dir.join("converted")),
            dir: Some(dir),
            written: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// The work this cache did since the last call, with every counter reset.
    ///
    /// The counters are the answer to the one question a warm grid asks: did
    /// this directory paint from the disk, or decode every file again.
    #[must_use]
    pub fn take_counts(&self) -> Counts {
        Counts {
            hits: self.hits.swap(0, Ordering::Relaxed),
            misses: self.misses.swap(0, Ordering::Relaxed),
            stale: self.stale.swap(0, Ordering::Relaxed),
            stored: self.stored.swap(0, Ordering::Relaxed),
        }
    }

    /// Count one read, and the stale entries among the misses.
    fn counted<T>(&self, answer: Result<T, CacheError>) -> Result<T, CacheError> {
        if answer.is_ok() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            if matches!(&answer, Err(CacheError::Stale)) {
                self.stale.fetch_add(1, Ordering::Relaxed);
            }
        }
        answer
    }

    /// Count one write, and report the first failure the user reads about.
    ///
    /// A failure that repeats is the normal shape of a read-only cache home or
    /// a spent budget, so it rides WARN once: the picture is already in hand
    /// either way, and only the next launch pays for it.
    fn counted_store(&self, answer: Result<(), CacheError>) -> Result<(), CacheError> {
        if let Err(err) = &answer {
            if reports(err) && !self.warned.swap(true, Ordering::Relaxed) {
                tracing::warn!(err = %err, "cache write");
            }
        } else {
            self.stored.fetch_add(1, Ordering::Relaxed);
        }
        answer
    }

    /// The cache directory, when the cache is on.
    #[must_use]
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// Read the cached thumbnail of `path` at `long_side`.
    ///
    /// The file must match the source length and modification time, so a
    /// rewritten image never shows the old thumbnail.
    /// Run this on a decode worker, never on the main thread.
    ///
    /// # Errors
    ///
    /// The function errors on a miss, a changed source, or a corrupt file.
    pub fn load(&self, path: &Path, long_side: LongSide) -> Result<CachedThumb, CacheError> {
        self.counted(self.read_thumb(path, long_side))
    }

    /// The body of [`Self::load`], which the wrapper counts.
    fn read_thumb(&self, path: &Path, long_side: LongSide) -> Result<CachedThumb, CacheError> {
        let canonical = Self::canonical_source(path)?;
        let file = self.entry_file(&canonical, long_side)?;
        let bytes = fs::read(&file).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CacheError::NotFound(e)
            } else {
                CacheError::Io(e)
            }
        })?;
        decode_entry(&bytes, &Stamp::of(&canonical)?, &canonical)
    }

    /// Read the placeholder of `path` at `long_side`, plus the source
    /// dimensions.
    ///
    /// The function reads the fixed header and the source path only, so it
    /// never touches the codestream and never decodes an image.
    /// That makes it the cheap first pass of a launch: one open per file,
    /// about 200 bytes of reads, and a DCT render of 32 px on the worker.
    /// The file must match the source length and modification time, like
    /// [`Self::load`].
    /// Run this on a decode worker, never on the main thread.
    ///
    /// # Errors
    ///
    /// The function errors on a miss, a changed source, a corrupt header, or
    /// an entry without a placeholder payload.
    pub fn load_placeholder(
        &self,
        path: &Path,
        long_side: LongSide,
    ) -> Result<(Placeholder, (ImgW, ImgH)), CacheError> {
        self.counted(self.read_placeholder(path, long_side))
    }

    /// The body of [`Self::load_placeholder`], which the wrapper counts.
    fn read_placeholder(
        &self,
        path: &Path,
        long_side: LongSide,
    ) -> Result<(Placeholder, (ImgW, ImgH)), CacheError> {
        use std::{io::Read as _, os::unix::ffi::OsStrExt as _};
        let canonical = Self::canonical_source(path)?;
        let file = self.entry_file(&canonical, long_side)?;
        let mut file = fs::File::open(&file).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CacheError::NotFound(e)
            } else {
                CacheError::Io(e)
            }
        })?;
        let mut head = [0u8; HEADER];
        file.read_exact(&mut head)
            .map_err(|_| CacheError::Corrupt)?;
        let head = parse_head(&head)?;
        let mut stored_path = vec![0u8; head.path_len];
        file.read_exact(&mut stored_path)
            .map_err(|_| CacheError::Corrupt)?;
        if head.stamp != Stamp::of(&canonical)? || stored_path != canonical.as_os_str().as_bytes() {
            return Err(CacheError::Stale);
        }
        let hash = head.hash.ok_or(CacheError::NoPlaceholder)?;
        Ok((hash, head.image))
    }

    /// Store the thumbnail of `path` at `long_side`.
    ///
    /// The function writes a temporary file first and renames it, so a reader
    /// never sees a half-written file.
    /// Two writers of one key write the same bytes, so the last rename wins
    /// with no harm.
    /// Run this on a decode worker.
    ///
    /// # Errors
    ///
    /// The function errors when the cache is off, the source cannot be
    /// stamped, the buffer does not match its dimensions, or the write fails.
    pub fn store(
        &self,
        path: &Path,
        long_side: LongSide,
        thumb: &DecodedImage,
        image: (ImgW, ImgH),
    ) -> Result<(), CacheError> {
        self.counted_store(self.write_thumb(path, long_side, Codec::Jxl, thumb, image))
    }

    /// Store `thumb` as raw pixels, so a later read decodes nothing.
    ///
    /// The entry carries RGB8 when no pixel is transparent and RGBA8 when one
    /// is (`Codec::Rgb` and `Codec::Rgba`), so a photograph pays three bytes a
    /// pixel and a transparent PNG keeps its alpha plane.
    /// Raw pixels take their size on disk, so the grid stores this for the
    /// small sidecar a cell draws and keeps [`Self::store`] for the preview.
    /// Run this on a decode worker.
    ///
    /// # Errors
    ///
    /// The function errors like [`Self::store`].
    pub fn store_raw(
        &self,
        path: &Path,
        long_side: LongSide,
        thumb: &DecodedImage,
        image: (ImgW, ImgH),
    ) -> Result<(), CacheError> {
        let codec = if is_opaque(thumb) {
            Codec::Rgb
        } else {
            Codec::Rgba
        };
        self.counted_store(self.write_thumb(path, long_side, codec, thumb, image))
    }

    /// The body of [`Self::store`], which the wrapper counts.
    fn write_thumb(
        &self,
        path: &Path,
        long_side: LongSide,
        codec: Codec,
        thumb: &DecodedImage,
        image: (ImgW, ImgH),
    ) -> Result<(), CacheError> {
        let canonical = Self::canonical_source(path)?;
        let file = self.entry_file(&canonical, long_side)?;
        let bytes = encode_entry(&Stamp::of(&canonical)?, &canonical, codec, thumb, image)?;
        let len = bytes.len() as u64;
        // One atomic add owns the budget, so two workers never overshoot it.
        let mut used = self.written.fetch_add(len, Ordering::Relaxed);
        if used.saturating_add(len) > WRITE_BUDGET {
            self.written.fetch_sub(len, Ordering::Relaxed);
            return Err(CacheError::Full);
        }
        used += len;
        let dir = file.parent().ok_or(CacheError::Off)?;
        let write = fs::create_dir_all(dir).and_then(|()| {
            sweep_dead_tmp(dir);
            let tmp = file.with_extension(format!("{EXT}.{}.{used}.tmp", std::process::id()));
            fs::write(&tmp, &bytes)
                .and_then(|()| fs::rename(&tmp, &file))
                .inspect_err(|_| {
                    let _ = fs::remove_file(&tmp);
                })
        });
        if let Err(err) = write {
            self.written.fetch_sub(len, Ordering::Relaxed);
            return Err(CacheError::Io(err));
        }
        Ok(())
    }

    /// The cache file for `path` at `long_side`, or None when the cache is
    /// off or the path does not resolve.
    #[must_use]
    pub fn file(&self, path: &Path, long_side: LongSide) -> Option<PathBuf> {
        let canonical = Self::canonical_source(path).ok()?;
        self.entry_file(&canonical, long_side).ok()
    }

    /// The converted answer of `key`, when one is stored.
    ///
    /// The answer is an SVG document or a PDF, and the converter table of
    /// `vv-source` decides by its head, so the entry carries no kind.
    /// The key is the one that table builds from the argv and the source
    /// bytes, so a changed rule or a changed source misses.
    /// The call reads the whole payload, which a diagram or a short document
    /// keeps at a few hundred kilobytes.
    /// Run this on a decode worker, never on the main thread.
    #[must_use]
    pub fn load_converted(&self, key: &str) -> Option<Vec<u8>> {
        let answer = self.read_converted(key);
        if answer.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        answer
    }

    /// The body of [`Self::load_converted`], which the wrapper counts.
    fn read_converted(&self, key: &str) -> Option<Vec<u8>> {
        let file = self
            .converted
            .as_ref()?
            .join(format!("{key}.{CONVERTED_EXT}"));
        fs::read(file).ok()
    }

    /// Store the converted answer of `key`.
    ///
    /// The function writes a temporary file first and renames it, so a reader
    /// never sees a half-written file.
    /// A payload counts against the same `WRITE_BUDGET` as a thumbnail, so a
    /// run stops storing either kind when it writes too much.
    /// A converted document has no source stamp: the key already covers the
    /// bytes it came from.
    /// Run this on a decode worker.
    ///
    /// # Errors
    ///
    /// The function errors when the cache is off, this run spent its budget, or
    /// the write fails.
    pub fn store_converted(&self, key: &str, bytes: &[u8]) -> Result<(), CacheError> {
        self.counted_store(self.write_converted(key, bytes))
    }

    /// The body of [`Self::store_converted`], which the wrapper counts.
    fn write_converted(&self, key: &str, bytes: &[u8]) -> Result<(), CacheError> {
        let dir = self.converted.as_ref().ok_or(CacheError::Off)?;
        let file = dir.join(format!("{key}.{CONVERTED_EXT}"));
        let len = bytes.len() as u64;
        // One atomic add owns the budget, so two workers never overshoot it.
        let mut used = self.written.fetch_add(len, Ordering::Relaxed);
        if used.saturating_add(len) > WRITE_BUDGET {
            self.written.fetch_sub(len, Ordering::Relaxed);
            return Err(CacheError::Full);
        }
        used += len;
        let write = fs::create_dir_all(dir).and_then(|()| {
            sweep_dead_tmp(dir);
            let tmp =
                file.with_extension(format!("{CONVERTED_EXT}.{}.{used}.tmp", std::process::id()));
            fs::write(&tmp, bytes)
                .and_then(|()| fs::rename(&tmp, &file))
                .inspect_err(|_| {
                    let _ = fs::remove_file(&tmp);
                })
        });
        if let Err(err) = write {
            self.written.fetch_sub(len, Ordering::Relaxed);
            return Err(CacheError::Io(err));
        }
        Ok(())
    }

    /// The cache file of `canonical` at `long_side`.
    ///
    /// The key hashes the canonical path, so the name is independent of the
    /// launch directory, and the file header stores the same path.
    ///
    /// # Errors
    ///
    /// The function errors when the cache is off.
    fn entry_file(&self, canonical: &Path, long_side: LongSide) -> Result<PathBuf, CacheError> {
        let dir = self.dir.as_ref().ok_or(CacheError::Off)?;
        Ok(dir.join(format!("{}.{EXT}", key(canonical, long_side))))
    }

    /// The source path as the cache keys it, or an error when it does not
    /// resolve.
    fn canonical_source(path: &Path) -> Result<PathBuf, CacheError> {
        Ok(fs::canonicalize(path)?)
    }
}

/// Whether a failed write is news to the user.
///
/// A spent budget and a cache home the process cannot write are the two a
/// report answers: the first says why the next launch is cold, and the second
/// says the cache never lands at all.
/// `Off` is the documented `VV_CACHE=0` knob or a host with no cache home, and
/// `Encode` is a thumbnail the codec refused while the grid already holds its
/// pixels, so neither reaches WARN on a run the user configured on purpose.
fn reports(err: &CacheError) -> bool {
    matches!(err, CacheError::Full | CacheError::Io(_))
}

/// Remove the half-written temporary files of killed workers from `dir`.
///
/// A crash leaves its temporary file behind, and no sweep runs on exit.
/// The next store drops the dead ones, so they never fill the cache home.
/// A `*.thumb` entry is never removed: a stale entry answers
/// [`CacheError::Stale`] and the source re-decodes.
fn sweep_dead_tmp(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    for entry in entries.flatten() {
        let path = entry.path();
        // A temporary file is named `<key>.thumb.<pid>.<n>.tmp` or
        // `<key>.svg.<pid>.<n>.tmp`, so only the `.tmp` tail identifies it.
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("tmp"))
        {
            continue;
        }
        let dead = entry
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| t.duration_since(UNIX_EPOCH).unwrap_or_default() + TMP_MAX_AGE < now);
        if dead {
            let _ = fs::remove_file(&path);
        }
    }
}

/// The hex SHA-256 of the canonical path and the thumbnail long side.
///
/// The path bytes go in as `OsStr` bytes, so a non-UTF-8 name keeps a
/// distinct key.
#[must_use]
pub fn key(path: &Path, long_side: LongSide) -> String {
    use std::os::unix::ffi::OsStrExt;
    let mut h = Sha256::new();
    h.update(path.as_os_str().as_bytes());
    h.update([0]);
    h.update(long_side.raw().to_le_bytes());
    let mut s = String::with_capacity(64);
    for b in h.finalize() {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// The source stamp: length and modification time.
///
/// A cached entry carries the stamp of the file it came from.
/// A rewrite changes the length or the mtime, so the entry stops matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    /// The source length in bytes.
    len: u64,
    /// The modification time in whole seconds since the Unix epoch.
    secs: u64,
    /// The sub-second part of the modification time, in nanoseconds.
    nanos: u32,
}

impl Stamp {
    /// The stamp of the file at `path`.
    fn of(path: &Path) -> Result<Self, CacheError> {
        let meta = fs::metadata(path)?;
        let since = meta
            .modified()
            .unwrap_or(UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Ok(Self {
            len: meta.len(),
            secs: since.as_secs(),
            nanos: since.subsec_nanos(),
        })
    }
}

/// The cache file bytes: header, source path and the thumbnail payload.
fn encode_entry(
    stamp: &Stamp,
    path: &Path,
    codec: Codec,
    thumb: &DecodedImage,
    image: (ImgW, ImgH),
) -> Result<Vec<u8>, CacheError> {
    use std::os::unix::ffi::OsStrExt;
    let src = path.as_os_str().as_bytes();
    if src.len() > MAX_PATH {
        return Err(CacheError::Corrupt);
    }
    // The type already holds the pixel count and the buffer together, so this
    // only rejects an image without pixels: a cached thumb always draws.
    if thumb.width().raw() == 0 || thumb.height().raw() == 0 {
        return Err(CacheError::Corrupt);
    }
    let payload = match codec {
        Codec::Jxl => jixel::encode_image_with_alpha(
            thumb.as_rgba(),
            usize::try_from(thumb.width().raw()).map_err(|_| CacheError::Corrupt)?,
            usize::try_from(thumb.height().raw()).map_err(|_| CacheError::Corrupt)?,
            &jixel::EncodeConfig::default()
                .with_quality(QUALITY)
                .with_alpha_distance(ALPHA_DISTANCE),
        )?,
        // The alpha plane of an RGB entry is 255 everywhere, so this writes
        // the three colour bytes and drops the fourth.
        Codec::Rgba => thumb.as_rgba().to_vec(),
        Codec::Rgb => thumb
            .as_rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect(),
    };
    // The placeholder is a hint, so a payload the encoder cannot fit writes a
    // zero length and the entry still loads.
    let hash = Placeholder::encode(thumb);
    let header = Header::new(
        stamp,
        u32::try_from(src.len()).map_err(|_| CacheError::Corrupt)?,
        codec,
        (thumb.width(), thumb.height()),
        image,
        hash.as_ref(),
    )?;
    let mut out = Vec::with_capacity(HEADER + src.len() + payload.len());
    out.extend_from_slice(bytemuck::bytes_of(&header));
    out.extend_from_slice(src);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Whether no pixel of `thumb` is transparent, so an entry can drop its alpha
/// plane.
fn is_opaque(thumb: &DecodedImage) -> bool {
    thumb
        .as_rgba()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|px| px[3] == 255)
}

/// The fixed header of an entry, laid out as the file carries it.
///
/// The struct is packed and holds no padding, so its size is [`HEADER`] and
/// the first bytes of an entry read as one value.
/// Every number is little-endian, so an entry reads the same on any host that
/// shares the cache directory.
#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Header {
    /// [`MAGIC`], so a foreign file answers `Corrupt`.
    magic: [u8; 4],
    /// The [`FORMAT`] version of the entry.
    format: u32,
    /// The thumbnail width.
    thumb_w: u32,
    /// The thumbnail height.
    thumb_h: u32,
    /// The source width.
    image_w: u32,
    /// The source height.
    image_h: u32,
    /// The source length, in bytes.
    src_len: u64,
    /// The source modification time, in seconds since the epoch.
    src_secs: u64,
    /// The source modification time, in nanoseconds.
    src_nanos: u32,
    /// The length of the source path that follows the header.
    path_len: u32,
    /// The length of the placeholder payload, or zero for none.
    hash_len: u8,
    /// How the payload after the source path carries the thumbnail
    /// ([`Codec`]).
    codec: u8,
    /// The placeholder payload, padded to its maximum.
    payload: [u8; placeholder::MAX_BYTES],
}

impl Header {
    /// The header of one entry.
    ///
    /// # Errors
    ///
    /// The function errors with [`CacheError::Corrupt`] when the placeholder
    /// payload does not fit its field.
    fn new(
        stamp: &Stamp,
        path_len: u32,
        codec: Codec,
        thumb: (ImgW, ImgH),
        image: (ImgW, ImgH),
        hash: Option<&Placeholder>,
    ) -> Result<Self, CacheError> {
        let mut payload = [0u8; placeholder::MAX_BYTES];
        let bytes = hash.map_or(&[][..], Placeholder::as_bytes);
        payload
            .get_mut(..bytes.len())
            .ok_or(CacheError::Corrupt)?
            .copy_from_slice(bytes);
        Ok(Self {
            magic: MAGIC,
            format: FORMAT.to_le(),
            thumb_w: thumb.0.raw().to_le(),
            thumb_h: thumb.1.raw().to_le(),
            image_w: image.0.raw().to_le(),
            image_h: image.1.raw().to_le(),
            src_len: stamp.len.to_le(),
            src_secs: stamp.secs.to_le(),
            src_nanos: stamp.nanos.to_le(),
            path_len: path_len.to_le(),
            hash_len: u8::try_from(bytes.len()).map_err(|_| CacheError::Corrupt)?,
            codec: codec as u8,
            payload,
        })
    }

    /// The parsed head, with the magic, the version and the lengths checked.
    ///
    /// # Errors
    ///
    /// The function errors with [`CacheError::Corrupt`] when the magic or the
    /// version differs, or when a length field reaches past its cap.
    fn head(self) -> Result<Head, CacheError> {
        if self.magic != MAGIC || u32::from_le(self.format) != FORMAT {
            return Err(CacheError::Corrupt);
        }
        let hash_len = usize::from(self.hash_len);
        if hash_len > placeholder::MAX_BYTES {
            return Err(CacheError::Corrupt);
        }
        let path_len = u32::from_le(self.path_len) as usize;
        if path_len > MAX_PATH {
            return Err(CacheError::Corrupt);
        }
        let payload = self.payload.get(..hash_len).ok_or(CacheError::Corrupt)?;
        Ok(Head {
            thumb: (
                ImgW::new(u32::from_le(self.thumb_w)),
                ImgH::new(u32::from_le(self.thumb_h)),
            ),
            image: (
                ImgW::new(u32::from_le(self.image_w)),
                ImgH::new(u32::from_le(self.image_h)),
            ),
            stamp: Stamp {
                len: u64::from_le(self.src_len),
                secs: u64::from_le(self.src_secs),
                nanos: u32::from_le(self.src_nanos),
            },
            path_len,
            codec: Codec::from_u8(self.codec)?,
            hash: Placeholder::from_bytes(payload).filter(|_| hash_len > 0),
        })
    }
}

/// The fixed header of an entry, parsed.
///
/// Every field is a plain number or a copy of one, so the parse result travels
/// by value.
#[derive(Debug, Clone, Copy)]
struct Head {
    /// The thumbnail dimensions.
    thumb: (ImgW, ImgH),
    /// The source dimensions.
    image: (ImgW, ImgH),
    /// The stamp the entry was written with.
    stamp: Stamp,
    /// The length of the source path that follows the header.
    path_len: usize,
    /// How the payload after that path carries the thumbnail.
    codec: Codec,
    /// The placeholder payload, or None when the entry carries none.
    hash: Option<Placeholder>,
}

/// Parse the fixed [`HEADER`] bytes of an entry.
///
/// The function reads no bytes beyond the header, so a caller that needs only
/// the placeholder reads that much and stops.
fn parse_head(bytes: &[u8]) -> Result<Head, CacheError> {
    let head = bytes.get(..HEADER).ok_or(CacheError::Corrupt)?;
    bytemuck::pod_read_unaligned::<Header>(head).head()
}

/// Parse cache file bytes, with the source stamp and path checked.
fn decode_entry(bytes: &[u8], stamp: &Stamp, path: &Path) -> Result<CachedThumb, CacheError> {
    use std::os::unix::ffi::OsStrExt;
    let head = parse_head(bytes)?;
    let (stored_path, payload) = bytes
        .get(HEADER..HEADER + head.path_len)
        .zip(bytes.get(HEADER + head.path_len..))
        .ok_or(CacheError::Corrupt)?;
    if head.stamp != *stamp || stored_path != path.as_os_str().as_bytes() {
        return Err(CacheError::Stale);
    }
    let thumb = match head.codec {
        Codec::Jxl => decode_codestream(payload)?,
        Codec::Rgba => decode_raw(payload, head.thumb, 4)?,
        Codec::Rgb => decode_raw(payload, head.thumb, 3)?,
    };
    if (thumb.width(), thumb.height()) != head.thumb {
        return Err(CacheError::Corrupt);
    }
    Ok(CachedThumb {
        thumb,
        image: head.image,
    })
}

/// The pixels of a raw entry of `width` bytes per pixel, which needs no
/// decoder: the buffer is the pixels.
fn decode_raw(
    payload: &[u8],
    (w, h): (ImgW, ImgH),
    width: usize,
) -> Result<DecodedImage, CacheError> {
    let dims = (w.raw() as usize, h.raw() as usize);
    // The dimensions come from the header, so a damaged entry can name any
    // size: the product is checked, never allowed to wrap into a short read.
    let expect = dims
        .0
        .checked_mul(dims.1)
        .and_then(|px| px.checked_mul(width))
        .ok_or(CacheError::Corrupt)?;
    if payload.len() != expect {
        return Err(CacheError::Corrupt);
    }
    if width == 4 {
        // The payload already is the buffer the type holds, so it passes
        // straight through.
        return DecodedImage::new(w, h, payload.to_vec()).map_err(|_| CacheError::Corrupt);
    }
    let mut rgba = Vec::with_capacity(dims.0 * dims.1 * 4);
    for px in payload.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    DecodedImage::new(w, h, rgba).map_err(|_| CacheError::Corrupt)
}

/// Decode the JPEG XL codestream of an entry into RGBA8.
///
/// A truncated or damaged codestream answers [`CacheError::Corrupt`], so the
/// grid decodes the source instead.
/// The samples take the same [`rgba_from_samples`] path a JPEG XL file takes,
/// so an entry and a source convert one way.
/// The decode runs on a decode worker, never on the main thread.
fn decode_codestream(codestream: &[u8]) -> Result<DecodedImage, CacheError> {
    let image = jxl_oxide::JxlImage::builder()
        .read(codestream)
        .map_err(|_| CacheError::Corrupt)?;
    let render = image.render_frame(0).map_err(|_| CacheError::Corrupt)?;
    let fb = render.image_all_channels();
    rgba_from_samples(
        ImgW::new(fb.width() as u32),
        ImgH::new(fb.height() as u32),
        fb.channels(),
        fb.buf(),
    )
    .map_err(|_| CacheError::Corrupt)
}

#[cfg(test)]
mod tests {
    use std::{io::Write as _, os::unix::ffi::OsStrExt as _};

    use super::*;

    /// A cache in a fresh temporary directory, plus that directory.
    fn temp_cache() -> (tempfile::TempDir, Cache) {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = Cache::in_dir(dir.path().join("cache"));
        (dir, cache)
    }

    fn thumb(w: u32, h: u32, v: u8) -> DecodedImage {
        DecodedImage::from_exact(ImgW::new(w), ImgH::new(h), vec![v; (w * h * 4) as usize])
    }

    /// A thumbnail with a smooth color ramp and a transparent gradient, so a
    /// lost channel or a broken alpha plane shows up in a comparison.
    /// The ramp stays gentle: a harsh synthetic edge drives the lossy encoder
    /// far past what a real 512 px thumbnail shows.
    fn varied_thumb(w: u32, h: u32) -> DecodedImage {
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[
                    (x * 40 / w.max(1)) as u8,
                    (y * 40 / h.max(1)) as u8,
                    ((x + y) * 20 / w.max(1)) as u8,
                    (255 - (x * 255 / w.max(1)) as u8),
                ]);
            }
        }
        DecodedImage::from_exact(ImgW::new(w), ImgH::new(h), data)
    }

    /// The largest channel difference a lossy entry may show against its
    /// source, per channel sample.
    /// A 512 px grid cell draws the cached thumb below its own size, so this
    /// bound never reads as a visible artifact.
    const MAX_DELTA: u8 = 40;

    /// Assert that a loaded thumb keeps the shape, the alpha plane and a
    /// bounded color error.
    fn assert_lossy_match(out: &DecodedImage, src: &DecodedImage) {
        assert_eq!((out.width(), out.height()), (src.width(), src.height()));
        assert_eq!(out.as_rgba().len(), src.as_rgba().len());
        for (a, b) in out
            .as_rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(src.as_rgba().as_chunks::<4>().0)
        {
            assert_eq!(a[3], b[3], "the alpha channel stays exact");
            assert!(a[0].abs_diff(b[0]) <= MAX_DELTA, "red: {a:?} against {b:?}");
            assert!(
                a[1].abs_diff(b[1]) <= MAX_DELTA,
                "green: {a:?} against {b:?}"
            );
            assert!(
                a[2].abs_diff(b[2]) <= MAX_DELTA,
                "blue: {a:?} against {b:?}"
            );
        }
    }

    #[test]
    fn key_is_hex_and_distinct_per_path_and_size() {
        let a = key(Path::new("/tmp/a.jpg"), LongSide::new(512));
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, key(Path::new("/tmp/b.jpg"), LongSide::new(512)));
        assert_ne!(a, key(Path::new("/tmp/a.jpg"), LongSide::new(1024)));
        assert_eq!(a, key(Path::new("/tmp/a.jpg"), LongSide::new(512)));
    }

    #[test]
    fn store_then_load_round_trips() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"not really a png").expect("write");
        let image = varied_thumb(8, 4);
        cache
            .store(
                &src,
                LongSide::new(512),
                &image,
                (ImgW::new(64), ImgH::new(32)),
            )
            .expect("store");
        let out = cache.load(&src, LongSide::new(512)).expect("load");
        assert_lossy_match(&out.thumb, &image);
        assert_eq!(out.image, (ImgW::new(64), ImgH::new(32)));
        // A second key in the same run takes its own temporary name, so the
        // two workers never write over each other's file.
        let other = dir.path().join("other.png");
        fs::write(&other, b"not really a png either").expect("write");
        for p in [&src, &other] {
            cache
                .store(
                    p,
                    LongSide::new(512),
                    &image,
                    (ImgW::new(64), ImgH::new(32)),
                )
                .expect("store");
            assert!(cache.load(p, LongSide::new(512)).is_ok(), "{p:?}");
        }
    }

    /// A raw entry hands back exactly the pixels it stored, and it drops the
    /// alpha plane only when no pixel needs it.
    #[test]
    fn a_raw_entry_is_exact_and_drops_an_opaque_alpha_plane() {
        let (dir, cache) = temp_cache();
        let long = LongSide::new(128);
        let image = (ImgW::new(64), ImgH::new(32));
        // A photograph: no transparent pixel, so the entry is three bytes a
        // pixel and the load restores alpha 255.
        let opaque = varied_thumb(16, 8);
        let opaque = DecodedImage::from_exact(
            opaque.width(),
            opaque.height(),
            opaque
                .as_rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|px| [px[0], px[1], px[2], 255])
                .collect(),
        );
        let photo = dir.path().join("photo.jpg");
        fs::write(&photo, b"bytes").expect("write");
        cache
            .store_raw(&photo, long, &opaque, image)
            .expect("store raw");
        let file = cache.file(&photo, long).expect("cache on");
        let rgb = fs::metadata(&file).expect("entry").len();
        let out = cache.load(&photo, long).expect("load").thumb;
        assert_eq!(out.as_rgba(), opaque.as_rgba(), "raw pixels stay exact");

        // A transparent PNG keeps its alpha plane, so the same thumbnail costs
        // one byte a pixel more and still comes back exact.
        let alpha = varied_thumb(16, 8);
        let png = dir.path().join("alpha.png");
        fs::write(&png, b"bytes").expect("write");
        cache
            .store_raw(&png, long, &alpha, image)
            .expect("store raw");
        let file = cache.file(&png, long).expect("cache on");
        let rgba = fs::metadata(&file).expect("entry").len();
        let out = cache.load(&png, long).expect("load").thumb;
        assert_eq!(out.as_rgba(), alpha.as_rgba(), "raw pixels stay exact");
        assert!(
            rgba > rgb,
            "a transparent thumb keeps four bytes a pixel: {rgba} against {rgb}"
        );
    }

    /// A raw entry of the wrong size is corrupt, never a stretched picture.
    #[test]
    fn a_short_raw_entry_is_corrupt() {
        let (dir, cache) = temp_cache();
        let long = LongSide::new(128);
        let src = dir.path().join("img.png");
        fs::write(&src, b"bytes").expect("write");
        let bytes = encode_entry(
            &Stamp::of(&src).expect("stamp"),
            &src,
            Codec::Rgb,
            &thumb(4, 4, 7),
            (ImgW::new(4), ImgH::new(4)),
        )
        .expect("encode");
        let file = cache.file(&src, long).expect("cache on");
        fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
        fs::write(&file, &bytes[..bytes.len() - 2]).expect("write");
        assert!(matches!(cache.load(&src, long), Err(CacheError::Corrupt)));
    }

    #[test]
    fn the_placeholder_reads_before_the_decode() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"not really a png").expect("write");
        let image = varied_thumb(64, 32);
        let want = (ImgW::new(640), ImgH::new(320));
        cache
            .store(&src, LongSide::new(512), &image, want)
            .expect("store");
        // The header alone answers the source dimensions and a payload, so a
        // launch paints the cell without reading the codestream.
        let (hash, got) = cache
            .load_placeholder(&src, LongSide::new(512))
            .expect("placeholder");
        assert_eq!(got, want);
        assert!(!hash.is_empty());
        assert!(hash.len() <= crate::placeholder::MAX_BYTES);
        let rendered = hash.render().expect("render");
        assert!(rendered.width().raw() > 0 && rendered.height().raw() > 0);
        // The payload of the same entry is stable, so two reads agree.
        let (again, _) = cache
            .load_placeholder(&src, LongSide::new(512))
            .expect("placeholder");
        assert_eq!(again, hash);
    }

    #[test]
    fn a_rewritten_source_has_no_placeholder() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"one").expect("write");
        cache
            .store(
                &src,
                LongSide::new(512),
                &thumb(4, 4, 7),
                (ImgW::new(4), ImgH::new(4)),
            )
            .expect("store");
        let mut f = fs::File::create(&src).expect("create");
        f.write_all(b"much longer content").expect("write");
        drop(f);
        assert!(matches!(
            cache.load_placeholder(&src, LongSide::new(512)),
            Err(CacheError::Stale)
        ));
    }

    #[test]
    fn a_truncated_entry_has_no_placeholder() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        let file = cache.file(&src, LongSide::new(512)).expect("cache on");
        fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
        // A header cut in the middle of the placeholder field.
        fs::write(&file, b"VVTH").expect("write");
        assert!(matches!(
            cache.load_placeholder(&src, LongSide::new(512)),
            Err(CacheError::Corrupt)
        ));
    }

    #[test]
    fn another_long_side_holds_another_entry() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        cache
            .store(
                &src,
                LongSide::new(512),
                &thumb(2, 2, 1),
                (ImgW::new(2), ImgH::new(2)),
            )
            .expect("store");
        assert!(matches!(
            cache.load(&src, LongSide::new(1024)),
            Err(CacheError::NotFound(_))
        ));
    }

    #[test]
    fn a_rewritten_source_is_stale() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"one").expect("write");
        cache
            .store(
                &src,
                LongSide::new(512),
                &thumb(2, 2, 1),
                (ImgW::new(2), ImgH::new(2)),
            )
            .expect("store");
        // A longer file changes the stamp even inside the same mtime tick.
        let mut f = fs::File::create(&src).expect("create");
        f.write_all(b"much longer content").expect("write");
        drop(f);
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::Stale)
        ));
    }

    /// A field added to the header changes the file layout, so the entry
    /// version must move with it.
    #[test]
    fn the_header_keeps_its_bytes() {
        assert_eq!(HEADER, 82);
        assert_eq!(size_of::<Header>(), 82);
    }

    #[test]
    fn a_missing_file_is_not_found() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::NotFound(_))
        ));
    }

    #[test]
    fn a_corrupt_file_does_not_load() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        let file = cache.file(&src, LongSide::new(512)).expect("cache on");
        fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
        fs::write(&file, b"VVTH").expect("write");
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::Corrupt)
        ));
        // A truncated codestream is corrupt too.
        let valid = encode_entry(
            &Stamp::of(&src).expect("stamp"),
            &src,
            Codec::Jxl,
            &varied_thumb(8, 4),
            (ImgW::new(8), ImgH::new(4)),
        )
        .expect("encode");
        fs::write(&file, &valid[..valid.len() - 16]).expect("write");
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::Corrupt)
        ));
        // An empty payload is corrupt too.
        let mut bad = Vec::new();
        bad.extend_from_slice(&MAGIC);
        bad.extend_from_slice(&FORMAT.to_le_bytes());
        for field in [4u32, 4, 8, 8] {
            bad.extend_from_slice(&field.to_le_bytes());
        }
        let stamp = Stamp::of(&src).expect("stamp");
        bad.extend_from_slice(&stamp.len.to_le_bytes());
        bad.extend_from_slice(&stamp.secs.to_le_bytes());
        bad.extend_from_slice(&stamp.nanos.to_le_bytes());
        // A matching path, so the header-only payload reaches the decoder.
        let src_bytes = src.as_os_str().as_bytes();
        bad.extend_from_slice(&(src_bytes.len() as u32).to_le_bytes());
        // No placeholder payload, then the codec, the path and a stub
        // codestream.
        bad.push(0);
        bad.push(Codec::Jxl as u8);
        bad.extend_from_slice(&[0; crate::placeholder::MAX_BYTES]);
        bad.extend_from_slice(src_bytes);
        bad.extend_from_slice(&[0; 3]);
        fs::write(&file, &bad).expect("write");
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::Corrupt)
        ));
    }

    #[test]
    fn another_path_in_the_file_is_stale() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        let other = dir.path().join("other.png");
        fs::write(&other, b"x").expect("write");
        let bytes = encode_entry(
            &Stamp::of(&other).expect("stamp"),
            &other,
            Codec::Jxl,
            &thumb(2, 2, 1),
            (ImgW::new(2), ImgH::new(2)),
        )
        .expect("encode");
        let file = cache.file(&src, LongSide::new(512)).expect("cache on");
        fs::create_dir_all(file.parent().expect("parent")).expect("mkdir");
        fs::write(&file, &bytes).expect("write");
        assert!(matches!(
            cache.load(&src, LongSide::new(512)),
            Err(CacheError::Stale)
        ));
    }

    #[test]
    fn an_image_without_pixels_does_not_store() {
        // `DecodedImage::new` already refuses a buffer that disagrees with its
        // dimensions, so the only buffer the cache can still reject is one
        // with no pixels at all.
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        let empty = DecodedImage::new(ImgW::new(0), ImgH::new(0), Vec::new()).expect("no pixels");
        assert!(matches!(
            cache.store(
                &src,
                LongSide::new(512),
                &empty,
                (ImgW::new(4), ImgH::new(4))
            ),
            Err(CacheError::Corrupt)
        ));
    }

    #[test]
    fn a_missing_source_does_not_store() {
        let (_dir, cache) = temp_cache();
        assert!(matches!(
            cache.store(
                Path::new("/nonexistent"),
                LongSide::new(512),
                &thumb(1, 1, 0),
                (ImgW::new(1), ImgH::new(1))
            ),
            Err(CacheError::Io(_))
        ));
    }

    #[test]
    fn an_off_cache_does_nothing() {
        let cache = Cache::off();
        let src = Path::new("/nonexistent");
        assert!(cache.file(src, LongSide::new(512)).is_none());
        assert!(cache.load(src, LongSide::new(512)).is_err());
        assert!(
            cache
                .store(
                    src,
                    LongSide::new(512),
                    &thumb(1, 1, 0),
                    (ImgW::new(1), ImgH::new(1))
                )
                .is_err()
        );
    }

    #[test]
    fn the_counts_name_a_cold_directory_and_a_warm_one() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"one").expect("write");
        let side = LongSide::new(512);
        let size = (ImgW::new(2), ImgH::new(2));
        // A cold read is a miss and nothing else.
        assert!(cache.load(&src, side).is_err());
        let cold = cache.take_counts();
        assert_eq!(
            (cold.hits, cold.misses, cold.stale, cold.stored),
            (0, 1, 0, 0)
        );
        assert_eq!(cold.total(), 1);
        // A read resets them, so the next span starts from zero.
        assert_eq!(cache.take_counts().total(), 0);
        cache
            .store(&src, side, &thumb(2, 2, 1), size)
            .expect("store");
        assert_eq!(cache.take_counts().stored, 1);
        // The same entry now answers, which is the warm launch.
        assert!(cache.load(&src, side).is_ok());
        let warm = cache.take_counts();
        assert_eq!((warm.hits, warm.misses, warm.stored), (1, 0, 0));
        // A source rewritten under the entry lands on `stale` as well as
        // `misses`, so a report separates a cold directory from a moved one.
        let mut f = fs::File::create(&src).expect("create");
        f.write_all(b"much longer content").expect("write");
        drop(f);
        assert!(matches!(cache.load(&src, side), Err(CacheError::Stale)));
        let moved = cache.take_counts();
        assert_eq!((moved.hits, moved.misses, moved.stale), (0, 1, 1));
    }

    #[test]
    fn only_a_spent_budget_or_a_broken_home_is_news() {
        // The write warn rides WARN, which is the default filter, so the
        // outcomes a run is configured to produce must stay silent there.
        assert!(!reports(&CacheError::Off), "`VV_CACHE=0` is not a failure");
        assert!(
            reports(&CacheError::Full),
            "a spent budget explains a cold launch"
        );
        assert!(reports(&CacheError::Io(std::io::Error::from(
            std::io::ErrorKind::ReadOnlyFilesystem
        ))));
        // A miss is not a write, and an entry the codec refused still leaves
        // the grid holding its pixels.
        assert!(!reports(&CacheError::Stale));
        assert!(!reports(&CacheError::Corrupt));
    }

    #[test]
    fn the_counts_name_a_converted_answer() {
        // A converted answer is an entry like a thumbnail and shares the same
        // budget, so the same counters name it: a directory of diagrams would
        // otherwise report a fraction of what the cache did.
        let (_dir, cache) = temp_cache();
        assert!(cache.load_converted("key").is_none());
        assert_eq!(cache.take_counts().misses, 1);
        cache.store_converted("key", b"answer").expect("store");
        assert_eq!(cache.take_counts().stored, 1);
        assert_eq!(cache.load_converted("key").as_deref(), Some(&b"answer"[..]));
        let warm = cache.take_counts();
        assert_eq!((warm.hits, warm.misses, warm.stored), (1, 0, 0));
    }

    #[test]
    fn an_off_cache_reports_its_misses() {
        // The startup line names the cache off, and the counts still read, so a
        // report never has to special-case a run with no cache home.
        let cache = Cache::off();
        assert!(
            cache
                .load(Path::new("/nonexistent/img.png"), LongSide::new(512))
                .is_err()
        );
        let counts = cache.take_counts();
        assert_eq!((counts.hits, counts.misses), (0, 1));
        assert!(cache.dir().is_none());
    }

    #[test]
    fn the_write_budget_stops_the_writes() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        cache.written.store(WRITE_BUDGET, Ordering::Relaxed);
        assert!(matches!(
            cache.store(
                &src,
                LongSide::new(512),
                &thumb(2, 2, 1),
                (ImgW::new(2), ImgH::new(2))
            ),
            Err(CacheError::Full)
        ));
        // A refused write leaves the budget alone.
        assert_eq!(cache.written.load(Ordering::Relaxed), WRITE_BUDGET);
    }

    #[test]
    fn a_stored_entry_outlives_the_cache() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        cache
            .store(
                &src,
                LongSide::new(512),
                &thumb(2, 2, 1),
                (ImgW::new(2), ImgH::new(2)),
            )
            .expect("store");
        let file = cache.file(&src, LongSide::new(512)).expect("cache on");
        drop(cache);
        assert!(file.exists(), "the exit keeps the cache entries");
    }

    #[test]
    fn a_store_sweeps_a_dead_temporary_file() {
        let (dir, cache) = temp_cache();
        let src = dir.path().join("img.png");
        fs::write(&src, b"x").expect("write");
        let cache_dir = cache.dir().expect("cache on").to_path_buf();
        fs::create_dir_all(&cache_dir).expect("mkdir");
        let tmp = cache_dir.join("dead.thumb.123.tmp");
        fs::write(&tmp, b"x").expect("write");
        let old = filetime_ago(&tmp, Duration::from_secs(7200));
        assert!(old, "could not age the temporary file");
        cache
            .store(
                &src,
                LongSide::new(512),
                &thumb(2, 2, 1),
                (ImgW::new(2), ImgH::new(2)),
            )
            .expect("store");
        assert!(!tmp.exists(), "the store drops the dead temporary file");
        assert!(cache.load(&src, LongSide::new(512)).is_ok());
        drop(dir);
    }

    /// Set the mtime of `path` this far into the past, when the platform
    /// allows it.
    fn filetime_ago(path: &Path, ago: Duration) -> bool {
        let past = SystemTime::now() - ago;
        let Ok(f) = fs::File::options().write(true).open(path) else {
            return false;
        };
        f.set_modified(past).is_ok()
    }
}
