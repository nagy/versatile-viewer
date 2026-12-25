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

//! The showable sources of versatile-viewer.
//!
//! Every source is a [`surface::Surface`], so the grid, the loader and the
//! image view ask for a plane at a scale and never for a file format.
//! [`open_surface`](surface::open_surface) sniffs the content with [`sign`]
//! and picks the backend: a raster file, an SVG document, a PDF, or a path a
//! converter rule claims.
//! A `.dot` or `.gv` file is the one source that converts with no rule of the
//! user: [`dot`] lays it out through `oxidot`, and through the Graphviz `dot`
//! binary when the host holds no `oxidot`.
//! A `.treemap` path opens [`treemap`], which draws its own sample tree in the
//! shape of the window rather than reading a document.
//! [`open_book_surface`](surface::open_book_surface) wraps a plane set of two
//! or more into [`book::BookSurface`], so a document shows as a book.
//! [`map`], [`pmtiles`], [`mvt`] and [`style`] are the file-backed vector map:
//! a local `PMTiles` archive, its MVT tiles and its sidecar style JSON. The
//! low-zoom world backdrop and locator box live in the private `world` module.
//!
//! No layer of this crate touches a GPU handle or a window, so the whole
//! surface API runs headless.
//! The decoder crates stay behind this seam: jxl-rs for JPEG XL, zune-jpeg for
//! JPEG, the `image` crate for the other common formats, resvg for SVG, and
//! hayro for PDF.
//! A scene document (`scene_file`) is the one source that carries no decoder: a
//! producer outside this process wrote the display list, so this crate reads a
//! version, a plane and the primitives and paints them.
//! The entries a converted source caches live in `vv-cache`, beside the grid
//! thumbnails, so one crate owns every derived byte on disk.

pub mod book;
pub mod convert;
pub(crate) mod decode;
pub mod dot;
mod jpeg;
pub mod map;
mod map_label;
pub mod mvt;
pub mod pdf;
mod pdf_scene;
pub mod pmtiles;
pub mod scene_file;
pub mod sign;
pub mod style;
pub mod surface;
pub mod svg;
#[cfg(test)]
mod test_jxl;
pub mod treemap;
mod vector_scene;
mod world;

// The layers below, named through this crate as well, so one `crate::dim` path
// serves a module of this crate and a caller of it.
pub use vv_cache as cache;
pub use vv_core::{dim, draw, region, scene};
pub use vv_pixels::{
    DecodeError, DecodedImage, MAX_TEXTURE_SIDE, cap_texture_side, downscale_rgba,
    downscale_rgba_ref, error, fitted, placeholder, resample_rgba,
};

pub use crate::decode::{
    decode_common, decode_common_bytes, decode_jxl, decode_jxl_bytes, decode_raster,
    decode_raster_bytes, measure_vector,
};
