//! SVG and SVGZ rasterization with `resvg` and `tiny-skia`.
//!
//! The module sniffs the file head, parses the bytes into a `usvg` tree and
//! paints the tree into an RGBA8 buffer.
//! It runs on a decode worker only, like every decoder.
//!
//! Sniffing reads content, never the file name.
//! The code skips a UTF-8 BOM, whitespace, XML comments, a processing
//! instruction and a doctype, then requires an `<svg` root.
//! A gzip header (`1f 8b`, the `.svgz` form) decompresses first, with a
//! `MAX_INPUT` cap, so a gzip bomb fails instead of filling memory.
//!
//! A vector file has no pixel size, so the code picks one.
//! `base_side` clamps the declared long side into `BASE_MIN_SIDE` (1024 px)
//! .. [``crate::MAX_TEXTURE_SIDE``]:
//! a 24 px icon bakes at 1024 px, so it zooms without turning to mush, and a
//! huge viewBox lands on the texture limit instead of a 200 MB buffer.
//! The aspect stays exact, so the base raster and the 512 px thumbnail share
//! one shape.
//!
//! `Vector` keeps the parsed tree, so [`Vector::render_region`] paints the
//! region the window shows at the scale it shows it, and a deep zoom never
//! stretches the base raster (see [`crate::region`]).
//! The image view holds one tree behind an `Arc` for the length of an open
//! image.
//!
//! External references never resolve: `resources_dir` stays `None` and the
//! code keeps the default image resolver, so an `<image href="file:///etc/passwd">`
//! draws nothing.
use std::{
    borrow::Cow,
    io::Read,
    path::Path,
    sync::{Arc, OnceLock},
};

use svgtypes::{Length, LengthUnit};

use crate::{
    DecodeError, DecodedImage, MAX_TEXTURE_SIDE, cap_texture_side,
    dim::{ImgH, ImgW, LongSide},
    surface::Size,
};

/// The smallest long side the code bakes for a vector file.
///
/// Many SVGs declare icon sizes (16 to 48 px), and baking at 24 px falls apart
/// at the first zoom step.
/// 1024 px costs 4 MB of RGBA once and covers a normal window at fit.
pub(crate) const BASE_MIN_SIDE: LongSide = LongSide::new(1024);

/// The most bytes the code reads or decompresses for one vector file, which
/// bounds a gzip bomb and a pathological file alike.
const MAX_INPUT: usize = 32 * 1024 * 1024;

/// The head the code sniffs, and the head it reads of a decompressed stream.
const HEAD: usize = 8 * 1024;

/// The size usvg assumes for an SVG without width, height or viewBox.
const DEFAULT_SIDE: f32 = 100.0;

/// A parsed SVG, ready to paint at any size.
///
/// The tree holds geometry with text already turned into paths, so it paints
/// again at any scale without the font database and without another XML parse.
#[derive(Debug)]
pub struct Vector {
    tree: usvg::Tree,
    /// The primitive list of this document, built by the first caller that asks
    /// for one.
    ///
    /// The answer is kept whole, so a document that a list cannot express costs
    /// the walk up to the feature it names, and a caller that asks again reads
    /// the same answer.
    scene: OnceLock<Result<Arc<[crate::scene::Primitive]>, crate::vector_scene::Unsupported>>,
}

impl Vector {
    fn new(tree: usvg::Tree) -> Self {
        Self {
            tree,
            scene: OnceLock::new(),
        }
    }

    /// The primitives of this document, or the feature that keeps it a raster.
    ///
    /// A list draws at any zoom, so a document that answers one needs no region
    /// patch.
    pub(crate) fn primitives(
        &self,
    ) -> Result<Arc<[crate::scene::Primitive]>, crate::vector_scene::Unsupported> {
        // The tree paints in declared units and the plane is a base raster, so
        // the list carries the factor `render_region` applies to the same tree.
        let space = kurbo::Affine::scale(f64::from(1.0 / self.declared_per_base()));
        self.scene
            .get_or_init(|| crate::vector_scene::primitives(&self.tree, space).map(Arc::from))
            .clone()
    }

    /// The parsed tree, for a test that reads it directly.
    #[cfg(test)]
    pub(crate) fn tree(&self) -> &usvg::Tree {
        &self.tree
    }

    /// The declared size, guarded against zero, negative and non-finite.
    fn declared_size(&self) -> Size {
        let size = self.tree.size();
        guard(size.width(), size.height())
    }

    /// The longest declared side, guarded like [`Self::declared_size`].
    fn declared_long(&self) -> f32 {
        let size = self.declared_size();
        size.w.max(size.h)
    }

    /// The declared units that one base raster pixel spans.
    ///
    /// The viewer measures the base raster, and the tree stays in declared
    /// units, so a region that arrives in base pixels converts with this
    /// factor.
    fn declared_per_base(&self) -> f32 {
        let size = self.declared_size();
        let (bw, bh) = self.base_size();
        let base_long = bw.raw().max(bh.raw());
        if base_long == 0 {
            return 1.0;
        }
        size.w.max(size.h) / base_long as f32
    }

    /// The pixel size of the base raster.
    ///
    /// The grid entry and the cache header store this pair, because a vector
    /// file has no pixel size of its own, and the thumbnail shares the aspect so
    /// a warm cell and a cold one measure the same picture.
    #[must_use]
    pub fn base_size(&self) -> (ImgW, ImgH) {
        scale_to(self.declared_size(), base_side(self.declared_long()))
    }

    /// Paint the tree at the base raster size.
    ///
    /// # Errors
    ///
    /// The function errors when the pixmap allocation fails.
    pub fn render_base(&self) -> Result<DecodedImage, DecodeError> {
        self.rasterize(base_side(self.declared_long()))
    }

    /// Paint the part of the tree under `region` at `scale` pixels per source
    /// pixel.
    ///
    /// The paint area tracks window pixels, so a deep zoom costs no more than a
    /// shallow one (see [`crate::region`]).
    /// A filter that samples past the region loses its outer context, so the
    /// caller paints a margin around what it shows.
    ///
    /// A tree that draws no page of its own (a converted diagram) assumes a
    /// paper color, and `background` fills that color, as RGBA8, under the
    /// paint.
    /// The paper then rides the pixels, so the grid cell, the thumbnail and the
    /// window patch all carry it without a window color that lands late.
    ///
    /// # Errors
    ///
    /// The function errors when the pixmap allocation fails.
    pub fn render_region(
        &self,
        region: crate::region::Crop,
        scale: f32,
        background: Option<[u8; 4]>,
    ) -> Result<DecodedImage, DecodeError> {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        // A window wider than the texture limit at a diagonal turn would ask
        // for more pixels than an upload takes, so the patch drops resolution
        // instead of clipping, and the draw stretches it back to the region.
        let wanted = (region.width() * scale)
            .max(region.height() * scale)
            .max(1.0);
        let limit = MAX_TEXTURE_SIDE as f32;
        let fit = if wanted > limit { limit / wanted } else { 1.0 };
        let width = (region.width() * scale * fit).round().max(1.0);
        let height = (region.height() * scale * fit).round().max(1.0);
        let (rw, rh) = (width as u32, height as u32);
        let mut pixmap = tiny_skia::Pixmap::new(rw, rh).ok_or(DecodeError::Raster)?;
        // The paper fills before the tree paints, so a transparent part of the
        // tree shows the paper the tree assumes and never what lies below.
        if let Some([red, green, blue, alpha]) = background {
            pixmap.fill(tiny_skia::Color::from_rgba8(red, green, blue, alpha));
        }
        // The region arrives in base raster pixels, and the tree paints in
        // declared units.
        let per_base = self.declared_per_base();
        let region_scale = scale * fit / per_base;
        let (rx, ry) = (region.min_x() * per_base, region.min_y() * per_base);
        // The region corner lands on pixel 0: scale around the origin, then
        // shift that corner to the top-left pixel.
        let transform = tiny_skia::Transform {
            sx: region_scale,
            kx: 0.0,
            ky: 0.0,
            sy: region_scale,
            tx: -rx * region_scale,
            ty: -ry * region_scale,
        };
        resvg::render(&self.tree, transform, &mut pixmap.as_mut());
        let mut data = pixmap.take();
        demultiply(&mut data);
        Ok(DecodedImage::from_exact(ImgW::new(rw), ImgH::new(rh), data))
    }

    /// Paint the tree with its long side on `long`, keeping the aspect.
    ///
    /// # Errors
    ///
    /// The function errors when the pixmap allocation fails.
    pub fn rasterize(&self, long: LongSide) -> Result<DecodedImage, DecodeError> {
        let (w, h) = scale_to(self.declared_size(), long);
        let (rw, rh) = (w.raw(), h.raw());
        let mut pixmap = tiny_skia::Pixmap::new(rw, rh).ok_or(DecodeError::Raster)?;
        let size = self.declared_size();
        let (dw, dh) = (size.w, size.h);
        let transform = tiny_skia::Transform::from_scale(rw as f32 / dw, rh as f32 / dh);
        resvg::render(&self.tree, transform, &mut pixmap.as_mut());
        let mut data = pixmap.take();
        demultiply(&mut data);
        Ok(cap_texture_side(DecodedImage::from_exact(
            ImgW::new(rw),
            ImgH::new(rh),
            data,
        )))
    }
}

/// The base raster size for a declared long side, clamped into
/// [`BASE_MIN_SIDE`] .. [`MAX_TEXTURE_SIDE`] so the paint cost and the texture
/// stay bounded.
#[must_use]
pub(crate) fn base_side(declared_long: f32) -> LongSide {
    let long = if declared_long.is_finite() && declared_long > 0.0 {
        declared_long
    } else {
        DEFAULT_SIDE
    };
    let clamped = long
        .round()
        .clamp(BASE_MIN_SIDE.raw() as f32, MAX_TEXTURE_SIDE as f32);
    LongSide::new(clamped as u32)
}

/// The pixel size of a raster whose long side lands on `long` and whose shape
/// matches `size`.
fn scale_to(size: Size, long: LongSide) -> (ImgW, ImgH) {
    let (w, h) = (size.w, size.h);
    let scale = long.raw().max(1) as f32 / w.max(h);
    let limit = MAX_TEXTURE_SIDE as f32;
    let rw = (w * scale).round().clamp(1.0, limit);
    let rh = (h * scale).round().clamp(1.0, limit);
    (ImgW::new(rw as u32), ImgH::new(rh as u32))
}

/// Replace a zero, negative or non-finite size with the SVG default.
fn guard(w: f32, h: f32) -> Size {
    let sane = |v: f32| v.is_finite() && v > 0.0;
    if sane(w) && sane(h) {
        Size { w, h }
    } else {
        Size {
            w: DEFAULT_SIDE,
            h: DEFAULT_SIDE,
        }
    }
}

/// Convert premultiplied RGBA to straight alpha, in place.
///
/// `tiny-skia` paints premultiplied and the pipeline blends straight alpha, so
/// the upload needs this pass.
/// A fully transparent pixel becomes all zero.
fn demultiply(data: &mut [u8]) {
    // ceil(2^32 / a), so the multiply and shift match floor((c * 255 + a/2) / a)
    // for every byte pair without a division per channel.
    const RECIPROCAL: [u64; 256] = {
        let mut table = [0u64; 256];
        let mut a = 1u32;
        while a < 256 {
            table[a as usize] = (1u64 << 32).div_ceil(a as u64);
            a += 1;
        }
        table
    };
    for px in data.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            continue;
        }
        let reciprocal = RECIPROCAL[a as usize];
        let half = a / 2;
        for c in &mut px[..3] {
            let numerator = u32::from(*c) * 255 + half;
            *c = (((u64::from(numerator) * reciprocal) >> 32) as u32).min(255) as u8;
        }
    }
}

/// The host font database, loaded once.
///
/// A scan of the system fonts costs tens of milliseconds, so one load serves
/// every SVG parse and every cell of a directory, and the painter and the
/// parser share it so a `<text>` label measures with the faces the paint uses.
pub(crate) fn fontdb() -> &'static Arc<fontdb::Database> {
    static DB: OnceLock<Arc<fontdb::Database>> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        Arc::new(db)
    })
}

/// A sans-serif face to draw generated text with, and its collection index.
///
/// A treemap labels a rectangle its own tree lays out, so the face is the host's
/// sans-serif through the same database an SVG parse reads.
/// `None` on a host with no fonts, and then a label draws nothing: the shape it
/// names is still there.
///
/// The bytes are read once and shared, so a label run takes a clone of one `Arc`
/// instead of a copy of a face that is hundreds of kilobytes, and every run of
/// one face names the same bytes, which is the key the display pass caches a
/// parsed face by.
pub(crate) fn sans_serif_face() -> Option<(Arc<[u8]>, u32)> {
    static FACE: OnceLock<Option<(Arc<[u8]>, u32)>> = OnceLock::new();
    FACE.get_or_init(load_sans_serif).clone()
}

/// The one load behind [`sans_serif_face`].
fn load_sans_serif() -> Option<(Arc<[u8]>, u32)> {
    let query = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        ..fontdb::Query::default()
    };
    let db = fontdb();
    // A host with no font draws a treemap's rectangles and no labels, which is
    // the answer the raster path paints there too.
    // The `OnceLock` above makes this one line per process.
    let Some(id) = db.query(&query) else {
        tracing::warn!("no sans-serif face, so no label draws");
        return None;
    };
    db.with_face_data(id, |data, index| (Arc::from(data.to_vec()), index))
}

/// The parser options.
fn options() -> usvg::Options {
    usvg::Options {
        // External files never resolve, so a file cannot make the viewer
        // read an unrelated path.
        resources_dir: None,
        ..usvg::Options::default()
    }
}

/// The font resolver, loaded once from the same database the label painter
/// reads.
fn resolvers() -> usvg::Resolvers<'static> {
    static FONTS: OnceLock<usvg::FontdbResolver> = OnceLock::new();
    let font = FONTS.get_or_init(|| usvg::FontdbResolver::new(|| Arc::clone(fontdb())));
    usvg::Resolvers {
        font,
        ..usvg::Resolvers::default()
    }
}

/// Read the whole file, decompressing a gzip payload.
///
/// # Errors
///
/// The function errors when the read, the decompression or the size cap
/// fails.
fn read(path: &Path) -> Result<Vec<u8>, DecodeError> {
    let raw = std::fs::read(path)?;
    if !is_gzip(&raw) {
        if raw.len() > MAX_INPUT {
            return Err(DecodeError::Input);
        }
        return Ok(raw);
    }
    let mut out = Vec::new();
    gunzip(&raw, &mut out)?;
    Ok(out)
}

/// Decompress a gzip payload into `out`, keeping the input cap.
fn gunzip(raw: &[u8], out: &mut Vec<u8>) -> Result<(), DecodeError> {
    flate2::read::GzDecoder::new(raw)
        .take(MAX_INPUT as u64 + 1)
        .read_to_end(out)?;
    if out.len() > MAX_INPUT {
        return Err(DecodeError::Input);
    }
    Ok(())
}

/// Apply the gzip rule and the size cap to bytes that came from anywhere.
///
/// The function borrows an uncompressed input, so the parse reads one buffer
/// instead of copying the document before handing it to `usvg`.
///
/// # Errors
///
/// The function errors when the answer is too large or the gunzip fails.
fn decompress(raw: &[u8]) -> Result<Cow<'_, [u8]>, DecodeError> {
    if !is_gzip(raw) {
        if raw.len() > MAX_INPUT {
            return Err(DecodeError::Input);
        }
        return Ok(Cow::Borrowed(raw));
    }
    let mut out = Vec::new();
    gunzip(raw, &mut out)?;
    Ok(Cow::Owned(out))
}

/// Whether the bytes start with the gzip magic.
const fn is_gzip(bytes: &[u8]) -> bool {
    matches!(bytes, [0x1f, 0x8b, ..])
}

/// Parse SVG text into a [`Vector`].
///
/// A source that generates its SVG in memory (see [`crate::convert`]) uses this
/// path, so the parsed tree serves the thumbnail, the base raster and the
/// window patch exactly like a `.svg` file does.
///
/// # Errors
///
/// The function errors when usvg rejects the XML, the namespaces or the
/// document structure.
pub(crate) fn from_str(text: &str) -> Result<Vector, DecodeError> {
    let tree = usvg::Tree::from_str(text, &options(), &resolvers())
        .map_err(|e| DecodeError::Svg(Box::new(e)))?;
    Ok(Vector::new(tree))
}

/// Parse a file into a [`Vector`].
///
/// # Errors
///
/// The function errors when the file cannot be read, or when usvg rejects
/// the XML, the namespaces or the document structure.
pub fn parse(path: &Path) -> Result<Vector, DecodeError> {
    from_bytes(&read(path)?)
}

/// Parse an SVG or SVGZ document that lives in memory.
///
/// The function applies the same gzip rule and the same [`MAX_INPUT`] cap as a
/// file read, so a memory source can never bypass the input bound.
///
/// # Errors
///
/// The function errors when the gunzip, the cap or usvg rejects the bytes.
pub(crate) fn from_bytes(raw: &[u8]) -> Result<Vector, DecodeError> {
    let bytes = decompress(raw)?;
    let tree = usvg::Tree::from_data(&bytes, &options(), &resolvers())
        .map_err(|e| DecodeError::Svg(Box::new(e)))?;
    Ok(Vector::new(tree))
}

/// Measure a file without painting it.
///
/// The parse answers the root size, which is all a cell and the image-view fit
/// need before the first paint.
/// A resolver with no fonts skips the glyph work and the system font scan, so
/// a glyph never moves a root size and the measure stays cheap.
///
/// # Errors
///
/// The function errors when the file cannot be read, or when usvg rejects it.
pub(crate) fn measure(path: &Path) -> Result<(ImgW, ImgH), DecodeError> {
    let bytes = read(path)?;
    if let Ok(text) = std::str::from_utf8(&bytes)
        && let Some(size) = cheap_root_size(text)
    {
        return Ok(scale_to(size, base_side(size.w.max(size.h))));
    }
    let tree = usvg::Tree::from_data(&bytes, &options(), &usvg::Resolvers::default())
        .map_err(|e| DecodeError::Svg(Box::new(e)))?;
    Ok(Vector::new(tree).base_size())
}

/// The declared size of a document that states its size in the root tag.
///
/// The parser reads only the root attributes, so a grid placeholder does not
/// build a whole `usvg` tree before the decode worker builds it again. A root
/// that leaves its size to the content, or that this scan cannot read, answers
/// `None` and the caller falls back to the full parse.
fn cheap_root_size(text: &str) -> Option<Size> {
    let tag = root_tag(text)?;
    let (width_attr, height_attr, viewbox_attr) = root_attributes(tag)?;
    let width_attr = width_attr.and_then(|value| value.parse::<Length>().ok());
    let height_attr = height_attr.and_then(|value| value.parse::<Length>().ok());
    if [width_attr, height_attr]
        .into_iter()
        .flatten()
        .any(|length| matches!(length.unit, LengthUnit::Em | LengthUnit::Ex))
    {
        // `usvg` resolves font-relative units with its font context, so let the
        // full parse answer this one.
        return None;
    }
    let view_box = viewbox_attr.and_then(|value| value.parse::<svgtypes::ViewBox>().ok());
    let (w, h) = if let Some(view_box) = view_box {
        let vb_w = view_box.w as f32;
        let vb_h = view_box.h as f32;
        let w = match width_attr {
            Some(length) if length.unit == LengthUnit::Percent => {
                vb_w * (length.number as f32 / 100.0)
            }
            Some(length) => convert_length(length),
            None => vb_w,
        };
        let h = match height_attr {
            Some(length) if length.unit == LengthUnit::Percent => {
                vb_h * (length.number as f32 / 100.0)
            }
            Some(length) => convert_length(length),
            None => vb_h,
        };
        match (width_attr.is_some(), height_attr.is_some()) {
            (true, false) => (w, vb_h * w / vb_w),
            (false, true) => (vb_w * h / vb_h, h),
            _ => (w, h),
        }
    } else {
        let width = width_attr?;
        let height = height_attr?;
        if width.unit == LengthUnit::Percent || height.unit == LengthUnit::Percent {
            return None;
        }
        (convert_length(width), convert_length(height))
    };
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then_some(Size { w, h })
}

/// A root length in user units, with the SVG defaults `usvg` uses.
fn convert_length(length: Length) -> f32 {
    const DPI: f32 = 96.0;
    const FONT_SIZE: f32 = 12.0;
    let n = length.number as f32;
    match length.unit {
        LengthUnit::None | LengthUnit::Px | LengthUnit::Percent => n,
        LengthUnit::Em => n * FONT_SIZE,
        LengthUnit::Ex => n * FONT_SIZE / 2.0,
        LengthUnit::In => n * DPI,
        LengthUnit::Cm => n * DPI / 2.54,
        LengthUnit::Mm => n * DPI / 25.4,
        LengthUnit::Pt => n * DPI / 72.0,
        LengthUnit::Pc => n * DPI / 6.0,
    }
}

/// The root start tag of `text`, quotes respected.
fn root_tag(text: &str) -> Option<&str> {
    let rest = after_prolog(text)?;
    let bytes = rest.as_bytes();
    if bytes.len() < 5
        || !rest.starts_with("<svg")
        || !matches!(bytes[4], b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n')
    {
        return None;
    }
    let mut quote = 0u8;
    for (i, &byte) in bytes.iter().enumerate().skip(4) {
        if quote != 0 {
            if byte == quote {
                quote = 0;
            }
        } else if byte == b'\'' || byte == b'"' {
            quote = byte;
        } else if byte == b'>' {
            return Some(&rest[..=i]);
        }
    }
    None
}

/// The width, height and viewBox attributes of a root start tag.
fn root_attributes(tag: &str) -> Option<(Option<&str>, Option<&str>, Option<&str>)> {
    let bytes = tag.as_bytes();
    let (mut width, mut height, mut view_box) = (None, None, None);
    let mut i = 4;
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'>' || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'=' | b'>' | b'/')
        {
            i += 1;
        }
        let name = &tag[name_start..i];
        if name.is_empty() {
            return None;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b'=') {
            return None;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let quote = *bytes.get(i)?;
        if quote != b'\'' && quote != b'"' {
            return None;
        }
        i += 1;
        let value_start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let value = &tag[value_start..i];
        i += 1;
        match name {
            "width" => width = Some(value),
            "height" => height = Some(value),
            "viewBox" => view_box = Some(value),
            _ => {}
        }
    }
    Some((width, height, view_box))
}

/// Whether the file holds SVG content, decided on the head bytes.
///
/// A known raster magic, a JPEG XL codestream and a gzip header each skip the
/// text test, so only a text candidate costs a head read.
/// A gzip payload sniffs its decompressed head.
#[must_use]
pub fn sniff(path: &Path) -> bool {
    let Some(magic) = crate::sign::file_magic(path) else {
        return false;
    };
    if is_gzip(&magic) {
        return sniff_gzip(path);
    }
    if crate::sign::is_common_magic(magic) || magic == [0xff, 0x0a] {
        return false;
    }
    head(path).is_some_and(|bytes| looks_like_svg(&bytes))
}

/// Whether a byte slice holds SVG content, decided the way [`sniff`] decides
/// for a file.
///
/// The function is the in-memory twin of [`sniff`], so a pushed picture and a
/// file route through one test.
#[must_use]
pub(crate) fn sniff_bytes(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(HEAD)];
    if is_gzip(head) {
        let mut out = Vec::new();
        return flate2::read::GzDecoder::new(bytes)
            .take(HEAD as u64)
            .read_to_end(&mut out)
            .is_ok()
            && looks_like_svg(&out);
    }
    let Some(magic) = head.get(..2).and_then(|m| <[u8; 2]>::try_from(m).ok()) else {
        return false;
    };
    if crate::sign::is_common_magic(magic) || magic == [0xff, 0x0a] {
        return false;
    }
    looks_like_svg(head)
}

/// Sniff the decompressed head of a gzip payload.
fn sniff_gzip(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = Vec::new();
    if flate2::read::GzDecoder::new(file)
        .take(HEAD as u64)
        .read_to_end(&mut head)
        .is_err()
    {
        return false;
    }
    looks_like_svg(&head)
}

/// The first [`HEAD`] bytes of the file.
fn head(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut head = Vec::new();
    file.take(HEAD as u64).read_to_end(&mut head).ok()?;
    Some(head)
}

/// Whether a byte slice holds an SVG document.
///
/// The code strips the UTF-8 BOM, then the prolog: whitespace, XML comments,
/// processing instructions and a doctype.
/// What remains must start with `<svg`.
#[must_use]
fn looks_like_svg(bytes: &[u8]) -> bool {
    let text = std::str::from_utf8(bytes).unwrap_or("");
    let Some(rest) = after_prolog(text) else {
        return false;
    };
    rest.len() >= 5
        && rest[..4].eq_ignore_ascii_case("<svg")
        && matches!(
            rest.as_bytes()[4],
            b'>' | b'/' | b' ' | b'\t' | b'\r' | b'\n'
        )
}

/// The document after its BOM, comments, processing instructions and doctype.
fn after_prolog(text: &str) -> Option<&str> {
    let mut rest = text.trim_start_matches('\u{feff}');
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("<!--") {
            let end = tail.find("-->")?;
            rest = &tail[end + 3..];
        } else if let Some(tail) = rest.strip_prefix("<?") {
            let end = tail.find("?>")?;
            rest = &tail[end + 2..];
        } else if rest.len() >= 9 && rest[..9].eq_ignore_ascii_case("<!doctype") {
            // The doctype of an SVG carries no internal subset, so the first
            // `>` ends it.
            let end = rest.find('>')?;
            rest = &rest[end + 1..];
        } else {
            break;
        }
    }
    Some(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
        <rect width="100" height="50" fill="#ff0000"/>
    </svg>"##;

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(bytes).expect("gzip write");
        enc.finish().expect("gzip finish")
    }

    fn size(w: f32, h: f32) -> Size {
        Size { w, h }
    }

    #[test]
    fn the_sans_serif_face_is_read_once() {
        let Some((first, index)) = sans_serif_face() else {
            // A host with no fonts draws no label, so there is no cache to check.
            return;
        };
        let (second, again) = sans_serif_face().expect("a host with a face has one");
        assert!(
            std::sync::Arc::ptr_eq(&first, &second),
            "every label names the same bytes"
        );
        assert_eq!(index, again, "and the same face of a collection");
    }

    #[test]
    fn sniffs_a_document_behind_a_prolog() {
        assert!(looks_like_svg(SQUARE.as_bytes()));
        assert!(looks_like_svg(b"<?xml version=\"1.0\"?><svg/>"));
        assert!(looks_like_svg(
            b"\xef\xbb\xbf  <!-- a note -->\n<!DOCTYPE svg PUBLIC \"x\">\n<SVG xmlns=\"\"/>"
        ));
    }

    #[test]
    fn rejects_other_content() {
        assert!(!looks_like_svg(b"<html><body/></html>"));
        assert!(!looks_like_svg(b""));
        assert!(!looks_like_svg(b"<svg")); // head cut before the root ends
        assert!(!looks_like_svg(b"<!-- open comment"));
        assert!(!looks_like_svg(&[0x89, b'P', b'N', b'G']));
    }

    #[test]
    fn a_gzip_payload_sniffs_through_the_decoder() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svgz");
        std::fs::write(&path, gzip(SQUARE.as_bytes())).expect("write");
        assert!(sniff(&path));
        let decoded = parse(&path).expect("parse").render_base().expect("paint");
        assert_eq!(decoded.width(), ImgW::new(1024));
        assert_eq!(decoded.height(), ImgH::new(512));
    }

    #[test]
    fn a_raster_file_never_sniffs_as_svg() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("photo.png");
        let png = image::RgbaImage::from_pixel(2, 2, image::Rgba([1, 2, 3, 255]));
        png.save(&path).expect("png");
        assert!(!sniff(&path));
    }

    #[test]
    fn the_base_side_clamps_and_guards() {
        assert_eq!(base_side(24.0), BASE_MIN_SIDE);
        assert_eq!(base_side(2000.0), LongSide::new(2000));
        assert_eq!(base_side(1.0e9), LongSide::new(MAX_TEXTURE_SIDE));
        assert_eq!(base_side(f32::NAN), BASE_MIN_SIDE);
        assert_eq!(base_side(0.0), BASE_MIN_SIDE);
        assert_eq!(base_side(-5.0), BASE_MIN_SIDE);
    }

    #[test]
    fn a_raster_keeps_the_aspect_and_lands_on_the_target() {
        assert_eq!(
            scale_to(size(200.0, 100.0), LongSide::new(512)),
            (ImgW::new(512), ImgH::new(256))
        );
        assert_eq!(
            scale_to(size(100.0, 200.0), LongSide::new(512)),
            (ImgW::new(256), ImgH::new(512))
        );
        assert_eq!(
            scale_to(size(1.0, 1000.0), LongSide::new(512)),
            (ImgW::new(1), ImgH::new(512))
        );
    }

    #[test]
    fn the_vector_measures_the_base_raster() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svg");
        std::fs::write(&path, SQUARE).expect("write");
        let vector = parse(&path).expect("parse");
        assert_eq!(vector.base_size(), (ImgW::new(1024), ImgH::new(512)));
        let img = vector.render_base().expect("render");
        assert_eq!(
            (img.width(), img.height()),
            (ImgW::new(1024), ImgH::new(512))
        );
        assert_eq!(img.as_rgba().len(), 1024 * 512 * 4);
        // The red rectangle covers the frame in opaque red, so the demultiply
        // pass changes nothing.
        assert_eq!(&img.as_rgba()[..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn a_thumbnail_paints_smaller_than_the_base() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svg");
        std::fs::write(&path, SQUARE).expect("write");
        let thumb = parse(&path)
            .expect("parse")
            .rasterize(LongSide::new(512))
            .expect("thumb");
        assert_eq!(
            (thumb.width(), thumb.height()),
            (ImgW::new(512), ImgH::new(256))
        );
        // The source pair never reports the thumbnail size.
        assert_eq!(
            parse(&path).expect("parse").base_size(),
            (ImgW::new(1024), ImgH::new(512))
        );
    }

    #[test]
    fn a_transparent_pixel_demultiplies_to_zero() {
        let mut data = vec![10, 20, 30, 0, 10, 20, 30, 255, 0, 0, 0, 128];
        demultiply(&mut data);
        assert_eq!(&data[..4], &[0, 0, 0, 0]);
        assert_eq!(&data[4..8], &[10, 20, 30, 255]);
        assert_eq!(&data[8..12], &[0, 0, 0, 128]);
    }

    #[test]
    fn a_vector_thumbnail_round_trips_through_the_cache() {
        use vv_cache::Cache;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svg");
        std::fs::write(&path, SQUARE).expect("write");
        let cache = Cache::in_dir(dir.path().join("cache"));
        let thumb = parse(&path)
            .expect("parse")
            .rasterize(LongSide::new(512))
            .expect("thumb");
        cache
            .store(
                &path,
                LongSide::new(512),
                &thumb,
                (ImgW::new(1024), ImgH::new(512)),
            )
            .expect("store");
        let hit = cache.load(&path, LongSide::new(512)).expect("load");
        // The header keeps the base raster size, so a warm launch fits the
        // same picture a cold decode reports.
        assert_eq!(hit.image, (ImgW::new(1024), ImgH::new(512)));
        assert_eq!(
            (hit.thumb.width(), hit.thumb.height()),
            (ImgW::new(512), ImgH::new(256))
        );
    }

    #[test]
    fn the_list_of_a_document_is_walked_once() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svg");
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <rect width="100" height="50" fill="#ff0000"/>
            </svg>"##,
        )
        .expect("write");
        let vector = parse(&path).expect("parse");
        let first = vector.primitives().expect("a list");
        let again = vector.primitives().expect("a list");
        assert!(
            std::sync::Arc::ptr_eq(&first, &again),
            "the walk of a document happens once"
        );
    }

    #[test]
    fn a_document_with_text_paints_with_the_host_fonts() {
        // The test sandbox may hold no fonts at all, and resvg then skips the
        // glyphs, so the test asserts the paint, not the glyph pixels.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("label.svg");
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">
                <rect width="200" height="100" fill="#000000"/>
                <text x="10" y="60" font-size="40" fill="#ffffff">vv</text>
            </svg>"##,
        )
        .expect("write");
        let d = parse(&path)
            .expect("parse")
            .rasterize(LongSide::new(512))
            .expect("thumb");
        assert_eq!((d.width(), d.height()), (ImgW::new(512), ImgH::new(256)));
    }

    #[test]
    fn a_measure_reads_the_base_size_without_painting() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("drawing.svg");
        std::fs::write(
            &path,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="100">
                <text x="10" y="60" font-size="40">vv</text>
            </svg>"#,
        )
        .expect("write");
        // A glyph never names the root size, so the cheap parse answers the
        // same pair the full decode reports.
        assert_eq!(
            measure(&path).expect("measure"),
            (ImgW::new(1024), ImgH::new(341))
        );
        assert_eq!(
            parse(&path).expect("parse").base_size(),
            measure(&path).expect("measure")
        );
        // A raster file never reaches the measure; the caller filters it out by
        // sniff first.
        let png = dir.path().join("photo.png");
        image::RgbaImage::from_pixel(2, 2, image::Rgba([1, 2, 3, 255]))
            .save(&png)
            .expect("png");
        assert!(!sniff(&png));
    }

    #[test]
    fn a_region_paints_the_visible_part_at_the_view_scale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("split.svg");
        // The left half red, the right half blue, in declared units.
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <rect width="50" height="50" fill="#ff0000"/>
                <rect x="50" width="50" height="50" fill="#0000ff"/>
            </svg>"##,
        )
        .expect("write");
        let vector = parse(&path).expect("parse");
        assert_eq!(vector.base_size(), (ImgW::new(1024), ImgH::new(512)));
        // The region arrives in base raster pixels, so the right half starts
        // at x = 512 and covers 512 pixels of the 1024 px source.
        let right = crate::region::crop(512.0, 0.0, 512.0, 512.0);
        let patch = vector.render_region(right, 1.0, None).expect("paint");
        assert_eq!(
            (patch.width(), patch.height()),
            (ImgW::new(512), ImgH::new(512))
        );
        assert_eq!(&patch.as_rgba()[..4], &[0, 0, 255, 255]);
        assert_eq!(
            &patch.as_rgba()[patch.as_rgba().len() - 4..],
            &[0, 0, 255, 255]
        );
        let left = crate::region::crop(0.0, 0.0, 100.0, 50.0);
        let patch = vector.render_region(left, 2.0, None).expect("paint");
        assert_eq!(
            (patch.width(), patch.height()),
            (ImgW::new(200), ImgH::new(100))
        );
        assert_eq!(&patch.as_rgba()[..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn a_region_measures_in_base_pixels_when_the_base_rounds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("wide.svg");
        // Declared 300x100 bakes at 1024x341, so one base pixel spans 0.2929
        // declared units and the halves meet at base x = 512.
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="100">
                <rect width="150" height="100" fill="#ff0000"/>
                <rect x="150" width="150" height="100" fill="#0000ff"/>
            </svg>"##,
        )
        .expect("write");
        let vector = parse(&path).expect("parse");
        assert_eq!(vector.base_size(), (ImgW::new(1024), ImgH::new(341)));
        let right = crate::region::crop(512.0, 0.0, 512.0, 341.0);
        let patch = vector.render_region(right, 2.0, None).expect("paint");
        // The patch measures base pixels times the view scale.
        assert_eq!(
            (patch.width(), patch.height()),
            (ImgW::new(1024), ImgH::new(682))
        );
        assert_eq!(&patch.as_rgba()[..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn demultiply_keeps_the_exact_ratio() {
        for a in 1u8..=255 {
            for c in 0u8..=255 {
                let mut px = [c, c, c, a];
                demultiply(&mut px);
                let scaled =
                    ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8;
                assert_eq!(px, [scaled, scaled, scaled, a]);
            }
        }
        let mut clear = [9, 8, 7, 0];
        demultiply(&mut clear);
        assert_eq!(clear, [0, 0, 0, 0]);
    }

    #[test]
    fn measure_matches_the_full_parse_on_declared_sizes() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, document) in [
            (
                "viewbox.svg",
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 300 100\"/> ",
            ),
            (
                "percent.svg",
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"50%\" height=\"100%\" \
                 viewBox=\"0 0 300 100\"/> ",
            ),
            (
                "units.svg",
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10cm\" height=\"5cm\"/> ",
            ),
            (
                "em.svg",
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10em\" height=\"100\" \
                 font-size=\"20\"/> ",
            ),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, document).expect("write");
            assert_eq!(
                measure(&path).expect("measure"),
                parse(&path).expect("parse").base_size(),
                "{name}"
            );
        }
    }

    #[test]
    fn an_oversized_input_fails_instead_of_allocating() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("huge.svg");
        // A gzip bomb of zeros: the cap trips before the buffer grows.
        std::fs::write(&path, gzip(&vec![b' '; MAX_INPUT + 1])).expect("write");
        assert!(matches!(read(&path), Err(DecodeError::Input)));
    }
}
