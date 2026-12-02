//! Renderable 2D sources: anything the viewer can show renders through the
//! [`Surface`] trait.
//! An image file is a one-plane surface; a multi-page document has one plane
//! per page.
//! Higher layers (grid, image view, loader) only see surfaces, plane indices
//! and regions, never file formats.
//!
//! A raster file renders its one raster, scaled to what the caller asked for.
//! A vector file keeps its parsed tree (see [`crate::svg`]), so a region
//! render pays only for the pixels the caller wants, at the scale it shows
//! them.
//! The base raster of a vector file is its source size, so the grid entry, the
//! cache header and the image fit all measure that pair.
//!
//! Rendering happens off the main thread (rayon pool and loader worker).
//! The main thread only uploads the returned RGBA buffers as GPU textures.

use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::{Display, Error, From};

use crate::{
    DecodedImage,
    dim::{ImgH, ImgW},
    draw::Color,
    error::DecodeError,
    region,
    scene::{Paint, Primitive},
    sign::{self, SignError},
};

/// The natural extent of one plane, in surface units (pixels for an image,
/// PostScript points for a PDF).
/// A [`View`] with scale 1.0 maps these 1:1 to output pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Size {
    /// The plane width, in surface units.
    pub w: f32,
    /// The plane height, in surface units.
    pub h: f32,
}

impl Size {
    /// The whole plane as a [`Crop`].
    #[must_use]
    pub const fn whole(self) -> Crop {
        region::crop(0.0, 0.0, self.w, self.h)
    }
}

/// A rectangle in surface units: the one rect type of the plane and the view.
///
/// [`crate::region::Crop`] names the same pixels, so a view and a renderer pass
/// one value and never convert between two shapes that say the same thing.
pub use crate::region::Crop;

/// How far a source's alternative zoom moves.
///
/// An alternative zoom is a source's own reading of scale, in the source's own
/// terms: a map grows the labels its rectangles carry, where a picture can only
/// grow its pixels.
/// The level is a multiplier on that reading, and 1.0 is the picture the source
/// paints with no alternative zoom: every source opens there, and a level the
/// source states means the same thing whether the window is large or small.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AltZoom {
    /// The smallest level the view stops at.
    pub min: f32,
    /// The largest level the view stops at.
    pub max: f32,
}

impl AltZoom {
    /// `level`, moved into the range this source holds.
    ///
    /// A level a caller measured elsewhere (a wheel notch on a level that already
    /// sat at the stop) lands on the stop instead of leaving the range.
    /// A level that is not a number is answered as 1.0, the level every source
    /// opens at, because there is no stop to land on.
    /// The two stops are ordered here rather than trusted, because they are
    /// public fields and `f32::clamp` panics on a range that runs backwards.
    #[must_use]
    pub fn clamp(self, level: f32) -> f32 {
        if !level.is_finite() {
            return 1.0;
        }
        let (low, high) = if self.min <= self.max {
            (self.min, self.max)
        } else {
            (self.max, self.min)
        };
        level.clamp(low, high)
    }
}

/// What to render: which plane, which region of it, and at what scale.
/// `None` region means the whole plane.
/// Further fields (a rotation, for example) land here without a change to
/// every call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// The plane index (0 for a one-plane surface).
    pub plane: usize,
    /// The region to rasterize, in surface units ([`Size::whole`] when
    /// absent).
    pub region: Option<Crop>,
    /// The output pixels per surface unit (1.0 = natural size).
    pub scale: f32,
}

impl View {
    /// A whole-plane view at `scale`.
    #[must_use]
    pub const fn whole(plane: usize, scale: f32) -> Self {
        View {
            plane,
            region: None,
            scale,
        }
    }

    /// A region view at `scale`.
    #[must_use]
    pub const fn region(plane: usize, region: Crop, scale: f32) -> Self {
        View {
            plane,
            region: Some(region),
            scale,
        }
    }
}

/// A byte stream for progressive decoding.
///
/// A surface returns one of these when it can decode better and better while
/// bytes arrive (JPEG XL today).
/// It hides where the bytes come from, so an in-memory or network source can
/// stream without a file path.
/// The loader reads fixed-size chunks until [`ChunkSource::read`] returns 0.
pub trait ChunkSource: Send {
    /// Read up to `buf.len()` bytes into `buf`.
    ///
    /// A short read is normal; the caller reads again.
    ///
    /// # Errors
    ///
    /// The function errors when the underlying source fails (a read error, a
    /// dropped connection).
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize>;
}

/// A [`ChunkSource`] over a memory-mapped file.
///
/// The map keeps the SIGBUS contract of the streaming loader: a file rewritten
/// under the map faults instead of returning short data.
/// A chunk copy out of the map costs no read syscall.
struct FileChunks {
    map: memmap2::Mmap,
    pos: usize,
}

impl ChunkSource for FileChunks {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min(self.map.len() - self.pos);
        buf[..n].copy_from_slice(&self.map[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// One renderable surface.
/// Implementations must be usable from multiple threads at once
/// (`Send + Sync`): grid decodes and the streaming loader call
/// [`Self::render`] concurrently on the shared pool.
pub trait Surface: Send + Sync {
    /// Number of planes (1 for a plain image file).
    fn plane_count(&self) -> usize;

    /// The natural extent of `plane` (0-based).
    ///
    /// # Errors
    ///
    /// The function errors when the plane index is out of range or the file
    /// cannot be read.
    fn bounds(&self, plane: usize) -> Result<Size, SurfaceError>;

    /// Rasterize the whole of `plane` at `scale` output pixels per surface
    /// unit.
    ///
    /// This is the one method every backend must write.
    /// A backend that can also anchor a render at a sub-rectangle overrides
    /// [`Self::render`] for a cheaper region path.
    ///
    /// # Errors
    ///
    /// The function errors when the plane index is out of range, the scale is
    /// invalid or the decode fails.
    fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError>;

    /// Rasterize `view`: a plane, an optional region of it, and a scale.
    ///
    /// The region arrives in surface units, and the scale is output pixels per
    /// surface unit, so a caller asks for exactly the pixels it shows.
    ///
    /// The default renders the whole plane and crops the region out of it, so
    /// a backend with no region anchor inherits region support.
    /// A backend with an anchor (a vector tree, a PDF rasterizer) overrides
    /// this method to pay only for the pixels the caller asked for.
    ///
    /// # Errors
    ///
    /// The function errors when the plane index is out of range, the scale is
    /// invalid or the decode fails.
    ///
    /// A backend that overrides this method and cannot serve a region must
    /// return [`SurfaceError::Unsupported`].
    /// It must never return the whole plane for a region view.
    fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        let full = self.render_whole(view.plane, view.scale)?;
        match view.region {
            None => Ok(full),
            Some(region) => {
                // `render_whole` applied the scale, so the crop runs at that
                // same scale.
                crop_and_resample(&full, region, view.scale, view.scale)
            }
        }
    }

    /// A byte stream for progressive decoding, or `None` when the source has
    /// no progressive path.
    ///
    /// A source whose bytes improve the picture as they arrive (JPEG XL)
    /// returns one; the loader reads it and sends previews.
    /// `None` means the load happens in one step.
    ///
    /// # Errors
    ///
    /// The function errors when the stream cannot be opened.
    fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError>;

    /// The primitives of `plane`, in surface units, or `None` when this backend
    /// answers a raster only.
    ///
    /// The list holds no scale and no region: a zoom or a pan changes the
    /// transform of a draw and never the list, so a caller builds it once per
    /// plane and draws it every frame.
    /// The default answers `None`, which leaves [`Self::render`] and
    /// [`Self::render_whole`] as the only path a backend has to write, so a
    /// backend opts into a list one at a time and no source ever disagrees with
    /// itself about which answer it means.
    ///
    /// # Errors
    ///
    /// The function errors when the plane index is out of range, or when
    /// building the list fails.
    fn display(&self, _plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        Ok(None)
    }

    /// The primitives of `plane` that `part` reaches, in surface units, or `None`
    /// when this backend answers a raster only.
    ///
    /// A list holds no region of its own, so this is the same list `display`
    /// answers with the primitives of the boxes `part` misses left out: a caller
    /// that pans asks again once its window leaves `part` (see
    /// [`Self::lists_a_box`]).
    /// A book is the source this exists for: its plane is every page of the
    /// document, so a list of the plane holds the whole manual, while a window
    /// that shows one spread needs a page and the one beside it.
    ///
    /// The default answers [`Self::display`], which is the whole plane and so
    /// the truthful answer for every part of it.
    ///
    /// # Errors
    ///
    /// The function errors when the plane index is out of range, or when
    /// building the list fails.
    fn display_box(
        &self,
        plane: usize,
        _part: Crop,
    ) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        self.display(plane)
    }

    /// Whether [`Self::display_box`] answers the box it is asked for, and not
    /// the whole plane.
    ///
    /// A source that answers a whole plane holds the same list for every box, so
    /// a caller asks it once per plane and keeps the answer. A source that
    /// scopes answers less than the plane, and a caller must ask again when its
    /// window leaves the box it asked for: this is what tells the two apart
    /// without reading the list.
    fn lists_a_box(&self) -> bool {
        false
    }

    /// Whether the loader sends a fast low-resolution preview before the
    /// full-quality render.
    /// True for slow rasterizers (rasterizing takes a moment).
    /// False for images (already fast, and JXL has its own progressive path).
    fn previews(&self) -> bool {
        false
    }

    /// Whether a settled zoom can render a sharper picture of the same plane.
    ///
    /// True for a resolution-independent source (a vector file, a document
    /// page): the image view re-renders the visible region at the settled
    /// scale.
    /// False for a raster image: a re-render only decodes the same pixels
    /// again, so the view scales the existing texture on the GPU instead.
    fn can_refine(&self) -> bool {
        false
    }

    /// The range the source's alternative zoom moves through, or `None` when the
    /// source has no alternative zoom.
    ///
    /// An alternative zoom is a source's own reading of scale: a treemap (see
    /// [`crate::treemap`]) grows the labels its rectangles carry, and the bands a
    /// group keeps for its header grow with them, so the map lays its tiles out
    /// again around the bigger text.
    /// A picture has no such reading — its pixels are its whole answer — so it
    /// keeps the default and the alternative zoom does nothing on it.
    /// The level opens at 1.0 (see [`AltZoom`]), so a source that answers here
    /// reads the level the view hands it with [`Self::set_alt_zoom`].
    fn alt_zoom(&self) -> Option<AltZoom> {
        None
    }

    /// Take `level` as the source's alternative zoom, answering whether the
    /// picture changed.
    ///
    /// The view makes every level it hands over a level
    /// [`Self::alt_zoom`] stated, so a source may keep the number as it comes.
    /// A `true` answer tells the view that the plane on screen is the picture of
    /// another level, and it asks for that picture the way it asks for a plane
    /// that moved: the paint on screen keeps drawing until the answer lands.
    /// `false` leaves everything as it is, so a level that changes nothing — the
    /// same one twice, or a step past a stop — costs no paint.
    ///
    /// A source holds 1.0 until a view hands over another level, which is the
    /// level every view assumes on an adopt: a source that laid itself out at
    /// another one would answer a list the view believed was of the level it
    /// holds.
    /// A level must leave [`Self::bounds`] and [`Self::frame_window`] alone.
    /// The picture of another level is a picture of the same plane, so a view
    /// marks the plane stale and asks for the picture again rather than measuring
    /// the plane twice; a source whose plane moved with the level would answer a
    /// plane the view never fits.
    fn set_alt_zoom(&self, _level: f32) -> bool {
        false
    }

    /// Take `win` as the frame of the plane, and answer whether the plane
    /// changed.
    ///
    /// A treemap (see [`crate::treemap`]) divides the window itself into its
    /// rectangles, so a plane of another shape would fit inside the window and
    /// leave background bars, which is exactly the space a treemap means to
    /// fill.
    /// The image view hands its window size here on every frame it draws, then
    /// reads [`Self::bounds`] again and repaints the region the window shows
    /// once the window holds still.
    /// A plane that moved is a plane of another shape, however little it moved:
    /// the view compares the two exactly and lays the picture of the frame
    /// before it over the whole of the new one, where a plane that follows the
    /// window fills it 1:1.
    /// A picture has one natural size whatever the window, so the default keeps
    /// the plane it reports and answers `false`: the view then reads no header
    /// twice for a resize.
    fn frame_window(&self, _win: Size) -> bool {
        false
    }

    /// The part of `plane` that a fresh open frames, in surface units, or
    /// `None` to frame the whole plane.
    ///
    /// A book answers its first spread: the whole document stands far taller
    /// than the window, and the reader starts on the cover page.
    /// The fit measures this box instead of the plane, and the view scrolls to
    /// the top of the plane so the box shows first.
    fn open_box(&self, _plane: usize) -> Option<Size> {
        None
    }

    /// How many spreads the plane stacks, or 0 for a source that shows no
    /// spread column.
    ///
    /// A book answers its row count (see [`crate::book`]), so the image view
    /// can step from one spread to the next.
    fn spread_count(&self) -> usize {
        0
    }

    /// The box of spread `spread` inside the plane, in surface units, or
    /// `None` when the source holds no such spread.
    ///
    /// A book answers the full width of the plane and one page tall, at the
    /// row the spread stacks in, so the image view can aim a step at it.
    fn spread_box(&self, _spread: usize) -> Option<Crop> {
        None
    }

    /// The slot page `page` fills inside the plane, in surface units, or `None`
    /// for a source that shows one picture and no page geometry.
    ///
    /// A book answers the slot its page takes in its spread, so a caller can
    /// place a page-sized picture before the plane itself paints: the image
    /// view draws a document's grid thumb there while the loader renders the
    /// spread (see [`crate::book`]).
    fn page_box(&self, _page: usize) -> Option<Crop> {
        None
    }
}

/// Why a surface could not open, describe or render a plane.
#[derive(Debug, Display, Error, From)]
pub enum SurfaceError {
    /// The file could not be opened.
    #[display("failed to open file")]
    Open(#[from] std::io::Error),
    /// The content is not a supported format.
    #[display("{_0}")]
    Sign(
        #[from]
        #[error(source)]
        SignError,
    ),
    /// The decoder rejected the bytes.
    #[display("decode failed")]
    Decode(#[from] DecodeError),
    /// The plane index is out of range.
    #[display("plane out of range")]
    Plane(#[error(ignore)] usize),
    /// The render scale is not a positive, finite number.
    #[display("invalid render scale")]
    Scale(#[error(ignore)] f32),
    /// The rendered buffer did not match its dimensions.
    #[display("rendered buffer does not match its dimensions")]
    Buffer,
    /// The rasterizer failed on this plane (a malformed page, a panicking
    /// renderer).
    /// The message names the cause.
    #[display("render failed: {_0}")]
    #[from(ignore)]
    Render(#[error(ignore)] String),
    /// The backend cannot render this view (a region anchor it lacks, a page
    /// too large for its buffers).
    /// The message names the cause.
    #[display("unsupported view: {_0}")]
    Unsupported(#[error(ignore)] String),
}

/// Sniff the file format and open the matching surface.
///
/// A `.treemap` path routes on its extension alone to [`crate::treemap`], which
/// reads no content: the file is a way to ask for a map, so no magic and no
/// byte of it decides anything.
/// A PDF routes on the `%PDF-` magic to the multi-plane PDF backend, so a
/// misnamed file still opens.
/// A path that a converter rule claims routes by extension to
/// [`crate::convert`], which runs the rule's program and opens its answer: a
/// PDF becomes a [`crate::pdf::PdfSurface`], so a document keeps its pages, and
/// an SVG document becomes a [`VectorSurface`].
/// A `.typ` source is plain UTF-8 text, so it carries no magic: a converter
/// rule that claims `typ` compiles it, and its PDF answer opens as that same
/// book.
/// The content decides first, so a file whose magic names a format this viewer
/// parses opens through that backend even when a rule also claims its
/// extension, and only a path whose bytes this viewer cannot read falls to the
/// rule. The extension is the one honest signal for a format with no magic.
/// A vector file keeps its parsed tree, so a region render of the image view
/// pays only for the pixels it shows.
/// Every other content goes to the raster backend, which dispatches JPEG XL
/// and the `image` crate formats by the sniffed bytes.
///
/// # Errors
///
/// The function errors when the file cannot be read, or when the content is
/// not a decodable image, PDF or vector file.
pub fn open_surface(path: &Path) -> Result<Box<dyn Surface>, SurfaceError> {
    let (surface, route) = routed_open(path)?;
    // The grid opens a cell through this call, so the route rides TRACE: a
    // directory of a thousand files would otherwise log a thousand routes the
    // moment a filter asks for DEBUG, and the gesture that matters has its own
    // event at that level (see [`open_book_surface`]).
    tracing::trace!(
        path = %path.display(),
        backend = route.backend,
        format = ?route.format,
        planes = surface.plane_count(),
        "open route"
    );
    Ok(surface)
}

/// The surface of `path` and the route that answered it.
///
/// [`open_surface`] logs the route at TRACE and [`open_book_surface`] at DEBUG,
/// so the dispatch answers both the surface and the name a report reads.
fn routed_open(path: &Path) -> Result<(Box<dyn Surface>, Route), SurfaceError> {
    // A treemap is a generator and not a format: the bytes of the file say
    // nothing, so the extension is the one honest signal, exactly as it is for
    // a converter rule (see `src/convert.rs`).
    // The route reads no content, so it lands before every sniff.
    if crate::treemap::claims(path) {
        return Ok(route(
            Box::new(crate::treemap::TreemapSurface::open(path)?),
            "treemap",
        ));
    }
    // A PDF is a multi-plane surface (one plane per page).
    // The backend holds the hayro dependency in `pdf.rs`.
    if crate::pdf::is_pdf(path) {
        return Ok(route(Box::new(crate::pdf::PdfSurface::open(path)?), "pdf"));
    }
    // A converter claims the extensions its rules name, so a format this
    // viewer does not parse itself reaches a backend through an external
    // program that the user configured.
    // The content decides first, so a rule never takes a file that this viewer
    // can read: a `.png` file opens through the raster backend even when a rule
    // claims `png`, and only a path whose bytes name no known format falls to
    // its rule.
    let kind = match sign::detect(path) {
        Ok(kind) => kind,
        Err(_) if crate::convert::claims(path) => {
            return Ok(route(crate::convert::open(path)?, "converter"));
        }
        Err(err) => return Err(err.into()),
    };
    Ok(match kind {
        sign::Kind::Vector => route(Box::new(VectorSurface::open(path)?), "svg"),
        sign::Kind::Raster(format) => {
            raster_route(Box::new(ImageSurface::new(path, format)), format)
        }
    })
}

/// The backend an open took.
///
/// The name is a constant of this module rather than a type name, because a
/// report greps it, and the format is the raster one the sniff named, which no
/// other backend carries.
struct Route {
    backend: &'static str,
    format: Option<sign::Format>,
}

/// One open route of a backend whose surface names its own format.
fn route(surface: Box<dyn Surface>, backend: &'static str) -> (Box<dyn Surface>, Route) {
    (
        surface,
        Route {
            backend,
            format: None,
        },
    )
}

/// One open route of the raster backend, which the sniff narrowed to a decoder.
fn raster_route(surface: Box<dyn Surface>, format: sign::Format) -> (Box<dyn Surface>, Route) {
    (
        surface,
        Route {
            backend: "raster",
            format: Some(format),
        },
    )
}

/// Open a picture that lives in memory instead of on disk.
///
/// The route matches [`open_surface`]: the head names the backend, so a pushed
/// PDF keeps its pages and a pushed SVG document keeps its tree and its region
/// anchor, while every raster format becomes a [`MemorySurface`] over the
/// pixels this call decodes.
/// The bytes arrive from a caller that already holds them (an editor buffer, a
/// network answer, an MCP tool), so no file and no converter rule sits in this
/// path.
///
/// # Errors
///
/// The function errors when the content matches no backend, or when the
/// decoder rejects it.
pub fn open_bytes(data: &[u8]) -> Result<Box<dyn Surface>, SurfaceError> {
    // One shape for both readers: a push names the same route a file does, so a
    // pushed JPEG reports the format the sniff found and not a bare `raster`.
    let (surface, route): (Box<dyn Surface>, Route) = if data.starts_with(crate::pdf::MAGIC) {
        (
            Box::new(crate::pdf::PdfSurface::from_bytes(data.to_vec())?),
            Route {
                backend: "pdf",
                format: None,
            },
        )
    } else {
        match sign::detect_bytes(data)? {
            sign::Kind::Vector => (
                Box::new(VectorSurface::from_vector(crate::svg::from_bytes(data)?)),
                Route {
                    backend: "svg",
                    format: None,
                },
            ),
            sign::Kind::Raster(format) => {
                let image = crate::decode_raster_bytes(data, format)?;
                (
                    Box::new(MemorySurface::new(image)),
                    Route {
                        backend: "raster",
                        format: Some(format),
                    },
                )
            }
        }
    };
    // A push is one gesture, so the route rides DEBUG here where a file open
    // keeps it at TRACE: a tool answers a caller that has no file to inspect.
    tracing::debug!(
        bytes = data.len(),
        backend = route.backend,
        format = ?route.format,
        planes = surface.plane_count(),
        "open route"
    );
    Ok(surface)
}

/// Open a file and, when its source holds more than one plane, show it as a
/// book (see [`crate::book`]).
///
/// The grid thumbnail keeps the plain surface from [`open_surface`], so a cell
/// shows page 0.
/// The image view takes this path, so a document becomes one tall figure with
/// every spread stacked.
///
/// # Errors
///
/// The function errors when the file cannot be read or the content is not a
/// decodable image, PDF or vector file.
pub fn open_book_surface(path: &Path) -> Result<Box<dyn Surface>, SurfaceError> {
    let (surface, route) = routed_open(path)?;
    // The book wraps every page into one plane, so the count a report wants is
    // the file's, read before the wrap: `BookSurface::plane_count` is always
    // one, and the wrapped surface would answer `1` for every document.
    let pages = surface.plane_count();
    let book = pages > 1;
    let surface: Box<dyn Surface> = if book {
        let inner: Arc<dyn Surface> = surface.into();
        Box::new(crate::book::BookSurface::new(inner)?)
    } else {
        surface
    };
    // The image view opens through this call and the grid does not, so the
    // route lands at DEBUG: one line per gesture, naming the backend a file
    // really took, which is the answer a picture that looks wrong asks for.
    tracing::debug!(
        path = %path.display(),
        backend = route.backend,
        format = ?route.format,
        planes = pages,
        book,
        "open route"
    );
    Ok(surface)
}

/// A raster picture that lives only in memory, which always holds one plane.
///
/// A pushed byte stream decodes once at open, so [`Surface::bounds`] and a
/// native render cost no second decode, and every other scale resamples the
/// one buffer the surface holds.
/// The pixels travel as they came back from the decoder, capped by
/// [`crate::cap_texture_side`], so the plane here measures the capped size and
/// an upload takes it as is.
#[derive(Debug)]
pub struct MemorySurface {
    image: DecodedImage,
}

impl MemorySurface {
    /// Wrap a decoded picture.
    #[must_use]
    pub const fn new(image: DecodedImage) -> Self {
        MemorySurface { image }
    }

    /// The extent of the pixel buffer, in surface units.
    #[must_use]
    pub fn size(&self) -> Size {
        Size {
            w: self.image.width().as_f32(),
            h: self.image.height().as_f32(),
        }
    }
}

impl Surface for MemorySurface {
    fn plane_count(&self) -> usize {
        1
    }

    fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        Ok(self.size())
    }

    fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        if !valid_scale(scale) {
            return Err(SurfaceError::Scale(scale));
        }
        if is_native(scale) {
            return Ok(DecodedImage::from_exact(
                self.image.width(),
                self.image.height(),
                self.image.as_rgba().to_vec(),
            ));
        }
        let whole = self.size();
        resample(&self.image, whole.whole(), scale)
    }

    fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
        // The bytes arrived whole, so no stream improves the picture.
        Ok(None)
    }
}

/// A raster image file (JPEG XL, PNG, JPEG, WebP, ...) which always holds one
/// plane.
#[derive(Debug)]
pub struct ImageSurface {
    path: PathBuf,
    /// The decoder that [`open_surface`] sniffed for this file, so a header
    /// read or a progressive open never sniffs the bytes again.
    format: sign::Format,
}

impl ImageSurface {
    fn new(path: &Path, format: sign::Format) -> Self {
        ImageSurface {
            path: path.to_path_buf(),
            format,
        }
    }

    /// The decoded raster, capped to the uploadable
    /// [`crate::MAX_TEXTURE_SIDE`].
    fn decode(&self) -> Result<DecodedImage, SurfaceError> {
        Ok(crate::decode_raster(&self.path, self.format)?)
    }
}

impl Surface for ImageSurface {
    fn plane_count(&self) -> usize {
        1
    }

    fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        let (width, height) = sign::dimensions(&self.path, self.format)?;
        // A raster that no GPU upload takes decodes capped, so the plane it
        // renders is the capped one.
        let (w, h) = capped(width, height);
        Ok(Size {
            w: w.raw() as f32,
            h: h.raw() as f32,
        })
    }

    fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        if !valid_scale(scale) {
            return Err(SurfaceError::Scale(scale));
        }
        let decoded = self.decode()?;
        // A native-size request returns the decode as is; any other scale
        // resamples the whole image here (the view scales textures on the
        // GPU instead).
        if is_native(scale) {
            return Ok(decoded);
        }
        let whole = Size {
            w: decoded.width().as_f32(),
            h: decoded.height().as_f32(),
        };
        resample(&decoded, whole.whole(), scale)
    }

    fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        // Decode once at native size, then crop (cheap) and resample only the
        // requested region. This beats the whole-plane default, which would
        // resample the whole image to reach a small region.
        if view.plane != 0 {
            return Err(SurfaceError::Plane(view.plane));
        }
        if !valid_scale(view.scale) {
            return Err(SurfaceError::Scale(view.scale));
        }
        let decoded = self.decode()?;
        let whole = Size {
            w: decoded.width().as_f32(),
            h: decoded.height().as_f32(),
        };
        match view.region {
            // A native-size request returns the decode as is.
            None if is_native(view.scale) => Ok(decoded),
            None => resample(&decoded, whole.whole(), view.scale),
            // The decoded plane is at native size (scale 1.0), so its pixel
            // space equals its surface-unit space.
            Some(region) => crop_and_resample(&decoded, region, 1.0, view.scale),
        }
    }

    fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
        // Only a JPEG XL source decodes progressively.
        if self.format != sign::Format::Jxl {
            return Ok(None);
        }
        let file = std::fs::File::open(&self.path)?;
        // SAFETY: the code only reads the map, and the file behind it stays
        // open for the length of the load.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Some(Box::new(FileChunks { map, pos: 0 })))
    }
}

/// A vector file (SVG, SVGZ) which always holds one plane.
///
/// The plane measures the base raster of the tree (see [`crate::svg`]): a
/// vector file has no pixel size of its own, so the code bakes one between
/// 1024 and [`crate::MAX_TEXTURE_SIDE`] on the long side.
/// The tree stays parsed, so every render paints from it at any scale.
#[derive(Debug)]
pub struct VectorSurface {
    vector: std::sync::Arc<crate::svg::Vector>,
    /// The color the tree assumes behind its paints, or `None` for no paper
    /// (a vector file paints its own page).
    background: Option<Color>,
}

impl VectorSurface {
    /// Parse `path` into a surface.
    ///
    /// # Errors
    ///
    /// The function errors when the file cannot be read or parsed.
    pub fn open(path: &Path) -> Result<Self, SurfaceError> {
        Ok(VectorSurface {
            vector: std::sync::Arc::new(crate::svg::parse(path)?),
            background: None,
        })
    }

    /// Wrap an already parsed tree.
    ///
    /// A backend that generates its SVG (see [`crate::convert`]) hands the
    /// tree here, so a converted picture shows exactly like a `.svg` file.
    pub(crate) fn from_vector(vector: crate::svg::Vector) -> Self {
        VectorSurface {
            vector: std::sync::Arc::new(vector),
            background: None,
        }
    }

    /// Name the color the tree assumes behind its paints.
    ///
    /// The caller owns that choice, so a generated diagram picks its paper
    /// without a change to this module.
    /// The color fills under every render ([`Self::paper`]), so the grid cell,
    /// the thumbnail and the window patch all carry it, and the viewer window
    /// keeps its own background.
    #[must_use]
    pub(crate) fn with_background(mut self, background: Color) -> Self {
        self.background = Some(background);
        self
    }

    /// The paper color as the RGBA8 bytes a paint takes.
    fn paper_rgba(&self) -> Option<[u8; 4]> {
        self.background.map(|c| [c.r, c.g, c.b, c.a])
    }

    /// The list with the paper of the rule under it, when the rule names one.
    ///
    /// The raster path fills that paper into the pixels (see
    /// [`Self::paper_rgba`]), so a list without it shows the window background
    /// where the tree paints nothing, and a diagram loses its page on the frame
    /// the list takes over. A `.svg` file states no paper, because it paints its
    /// own page.
    fn papered(&self, list: Arc<[Primitive]>) -> Arc<[Primitive]> {
        let Some(color) = self.background else {
            return list;
        };
        let (w, h) = self.vector.base_size();
        let mut out = Vec::with_capacity(list.len() + 1);
        out.push(Primitive::Rect {
            rect: kurbo::Rect::new(0.0, 0.0, f64::from(w.as_f32()), f64::from(h.as_f32())),
            paint: Paint::Solid(color),
        });
        out.extend_from_slice(&list);
        Arc::from(out)
    }
}

impl Surface for VectorSurface {
    fn plane_count(&self) -> usize {
        1
    }

    fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        let (width, height) = self.vector.base_size();
        Ok(Size {
            w: width.raw() as f32,
            h: height.raw() as f32,
        })
    }

    fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        if !valid_scale(scale) {
            return Err(SurfaceError::Scale(scale));
        }
        let region = self.bounds(0)?.whole();
        Ok(self
            .vector
            .render_region(region, scale, self.paper_rgba())?)
    }

    fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        if view.plane != 0 {
            return Err(SurfaceError::Plane(view.plane));
        }
        if !valid_scale(view.scale) {
            return Err(SurfaceError::Scale(view.scale));
        }
        // The tree has a region anchor, so it paints the requested rect and
        // never rasterizes the whole document for a window-sized patch.
        let region = view.region.unwrap_or(self.bounds(0)?.whole());
        Ok(self
            .vector
            .render_region(region, view.scale, self.paper_rgba())?)
    }

    fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
        // A vector file parses and paints in one step.
        Ok(None)
    }

    fn display(&self, plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        // A vector tree is one plane, and its parsed nodes are already the list:
        // a group contributes its clip and its opacity, a path its fill and its
        // outline, and a text node its own outlined glyphs.
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        match self.vector.primitives() {
            Ok(list) => Ok(Some(self.papered(list))),
            Err(why) => {
                // The document keeps the raster path, so its picture stays
                // exactly what it was before this source could answer a list at
                // all.
                tracing::debug!(feature = why.name(), "svg display list");
                Ok(None)
            }
        }
    }

    // The tree paints at any scale, so a settled zoom pays for a sharper patch
    // of the same picture.
    fn can_refine(&self) -> bool {
        true
    }
}

/// Whether the scale is a positive, finite number.
fn valid_scale(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0
}

/// Whether `scale` asks for the natural size.
fn is_native(scale: f32) -> bool {
    (scale - 1.0).abs() <= 1e-3
}

/// A raster header size, capped to the uploadable
/// [`crate::MAX_TEXTURE_SIDE`].
///
/// The decode applies the same cap, so the plane a raster surface reports and
/// the pixels it renders measure the same picture.
fn capped(width: ImgW, height: ImgH) -> (ImgW, ImgH) {
    let (w, h) = (width.raw(), height.raw());
    if w.max(h) > crate::MAX_TEXTURE_SIDE {
        let (w, h) = crate::fitted(w, h, crate::MAX_TEXTURE_SIDE);
        (ImgW::new(w), ImgH::new(h))
    } else {
        (width, height)
    }
}

/// Crop `region` (surface units) out of `img`, then scale it to `scale`
/// output pixels per surface unit.
///
/// `img` holds the whole plane at `img_scale` pixels per surface unit.
/// The crop clamps to the image, so a view that runs off the edge returns the
/// part that overlaps instead of an error.
/// The resize is [`crate::resample_rgba`], the same SIMD path as every other
/// pixel resize of the viewer.
///
/// # Errors
///
/// The function errors when the buffer does not match its dimensions, or when
/// the crop is empty.
fn crop_and_resample(
    img: &DecodedImage,
    region: Crop,
    img_scale: f32,
    scale: f32,
) -> Result<DecodedImage, SurfaceError> {
    let (iw, ih) = (img.width().raw(), img.height().raw());
    // Crop in `img` pixels: surface units times the buffer's own scale.
    let px = |v: f32| (v * img_scale).round();
    let x = px(region.min_x().max(0.0)).clamp(0.0, iw as f32) as u32;
    let y = px(region.min_y().max(0.0)).clamp(0.0, ih as f32) as u32;
    // Do not trust the caller's region size: a region past the edge crops.
    let cw = (px(region.width().max(0.0)) as u32).min(iw - x);
    let ch = (px(region.height().max(0.0)) as u32).min(ih - y);
    if cw == 0 || ch == 0 {
        return Err(SurfaceError::Buffer);
    }
    // Output size in target-ready pixels, from the (clamped) crop extent.
    let tw = (region.width() * scale).round().max(1.0) as u32;
    let th = (region.height() * scale).round().max(1.0) as u32;
    let out = if tw == cw && th == ch {
        crop_rows(img.as_rgba(), iw, x, y, cw, ch)
    } else {
        let cropped = crop_rows(img.as_rgba(), iw, x, y, cw, ch);
        crate::resample_rgba(&cropped, cw, ch, tw, th)
    };
    Ok(DecodedImage::from_exact(ImgW::new(tw), ImgH::new(th), out))
}

/// Copy the `cw` x `ch` rect at (`x`, `y`) out of a row-major RGBA8 buffer.
fn crop_rows(rgba: &[u8], width: u32, x: u32, y: u32, cw: u32, ch: u32) -> Vec<u8> {
    let stride = width as usize * 4;
    let row = cw as usize * 4;
    let mut out = Vec::with_capacity(row * ch as usize);
    for line in 0..ch as usize {
        let start = (y as usize + line) * stride + x as usize * 4;
        out.extend_from_slice(&rgba[start..start + row]);
    }
    out
}

/// Scale the whole of `img` to `scale` output pixels per surface unit.
fn resample(img: &DecodedImage, region: Crop, scale: f32) -> Result<DecodedImage, SurfaceError> {
    crop_and_resample(img, region, 1.0, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> tempfile::TempDir {
        tempfile::TempDir::new().unwrap()
    }

    fn write_png(dir: &Path, name: &str, w: u32, h: u32) -> PathBuf {
        let path = dir.join(name);
        image::DynamicImage::new_rgb8(w, h).save(&path).unwrap();
        path
    }

    /// A red square drawn as a 100 x 50 vector file.
    const SQUARE: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
        <rect width="50" height="50" fill="#ff0000"/>
        <rect x="50" width="50" height="50" fill="#0000ff"/>
    </svg>"##;

    fn write_svg(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn a_converted_picture_lists_its_paper_first() {
        // A rule's paper rides the pixels of the raster path, so the list of the
        // same tree carries it too: without it the window background shows where
        // the diagram paints nothing, and the picture changes on the frame the
        // list takes over.
        let dir = temp_dir();
        let svg = write_svg(dir.path(), "diagram.svg", SQUARE);
        let paper = Color::new(0xff, 0xff, 0xff, 0xff);
        let painted = VectorSurface::open(&svg)
            .expect("a document opens")
            .with_background(paper);
        let list = painted
            .display(0)
            .expect("a list")
            .expect("a diagram lists");
        let Primitive::Rect { rect, paint } = &list[0] else {
            panic!("the paper comes first: {list:?}");
        };
        assert_eq!(paint, &Paint::Solid(paper));
        let plane = painted.bounds(0).expect("the plane measures");
        assert_eq!(
            (rect.x0, rect.y0, rect.x1, rect.y1),
            (0.0, 0.0, f64::from(plane.w), f64::from(plane.h)),
            "the paper is the whole plane"
        );
        // A `.svg` file states no paper: it paints its own page, and the window
        // background shows where it paints nothing.
        let plain = VectorSurface::open(&svg).expect("a document opens");
        let bare = plain.display(0).expect("a list").expect("a diagram lists");
        assert_eq!(
            list.len(),
            bare.len() + 1,
            "the paper is the one primitive a rule adds"
        );
    }

    #[test]
    fn every_route_names_its_backend() {
        // A backend name is what a report greps, so a typo in one is a bug no
        // other test sees: the dispatch answers the route as data, and this
        // pins every name a file can take.
        let dir = temp_dir();
        let png = write_png(dir.path(), "img.png", 4, 4);
        let (_, route) = routed_open(&png).expect("a png opens");
        assert_eq!(
            (route.backend, route.format),
            ("raster", Some(sign::Format::Common))
        );
        let svg = write_svg(dir.path(), "drawing.svg", SQUARE);
        let (_, route) = routed_open(&svg).expect("a document opens");
        assert_eq!((route.backend, route.format), ("svg", None));
        // The bytes of a map say nothing, so the extension is its whole route.
        let map = dir.path().join("map.treemap");
        std::fs::write(&map, "not a picture, not a document\n").unwrap();
        let (_, route) = routed_open(&map).expect("a map opens");
        assert_eq!((route.backend, route.format), ("treemap", None));
        let pdf = dir.path().join("doc.pdf");
        std::fs::write(&pdf, crate::pdf::MINIMAL_PDF).unwrap();
        let (_, route) = routed_open(&pdf).expect("a pdf opens");
        assert_eq!((route.backend, route.format), ("pdf", None));
    }

    #[test]
    fn a_treemap_path_opens_the_map_backend() {
        let dir = temp_dir();
        let path = dir.path().join("map.treemap");
        // The bytes say nothing: a `.treemap` file is a way to ask for a map.
        std::fs::write(&path, "not a picture, not a document\n").unwrap();
        let surface = open_surface(&path).expect("the map opens");
        assert_eq!(surface.plane_count(), 1);
        assert!(surface.can_refine(), "the layout paints at any scale");
        // The plane follows the window, so a resize answers a new one.
        let before = surface.bounds(0).unwrap();
        assert!(surface.frame_window(Size {
            w: 1920.0,
            h: 1080.0
        }));
        assert_ne!(surface.bounds(0).unwrap(), before);
    }

    #[test]
    fn open_bytes_reads_a_picture_from_memory() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 3, 2);
        let bytes = std::fs::read(&path).unwrap();
        let surface = open_bytes(&bytes).unwrap();
        assert_eq!(surface.plane_count(), 1);
        assert_eq!(surface.bounds(0).unwrap(), Size { w: 3.0, h: 2.0 });
        assert!(!surface.can_refine());
        // A native render answers the pixels the bytes held, and a half-scale
        // render halves the plane.
        let whole = surface.render(View::whole(0, 1.0)).unwrap();
        assert_eq!((whole.width().raw(), whole.height().raw()), (3, 2));
        let half = surface.render(View::whole(0, 0.5)).unwrap();
        assert_eq!(half.width().raw(), 2);
    }

    #[test]
    fn open_bytes_reads_a_document_from_memory() {
        let surface = open_bytes(SQUARE.as_bytes()).unwrap();
        assert_eq!(surface.plane_count(), 1);
        assert!(surface.can_refine(), "a vector tree repaints a region");
        // The base raster clamps the long side into 1024..=8192, so a 100 x 50
        // document bakes 1024 x 512 and keeps its shape.
        assert_eq!(
            surface.bounds(0).unwrap(),
            Size {
                w: 1024.0,
                h: 512.0
            }
        );
    }

    #[test]
    fn open_bytes_rejects_garbage() {
        let Err(err) = open_bytes(b"not a picture") else {
            panic!("garbage opens no surface");
        };
        assert!(matches!(err, SurfaceError::Sign(_)), "{err}");
    }

    #[test]
    fn image_surface_reports_bounds_and_renders() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 3, 2);
        let surface = open_surface(&path).unwrap();
        assert_eq!(surface.plane_count(), 1);
        assert_eq!(
            surface.bounds(0).unwrap(),
            Size { w: 3.0, h: 2.0 },
            "natural pixel size"
        );
        let decoded = surface.render(View::whole(0, 1.0)).unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(3), ImgH::new(2))
        );
        assert_eq!(decoded.as_rgba().len(), 3 * 2 * 4);
    }

    #[test]
    fn image_surface_reads_webp() {
        // Lossless encode via image-webp, then decode back through the
        // surface API (the format comes from the bytes, not the extension).
        let dir = temp_dir();
        let path = dir.path().join("img.webp");
        image::DynamicImage::new_rgb8(5, 4)
            .save_with_format(&path, image::ImageFormat::WebP)
            .unwrap();
        let decoded = open_surface(&path)
            .unwrap()
            .render(View::whole(0, 1.0))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(5), ImgH::new(4))
        );
        assert_eq!(decoded.as_rgba().len(), 5 * 4 * 4);
    }

    #[test]
    fn image_surface_rejects_other_planes() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 2, 2);
        let surface = open_surface(&path).unwrap();
        assert!(surface.bounds(1).is_err());
        assert!(surface.render(View::whole(1, 1.0)).is_err());
    }

    #[test]
    fn image_surface_rejects_bad_scales() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 2, 2);
        let surface = open_surface(&path).unwrap();
        assert!(surface.render(View::whole(0, 0.0)).is_err());
        assert!(surface.render(View::whole(0, f32::NAN)).is_err());
        assert!(surface.render(View::whole(0, -1.0)).is_err());
    }

    #[test]
    fn image_surface_scales_off_native_size() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 8, 4);
        let decoded = open_surface(&path)
            .unwrap()
            .render(View::whole(0, 0.5))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(4), ImgH::new(2))
        );
        let decoded = open_surface(&path)
            .unwrap()
            .render(View::whole(0, 2.0))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(16), ImgH::new(8))
        );
    }

    #[test]
    fn image_surface_renders_a_region() {
        // A region view crops and scales: the left half of an 8x4 image at
        // scale 1.0 is 4x4 pixels.
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 8, 4);
        let region = region::crop(0.0, 0.0, 4.0, 4.0);
        let decoded = open_surface(&path)
            .unwrap()
            .render(View::region(0, region, 1.0))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(4), ImgH::new(4))
        );
        assert_eq!(decoded.as_rgba().len(), 4 * 4 * 4);
    }

    #[test]
    fn a_region_off_the_edge_crops_instead_of_failing() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 8, 4);
        let region = region::crop(6.0, 2.0, 8.0, 8.0);
        let decoded = open_surface(&path)
            .unwrap()
            .render(View::region(0, region, 1.0))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(8), ImgH::new(8)),
            "the output measures the requested region"
        );
        // The pixels past the edge repeat the crop, so the buffer stays
        // valid.
        assert_eq!(decoded.as_rgba().len(), 8 * 8 * 4);
    }

    #[test]
    fn image_surface_streams_only_jxl() {
        // The code honors a .jxl extension even for unknown content: JPEG XL
        // container files start with a box header, not the codestream magic.
        let dir = temp_dir();
        let container = dir.path().join("container.jxl");
        std::fs::write(&container, [0x00, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ']).unwrap();
        let surface = ImageSurface::new(&container, sign::Format::Jxl);
        assert!(surface.progressive().unwrap().is_some());

        let png = write_png(dir.path(), "img.png", 1, 1);
        let surface = ImageSurface::new(&png, sign::Format::Common);
        assert!(surface.progressive().unwrap().is_none());
    }

    #[test]
    fn a_file_chunk_source_streams_the_whole_file() {
        // The stream reads the file to its end and reports a clean end of
        // stream, so the loader needs no file path of its own.
        let dir = temp_dir();
        let container = dir.path().join("bytes.jxl");
        std::fs::write(&container, [0xffu8, 0x0a, 1, 2, 3, 4, 5]).unwrap();
        let mut source = ImageSurface::new(&container, sign::Format::Jxl)
            .progressive()
            .unwrap()
            .expect("a JXL source streams");
        let mut got = Vec::new();
        let mut buf = [0u8; 3];
        loop {
            let n = source.read(&mut buf).unwrap();
            assert!(n <= buf.len());
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        assert_eq!(got, [0xff, 0x0a, 1, 2, 3, 4, 5]);
    }

    /// An in-memory [`ChunkSource`], to prove progressive decoding needs no
    /// file path.
    struct MemoryChunks {
        data: Vec<u8>,
        pos: usize,
    }

    impl ChunkSource for MemoryChunks {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn a_chunk_source_can_be_in_memory() {
        let mut src = MemoryChunks {
            data: b"hello".to_vec(),
            pos: 0,
        };
        let mut buf = [0u8; 2];
        assert_eq!(src.read(&mut buf).unwrap(), 2);
        assert_eq!(&buf, b"he");
        assert_eq!(src.read(&mut buf).unwrap(), 2);
        assert_eq!(&buf, b"ll");
        assert_eq!(src.read(&mut buf).unwrap(), 1);
        assert_eq!(src.read(&mut buf).unwrap(), 0, "end of stream");
    }

    #[test]
    fn open_surface_sniffs_content_over_extension() {
        // Content-first dispatch: a PNG renamed to .jxl decodes as PNG, a
        // JXL codestream renamed to .png is still JXL.
        let dir = temp_dir();
        let png = write_png(dir.path(), "real.png", 2, 3);

        let renamed_jxl = dir.path().join("renamed.jxl");
        std::fs::copy(&png, &renamed_jxl).unwrap();
        let decoded = open_surface(&renamed_jxl)
            .unwrap()
            .render(View::whole(0, 1.0))
            .unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(2), ImgH::new(3))
        );

        // A truncated JXL codestream renamed to .png still routes to the JXL
        // decoder (the caller then reports the decode failure).
        let renamed_png = dir.path().join("renamed.png");
        std::fs::write(&renamed_png, [0xffu8, 0x0a, 0x01, 0x02]).unwrap();
        assert!(open_surface(&renamed_png).is_ok());
        assert!(
            open_surface(&renamed_png)
                .unwrap()
                .render(View::whole(0, 1.0))
                .is_err()
        );
    }

    #[test]
    fn open_surface_fails_cleanly_on_garbage() {
        let dir = temp_dir();
        let path = dir.path().join("x.png");
        std::fs::write(&path, b"garbage").unwrap();
        assert!(open_surface(&path).is_err());
    }

    #[test]
    fn open_surface_fails_cleanly_on_a_missing_file() {
        let dir = temp_dir();
        assert!(open_surface(&dir.path().join("gone.png")).is_err());
    }

    #[test]
    fn a_vector_surface_measures_its_base_raster() {
        let dir = temp_dir();
        let path = write_svg(dir.path(), "drawing.svg", SQUARE);
        let surface = open_surface(&path).unwrap();
        assert_eq!(surface.plane_count(), 1);
        // Declared 100 x 50 bakes at 1024 x 512, and that pair is the source
        // size the viewer fits and zooms.
        assert_eq!(
            surface.bounds(0).unwrap(),
            Size {
                w: 1024.0,
                h: 512.0
            }
        );
        let base = surface.render(View::whole(0, 1.0)).unwrap();
        assert_eq!(
            (base.width(), base.height()),
            (ImgW::new(1024), ImgH::new(512))
        );
        // The left half paints red.
        assert_eq!(&base.as_rgba()[..4], &[255, 0, 0, 255]);
        assert!(surface.progressive().unwrap().is_none());
        assert!(!surface.previews());
        // The tree paints at any scale, so the view repaints a settled zoom.
        assert!(surface.can_refine());
    }

    #[test]
    fn a_vector_surface_renders_a_thumbnail_scale() {
        // The grid asks for the thumbnail size, and the tree paints it
        // directly instead of painting the base raster first.
        let dir = temp_dir();
        let path = write_svg(dir.path(), "drawing.svg", SQUARE);
        let thumb = open_surface(&path)
            .unwrap()
            .render(View::whole(0, 0.5))
            .unwrap();
        assert_eq!(
            (thumb.width(), thumb.height()),
            (ImgW::new(512), ImgH::new(256))
        );
        assert_eq!(thumb.as_rgba().len(), 512 * 256 * 4);
    }

    #[test]
    fn a_vector_surface_renders_the_region_the_window_shows() {
        let dir = temp_dir();
        let path = write_svg(dir.path(), "split.svg", SQUARE);
        let surface = open_surface(&path).unwrap();
        // The region arrives in base raster pixels, so the right half starts
        // at x = 512.
        let right = region::crop(512.0, 0.0, 512.0, 512.0);
        let patch = surface.render(View::region(0, right, 1.0)).unwrap();
        assert_eq!(
            (patch.width(), patch.height()),
            (ImgW::new(512), ImgH::new(512))
        );
        assert_eq!(&patch.as_rgba()[..4], &[0, 0, 255, 255]);
        // A deeper zoom paints the same window rect at more pixels per source
        // pixel.
        let zoomed = surface.render(View::region(0, right, 2.0)).unwrap();
        assert_eq!(
            (zoomed.width(), zoomed.height()),
            (ImgW::new(1024), ImgH::new(1024))
        );
    }

    #[test]
    fn a_crop_is_one_type_for_the_view_and_the_plane() {
        // The image view computes its patch as a `region::Crop`, and a surface
        // takes the same type, so no call site converts one shape into
        // another.
        let crop = crate::region::crop(1.0, 2.0, 3.0, 4.0);
        let whole = region::crop(1.0, 2.0, 3.0, 4.0);
        assert_eq!(crop, whole);
    }

    /// A backend that writes only `render_whole`: it inherits region support
    /// from the trait default.
    struct WholeOnly;

    impl Surface for WholeOnly {
        fn plane_count(&self) -> usize {
            1
        }

        fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
            if plane != 0 {
                return Err(SurfaceError::Plane(plane));
            }
            Ok(Size { w: 8.0, h: 4.0 })
        }

        fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
            if plane != 0 {
                return Err(SurfaceError::Plane(plane));
            }
            let (w, h) = (
                ImgW::new((8.0 * scale).round().max(1.0) as u32),
                ImgH::new((4.0 * scale).round().max(1.0) as u32),
            );
            Ok(DecodedImage::from_exact(
                w,
                h,
                vec![0u8; w.raw() as usize * h.raw() as usize * 4],
            ))
        }

        fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
            Ok(None)
        }
    }

    #[test]
    fn default_render_crops_a_region_from_the_whole_plane() {
        // WholeOnly has no region anchor; the trait default must render the
        // whole plane and crop the requested region out of it.
        let region = region::crop(2.0, 1.0, 4.0, 2.0);
        let out = WholeOnly.render(View::region(0, region, 1.0)).unwrap();
        assert_eq!((out.width(), out.height()), (ImgW::new(4), ImgH::new(2)));
        assert_eq!(out.as_rgba().len(), 4 * 2 * 4);
    }

    #[test]
    fn default_render_scales_a_region() {
        let region = region::crop(0.0, 0.0, 4.0, 2.0);
        let out = WholeOnly.render(View::region(0, region, 2.0)).unwrap();
        assert_eq!((out.width(), out.height()), (ImgW::new(8), ImgH::new(4)));
    }

    #[test]
    fn default_render_rejects_a_bad_plane() {
        assert!(WholeOnly.render(View::whole(7, 1.0)).is_err());
    }

    /// A backend with no region anchor that overrides `render` and refuses a
    /// region. It must fail loudly, never return the whole plane.
    struct NoAnchor;

    impl Surface for NoAnchor {
        fn plane_count(&self) -> usize {
            1
        }

        fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
            if plane != 0 {
                return Err(SurfaceError::Plane(plane));
            }
            Ok(Size { w: 8.0, h: 4.0 })
        }

        fn render_whole(&self, _plane: usize, _scale: f32) -> Result<DecodedImage, SurfaceError> {
            Err(SurfaceError::Unsupported("test backend".to_owned()))
        }

        fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
            if view.region.is_some() {
                return Err(SurfaceError::Unsupported("no region anchor".to_owned()));
            }
            self.render_whole(view.plane, view.scale)
        }

        fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
            Ok(None)
        }
    }

    #[test]
    fn a_backend_without_an_anchor_fails_loudly_on_a_region() {
        let region = region::crop(0.0, 0.0, 2.0, 2.0);
        let err = NoAnchor.render(View::region(0, region, 1.0));
        assert!(matches!(err, Err(SurfaceError::Unsupported(_))));
    }

    #[test]
    fn default_backend_does_not_refine() {
        // A backend that does not override `can_refine` is a raster source:
        // the image view never re-renders it on a zoom settle.
        assert!(!WholeOnly.can_refine());
        assert!(!NoAnchor.can_refine());
    }

    #[test]
    fn a_raster_image_does_not_refine() {
        let dir = temp_dir();
        let path = write_png(dir.path(), "img.png", 4, 2);
        let surface = open_surface(&path).unwrap();
        assert!(!surface.can_refine());
    }
}
