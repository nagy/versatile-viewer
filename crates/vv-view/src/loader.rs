//! Background streaming loader for the image view.
//!
//! The loader renders one [`Surface`] plane off the main thread and streams the
//! results back over a channel.
//! JPEG XL decodes progressively: the worker reads fixed-size chunks from the
//! surface's byte stream ([`crate::surface::ChunkSource`]) and feeds them into
//! jxl-oxide, which renders a blurry full-size preview long before all bytes
//! arrive.
//! Every other content renders in one step, and it announces the plane size from
//! [`Surface::bounds`] first, so the window fits the picture at once.
//! A source that asks to preview (a slow rasterizer, or a JPEG whose
//! reduced-IDCT preview costs less than the full decode) sends a coarse frame
//! before the full one.
//! A book is the exception: one plane holds every page, so `stream_book` paints
//! the spread the fit frames first and sends it as a [`DecodeMsg::Preview`] that
//! carries its [`region::Patch`], and the coarse whole book follows as the
//! zoom-out fallback.
//!
//! Cancellation: dropping the `Loader` sets a flag that the worker checks
//! between chunks, and a worker whose channel closed exits.
//!
//! The map is a plain read-only mapping: a file rewritten under the map faults
//! with SIGBUS instead of returning short data, so the viewer assumes the files
//! it opens stay put.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    time::{Duration, Instant},
};

use derive_more::{Display, Error, From};
use jxl_oxide::{InitializeResult, JxlImage};
use vv_core::wake::Wake;

use crate::{
    DecodedImage, blurbg, cap_texture_side,
    dim::{ImgH, ImgW, LongSide, PreviewPx},
    downscale_rgba,
    error::DecodeError,
    fb_to_rgba, ms_since, region,
    surface::{ChunkSource, Surface, SurfaceError, View},
    texture::{Ready, Uploader},
};

/// A failed streaming load.
#[derive(Debug, Display, Error, From)]
pub enum LoadError {
    /// A file open or read failed.
    #[display("file i/o failed")]
    Io(std::io::Error),
    /// The JPEG XL decoder rejected the bytes.
    #[display("jxl-oxide: {_0}")]
    Jxl(
        #[from]
        #[error(source)]
        Box<dyn std::error::Error + Send + Sync + 'static>,
    ),
    /// The decode failed before the header completed.
    #[display("file ended before the image header was complete")]
    Incomplete,
    /// The surface could not describe or render its plane.
    #[display("{_0}")]
    Surface(
        #[from]
        #[error(source)]
        SurfaceError,
    ),
    /// A single-step decode failed.
    #[display("decode failed")]
    Decode(#[from] DecodeError),
}

/// Convert a jxl-oxide error into a [`LoadError`].
fn jxl_err(e: Box<dyn std::error::Error + Send + Sync + 'static>) -> LoadError {
    LoadError::from(e)
}

/// A feed chunk large enough that the streaming decoder never waits on the
/// loop.
const CHUNK: usize = 256 * 1024;
/// Minimum time between progressive preview uploads, so the main thread never
/// gets a flood of full-size RGBA buffers.
const PREVIEW_INTERVAL: Duration = Duration::from_millis(100);
/// Chunk size for `VV_SLOW_STREAM`=1, which dribbles chunks of this size with a
/// pause between them until the first preview renders or `SLOW_DRIBBLE_MAX`
/// bytes go out: this makes progressive decoding visible in debug runs.
const SLOW_CHUNK: usize = 4 * 1024;
const SLOW_PAUSE: Duration = Duration::from_secs(1);
const SLOW_DRIBBLE_MAX: usize = 256 * 1024;

/// Messages from the loader worker to the main thread.
///
/// The type carries only successes: a decode failure arrives as an [`Err`]
/// through the same channel, so [`Loader::try_recv`] answers one
/// `Result<DecodeMsg, LoadError>`.
pub enum DecodeMsg {
    /// The JXL header is parsed: the final dimensions, orientation applied, and
    /// no pixel data yet.
    Header { width: ImgW, height: ImgH },
    /// A progressive preview of the still-loading frame, full-size and blurry:
    /// the JXL path sends one at most every `PREVIEW_INTERVAL`.
    Preview {
        frame: Ready,
        /// The tiny blurred copy for the `VV_BLUR_BG` gimmick, when the job
        /// asked for one.
        blur: Option<DecodedImage>,
        /// The source rect and scale the frame covers, for a loader that paints
        /// one region instead of the whole plane.
        ///
        /// A book answers its first spread, because that spread is what the fit
        /// frames at open, and the view adopts such a frame as its region patch.
        /// None means the frame covers the whole plane.
        patch: Option<region::Patch>,
    },
    /// The final full-quality image.
    Done {
        frame: Ready,
        blur: Option<DecodedImage>,
        /// The milliseconds this worker spent on the plane, from its first
        /// byte to this answer: the wait of a channel a later frame drained is
        /// not part of it.
        ms: f64,
        /// The progressive previews this worker sent for the plane, so a
        /// report names whether the streaming path ran at all.
        previews: u32,
    },
}

impl DecodeMsg {
    /// The frame size this message carries, when it carries one.
    #[must_use]
    pub fn frame_size(&self) -> Option<(ImgW, ImgH)> {
        match self {
            Self::Header { width, height } => Some((*width, *height)),
            Self::Preview { frame, .. } | Self::Done { frame, .. } => {
                let (w, h) = frame.dims();
                Some((ImgW::new(w), ImgH::new(h)))
            }
        }
    }
}

/// Handle for one surface load in flight.
/// Drop the handle to cancel the load.
#[derive(Debug)]
pub struct Loader {
    cancel: Arc<AtomicBool>,
    rx: Receiver<Result<DecodeMsg, LoadError>>,
}

impl Loader {
    /// Start the worker for `surface`, which renders plane 0.
    /// `preview_px` limits the long side of progressive-preview buffers,
    /// because the screen never shows more pixels than that.
    #[must_use]
    pub fn start(
        surface: Box<dyn Surface>,
        preview_px: PreviewPx,
        uploader: &Option<Uploader>,
    ) -> Loader {
        Self::start_plane(surface.into(), 0, preview_px, uploader, Wake::default())
    }

    /// Start the worker for one plane of `surface`, of which [`Self::start`] is
    /// the plane-0 shorthand.
    /// Only plane 0 of a one-plane surface can stream: the progressive byte path
    /// renders the whole file into that plane.
    ///
    /// `uploader` turns every finished frame into a texture on this worker, so
    /// the main thread only draws. A caller with no device (`None`, which is
    /// what a test passes) receives pixels instead.
    #[must_use]
    pub fn start_plane(
        surface: Arc<dyn Surface>,
        plane: usize,
        preview_px: PreviewPx,
        uploader: &Option<Uploader>,
        wake: Wake,
    ) -> Loader {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        // Detached on purpose: the main thread never joins, and the worker ends
        // on cancellation or when the sends start to fail.
        let blur = blurbg::Config::from_env_if_enabled();
        let uploader = uploader.clone();
        std::thread::spawn(move || {
            let sink = Sink {
                tx: &tx,
                wake: &wake,
            };
            // One span for the worker body, so every event a stream emits names
            // the decode it belongs to and not the frame that drained it.
            // The level is ERROR because a default run only shows the upload
            // failure of a stream, and a span below the filter is disabled with
            // its fields unrecorded.
            let span = tracing::error_span!("decode", plane, preview_px = preview_px.raw());
            let _e = span.enter();
            match stream(
                surface.as_ref(),
                plane,
                &worker_cancel,
                &sink,
                blur,
                preview_px,
                uploader.as_ref(),
            ) {
                Ok(Some(msg)) => sink.send(Ok(msg)),
                // Cancelled: send nothing, just drop the channel.
                Ok(None) => {}
                Err(err) => sink.send(Err(err)),
            }
        });
        Loader { cancel, rx }
    }

    /// Poll the next queued message, without blocking.
    #[must_use]
    pub fn try_recv(&self) -> Option<Result<DecodeMsg, LoadError>> {
        self.rx.try_recv().ok()
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// The loader answer channel and the host wake it rings after a send.
struct Sink<'a> {
    tx: &'a Sender<Result<DecodeMsg, LoadError>>,
    wake: &'a Wake,
}

impl Sink<'_> {
    fn send(&self, msg: Result<DecodeMsg, LoadError>) {
        if self.tx.send(msg).is_ok() {
            self.wake.wake();
        }
    }
}

/// The worker body.
///
/// `Ok(Some(msg))` is a terminal success (`Done`), and `Ok(None)` means the
/// worker stopped and sends nothing.
/// Any other progress (`Header`, `Preview`) goes out through `sink` directly
fn stream(
    surface: &dyn Surface,
    plane: usize,
    cancel: &AtomicBool,
    sink: &Sink<'_>,
    blur: Option<blurbg::Config>,
    preview_px: PreviewPx,
    uploader: Option<&Uploader>,
) -> Result<Option<DecodeMsg>, LoadError> {
    let start = Instant::now();
    if plane == 0
        && surface.plane_count() == 1
        && let Some(mut source) = surface.progressive()?
    {
        // JPEG XL: the byte stream carries progressive previews.
        return stream_jxl(source.as_mut(), cancel, sink, blur, preview_px, uploader);
    }

    // Dimensions first, so the view fits the plane before the render lands.
    let info = surface.bounds(plane)?;
    let (width, height) = (
        ImgW::new(info.w.ceil() as u32),
        ImgH::new(info.h.ceil() as u32),
    );
    sink.send(Ok(DecodeMsg::Header { width, height }));

    // A book holds every page in one plane, so a whole-plane render interprets
    // every page and its cost grows with the page count: render the spread the
    // fit frames first, and let the coarse whole-book render follow as the
    // zoom-out fallback.
    if surface.spread_count() > 0 {
        return stream_book(surface, plane, info, sink, blur, preview_px, uploader);
    }

    // A slow rasterizer sends a cheap low-res render first.
    // The code skips it when it would not be smaller than the window.
    let mut previews = 0;
    if surface.previews() {
        let long = info.w.max(info.h).max(1.0);
        let scale = (preview_px.raw() as f32 / long).min(1.0);
        // Above the JPEG decoder's largest reduced-IDCT step a plain raster
        // preview would decode the whole plane and the final pass would repeat
        // it; a refinable source still paints at the preview scale cheaply.
        if scale < 1.0
            && (scale <= 7.0 / 8.0 || surface.can_refine())
            && let Ok(preview) = surface.render(View::whole(plane, scale))
        {
            let blur = blur.map(|config| config.blur(&preview));
            sink.send(Ok(DecodeMsg::Preview {
                frame: ready(preview, uploader),
                blur,
                patch: None,
            }));
            previews += 1;
        }
    }

    let image = surface.render(View::whole(plane, 1.0))?;
    let blur = blur.map(|config| config.blur(&image));
    Ok(Some(DecodeMsg::Done {
        frame: ready(image, uploader),
        blur,
        ms: ms_since(start),
        previews,
    }))
}

/// The loader of a book: one spread, then the coarse whole book.
///
/// The first message paints the spread the fit frames, and the view adopts it as
/// its region patch, which the ordinary region painter refines with a margin
/// once the view holds still.
/// The last message renders the whole book at the preview scale and never at
/// 1.0: a scale-1.0 pass would interpret every page a second time for pixels the
/// screen never shows.
fn stream_book(
    surface: &dyn Surface,
    plane: usize,
    info: crate::surface::Size,
    sink: &Sink<'_>,
    blur: Option<blurbg::Config>,
    preview_px: PreviewPx,
    uploader: Option<&Uploader>,
) -> Result<Option<DecodeMsg>, LoadError> {
    let start = Instant::now();
    let mut previews = 0;
    if let Some(spread) = surface.spread_box(0) {
        // The preview limit measures the window, and the spread is what the
        // fit shows of it, so its long side takes that limit.
        let long = spread.width().max(spread.height()).max(1.0);
        let scale = (preview_px.raw() as f32 / long).max(f32::MIN_POSITIVE);
        if let Ok(image) = surface.render(View::region(plane, spread, scale)) {
            // The render clamps its own scale, so the patch takes the scale the
            // pixels really hold: the larger axis approximation keeps it from
            // claiming less detail than it has.
            let used = (image.width().raw() as f32 / spread.width().max(1.0))
                .max(image.height().raw() as f32 / spread.height().max(1.0));
            if used.is_finite() && used > 0.0 {
                sink.send(Ok(DecodeMsg::Preview {
                    frame: ready(image, uploader),
                    blur: None,
                    patch: Some(region::Patch::new(spread, used)),
                }));
                previews += 1;
            }
        }
    }

    let long = info.w.max(info.h).max(1.0);
    let scale = (preview_px.raw() as f32 / long).min(1.0);
    let image = surface.render(View::whole(plane, scale))?;
    let blur = blur.map(|config| config.blur(&image));
    Ok(Some(DecodeMsg::Done {
        frame: ready(image, uploader),
        blur,
        ms: ms_since(start),
        previews,
    }))
}

/// JPEG XL progressive decode: the function reads chunks from the source's byte
/// stream, feeds them into jxl-oxide, and sends the previews it renders while
/// the first frame still loads.
fn stream_jxl(
    source: &mut dyn ChunkSource,
    cancel: &AtomicBool,
    sink: &Sink<'_>,
    blur: Option<blurbg::Config>,
    preview_px: PreviewPx,
    uploader: Option<&Uploader>,
) -> Result<Option<DecodeMsg>, LoadError> {
    let start = Instant::now();
    let slow = std::env::var_os("VV_SLOW_STREAM").is_some();
    // An Option, because `try_init` consumes the uninit image and the
    // NeedMoreData branch puts it back.
    let mut uninit = Some(JxlImage::builder().build_uninit());
    let mut image: Option<JxlImage> = None;
    let mut last_preview: Option<Instant> = None;
    let mut previews = 0u32;
    let mut dribbled = 0usize;
    let mut buf = vec![0u8; CHUNK];

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        // Slow mode: keep dribbling small chunks, with pauses, until the first
        // preview renders: a single dribble usually carries only the header.
        let dribbling = slow && last_preview.is_none() && dribbled < SLOW_DRIBBLE_MAX;
        let chunk_size = if dribbling { SLOW_CHUNK } else { CHUNK };
        let n = read_chunk(source, &mut buf[..chunk_size])?;
        if n == 0 {
            break; // EOF
        }
        let chunk = &buf[..n];
        match &mut image {
            None => {
                let mut u = uninit.take().expect("header state");
                u.feed_bytes(chunk).map_err(jxl_err)?;
                match u.try_init().map_err(jxl_err)? {
                    InitializeResult::NeedMoreData(u) => uninit = Some(u),
                    InitializeResult::Initialized(img) => {
                        let msg = DecodeMsg::Header {
                            width: ImgW::new(img.width()),
                            height: ImgH::new(img.height()),
                        };
                        sink.send(Ok(msg));
                        image = Some(img);
                    }
                }
            }
            Some(img) => {
                img.feed_bytes(chunk).map_err(jxl_err)?;
            }
        }

        // Progressive preview while the first frame still loads, and none once
        // any frame finishes (the only frame, for stills): this also stops
        // animations from overwriting frame 0 with a half-loaded frame 1.
        if let Some(img) = &mut image
            && img.num_loaded_keyframes() == 0
            && !img.is_loading_done()
        {
            let due = last_preview.is_none_or(|t| t.elapsed() >= PREVIEW_INTERVAL);
            if due {
                // Render errors are normal while groups or passes are missing,
                // so the code ignores them and retries after the next chunk.
                if let Ok(render) = img.render_loading_frame() {
                    let image = fb_to_rgba(&render.image_all_channels())?;
                    // A preview never needs full resolution: the long side is
                    // capped so a 50 MP image does not allocate ~200 MB of RGBA
                    // per preview.
                    let image = downscale_rgba(image, LongSide::new(preview_px.raw()));
                    let blur = blur.map(|config| config.blur(&image));
                    sink.send(Ok(DecodeMsg::Preview {
                        frame: ready(image, uploader),
                        blur,
                        patch: None,
                    }));
                    if previews == 0 {
                        // The picture first appears here, blurry: the moment a
                        // reader waits for, and the one no answer carries,
                        // because every preview after it only sharpens it.
                        tracing::debug!(ms = ms_since(start), "first preview");
                    }
                    previews += 1;
                    last_preview = Some(Instant::now());
                }
            }
        }

        if dribbling {
            dribbled += n;
            // A cancel-aware pause, so ESC never sticks for a full pause.
            for _ in 0..(SLOW_PAUSE.as_millis() / 50) {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    let mut img = image.ok_or(LoadError::Incomplete)?;
    img.finalize().map_err(jxl_err)?;
    let render = img.render_frame(0).map_err(jxl_err)?;
    let image = fb_to_rgba(&render.image_all_channels())?;
    // Cap here, on the worker, before the upload, so a buffer past the texture
    // side never reaches a texture.
    let image = cap_texture_side(image);
    let blur = blur.map(|config| config.blur(&image));
    Ok(Some(DecodeMsg::Done {
        frame: ready(image, uploader),
        blur,
        ms: ms_since(start),
        previews,
    }))
}

/// Upload a rendered frame when the worker holds a device, so the main thread
/// only draws it, and leave the frame as pixels when a test passes no uploader.
fn ready(image: DecodedImage, uploader: Option<&Uploader>) -> Ready {
    match uploader {
        Some(uploader) => match uploader.image(&image) {
            Ok(texture) => Ready::Texture(texture),
            Err(err) => {
                // A buffer that does not match its size cannot be uploaded,
                // and the pixels are still the picture: keep them rather than
                // dropping the frame.
                tracing::error!(err = %err, "upload");
                Ready::Pixels(image)
            }
        },
        None => Ready::Pixels(image),
    }
}

/// Read up to `buf.len()` bytes from the stream, 0 at the end.
///
/// Short reads are correct: the next loop iteration reads the rest.
fn read_chunk(source: &mut dyn ChunkSource, buf: &mut [u8]) -> Result<usize, LoadError> {
    source.read(buf).map_err(LoadError::Io)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    fn temp_dir() -> tempfile::TempDir {
        tempfile::TempDir::new().unwrap()
    }

    fn wait(loader: &Loader, timeout: Duration) -> Option<Result<DecodeMsg, LoadError>> {
        let start = Instant::now();
        while start.elapsed() < timeout {
            if let Some(msg) = loader.try_recv() {
                return Some(msg);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        None
    }

    #[test]
    fn downscale_rgba_caps_long_side_and_never_upscales() {
        let img = |w: u32, h: u32, v: u8| {
            DecodedImage::from_exact(ImgW::new(w), ImgH::new(h), vec![v; (w * h * 4) as usize])
        };
        // 800x200 with cap 64: 64x16, and the RGBA8 length matches.
        let out = downscale_rgba(img(800, 200, 7), LongSide::new(64));
        assert_eq!((out.width(), out.height()), (ImgW::new(64), ImgH::new(16)));
        assert_eq!(
            out.as_rgba().len(),
            (out.width().raw() * out.height().raw() * 4) as usize
        );
        let src = img(32, 16, 7);
        let out = downscale_rgba(src.clone(), LongSide::new(64));
        assert_eq!((out.width(), out.height()), (ImgW::new(32), ImgH::new(16)));
        assert_eq!(out.as_rgba(), src.as_rgba());
    }

    #[test]
    fn png_loads_as_header_then_done() {
        // Non-JXL content has no progressive data: a Header with the natural
        // dimensions, so the view fits at once, then exactly one Done and no
        // Preview, because an image does not set `previews()`.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("img.png");
        image::DynamicImage::new_rgb8(4, 3).save(&path).unwrap();

        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        let mut header = None;
        let (done, previews, ms);
        loop {
            match wait(&loader, Duration::from_secs(10))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done {
                    frame,
                    previews: sent,
                    ms: spent,
                    ..
                } => {
                    done = frame;
                    previews = sent;
                    ms = spent;
                    break;
                }
                DecodeMsg::Header { width, height } => header = Some((width, height)),
                DecodeMsg::Preview { .. } => panic!("an image does not preview"),
            }
        }
        assert_eq!(header, Some((ImgW::new(4), ImgH::new(3))));
        assert_eq!(
            (ImgW::new(done.dims().0), ImgH::new(done.dims().1)),
            (ImgW::new(4), ImgH::new(3))
        );
        // A test passes no uploader, so the frame stays pixels.
        assert_eq!(done.pixels().unwrap().as_rgba().len(), 4 * 3 * 4);
        assert_eq!(previews, 0, "an image sends no preview");
        assert!((0.0..10_000.0).contains(&ms), "a 4x3 png is not slow: {ms}");
    }

    #[test]
    fn a_plain_jpeg_previews_before_the_full_frame() {
        // A baseline JPEG carries no progressive scans and no embedded EXIF
        // thumbnail; the preview comes from the reduced-IDCT decode of the
        // file itself.
        let tmp = temp_dir();
        let path = tmp.path().join("photo.jpg");
        let img = image::RgbImage::from_fn(400, 200, |x, _| {
            if x < 200 {
                image::Rgb([220, 20, 20])
            } else {
                image::Rgb([20, 20, 220])
            }
        });
        image::DynamicImage::ImageRgb8(img).save(&path).unwrap();
        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(200), &None);
        let mut header = None;
        let mut preview_dims = None;
        let (done, previews);
        loop {
            match wait(&loader, Duration::from_secs(10))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done {
                    frame,
                    previews: sent,
                    ..
                } => {
                    done = frame;
                    previews = sent;
                    break;
                }
                DecodeMsg::Header { width, height } => header = Some((width, height)),
                DecodeMsg::Preview { frame, patch, .. } => {
                    assert!(patch.is_none(), "a JPEG previews the whole plane");
                    preview_dims = Some(frame.dims());
                }
            }
        }
        assert_eq!(header, Some((ImgW::new(400), ImgH::new(200))));
        assert_eq!(preview_dims, Some((200, 100)));
        assert_eq!(done.dims(), (400, 200), "the full frame still lands");
        assert_eq!(previews, 1);
    }

    #[test]
    fn a_near_native_jpeg_skips_the_preview() {
        // The preview would be above the decoder's largest reduced-IDCT step,
        // so it would decode the whole plane and the final pass would repeat
        // it.
        let tmp = temp_dir();
        let path = tmp.path().join("photo.jpg");
        image::DynamicImage::new_rgb8(400, 200).save(&path).unwrap();
        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(390), &None);
        let (done, previews);
        loop {
            match wait(&loader, Duration::from_secs(10))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done {
                    frame,
                    previews: sent,
                    ..
                } => {
                    done = frame;
                    previews = sent;
                    break;
                }
                DecodeMsg::Header { .. } => {}
                DecodeMsg::Preview { .. } => panic!("a near-native JPEG does not preview"),
            }
        }
        assert_eq!(done.dims(), (400, 200));
        assert_eq!(previews, 0);
    }

    #[test]
    fn a_vector_file_announces_its_base_size_then_paints() {
        // A vector file parses in a few milliseconds and paints in tens, so the
        // Header goes out first and the window fits the picture while the base
        // raster arrives.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("drawing.svg");
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">
                <rect width="100" height="50" fill="#ff0000"/>
            </svg>"##,
        )
        .unwrap();

        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        let mut header = None;
        let done;
        loop {
            match wait(&loader, Duration::from_secs(10))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done { frame, .. } => {
                    done = frame;
                    break;
                }
                DecodeMsg::Header { width, height } => header = Some((width, height)),
                DecodeMsg::Preview { .. } => panic!("a vector file does not preview"),
            }
        }
        // The header carries the base raster size, and so does the render.
        assert_eq!(header, Some((ImgW::new(1024), ImgH::new(512))));
        assert_eq!(done.dims(), (1024, 512));
    }

    #[test]
    fn a_pdf_page_announces_its_point_size_then_rasterizes() {
        // A page rasterizes in a moment, so the Header goes out first and the
        // window fits the page while the whole-plane render runs.
        // The plane counts points, so a scale-1.0 render measures the page.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("doc.pdf");
        std::fs::write(&path, crate::fixtures::MINIMAL_PDF).unwrap();

        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        let mut header = None;
        let mut saw_preview = false;
        let done;
        loop {
            match wait(&loader, Duration::from_secs(30))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done { frame, .. } => {
                    done = frame;
                    break;
                }
                DecodeMsg::Header { width, height } => header = Some((width, height)),
                // The preview is capped at `preview_px` on the long side, so
                // it arrives smaller than the page.
                DecodeMsg::Preview { frame, .. } => {
                    saw_preview = true;
                    let (width, height) = frame.dims();
                    assert!(width <= 512 && height <= 512);
                }
            }
        }
        assert_eq!(header, Some((ImgW::new(612), ImgH::new(792))));
        assert_eq!(done.dims(), (612, 792));
        assert!(saw_preview, "a slow rasterizer previews first");
    }

    #[test]
    fn a_book_paints_its_first_spread_then_a_coarse_whole_book() {
        // A book holds every page in one plane, so the loader paints the spread
        // the fit frames first, as a region patch, and the whole book only as
        // the coarse fallback.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("book.pdf");
        std::fs::write(&path, crate::fixtures::TWO_PAGE_PDF).unwrap();

        let surface = crate::surface::open_book_surface(&path).unwrap();
        let plane = crate::surface::Surface::bounds(surface.as_ref(), 0).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        let mut header = None;
        let mut patch = None;
        let (done, previews);
        loop {
            match wait(&loader, Duration::from_secs(30))
                .expect("loader timed out")
                .expect("decode failed")
            {
                DecodeMsg::Done {
                    frame,
                    previews: sent,
                    ..
                } => {
                    done = frame;
                    previews = sent;
                    break;
                }
                DecodeMsg::Header { width, height } => header = Some((width, height)),
                DecodeMsg::Preview {
                    frame, patch: p, ..
                } => {
                    // One spread, never the whole book, and it covers the window
                    // at the opened fit.
                    let rect = p.expect("a book previews one region").rect;
                    assert_eq!(rect.width(), plane.w);
                    assert!(rect.height() < plane.h, "one row, not the book");
                    let (width, height) = frame.dims();
                    assert!(width.max(height) <= 512, "capped at the window");
                    patch = Some(rect);
                }
            }
        }
        assert_eq!(
            header,
            Some((
                ImgW::new(plane.w.ceil() as u32),
                ImgH::new(plane.h.ceil() as u32)
            ))
        );
        assert!(patch.is_some(), "the opening spread paints first");
        assert_eq!(previews, 1, "one spread, then the whole book");
        let (width, height) = done.dims();
        assert!(width.max(height) <= 512, "the fallback stays coarse");
        assert!(f32::from(u16::try_from(height).unwrap()) < plane.h);
    }

    #[test]
    fn garbage_jxl_extension_fails_cleanly() {
        // The `.jxl` extension decides before the code sniffs the content.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("x.jxl");
        std::fs::write(&path, b"not really jxl").unwrap();

        let surface = crate::surface::open_surface(&path).expect("the extension selects JXL");
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        loop {
            match wait(&loader, Duration::from_secs(10)).expect("loader timed out") {
                Err(_) => break,
                Ok(DecodeMsg::Done { .. }) => panic!("garbage must not decode"),
                Ok(DecodeMsg::Header { .. } | DecodeMsg::Preview { .. }) => {}
            }
        }
    }

    #[test]
    fn truncated_codestream_fails_cleanly() {
        // Valid codestream magic but no complete header: EOF before init.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("truncated.jxl");
        std::fs::write(&path, [0xffu8, 0x0a, 0x01, 0x02]).unwrap();

        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        loop {
            match wait(&loader, Duration::from_secs(10)).expect("loader timed out") {
                Err(_) => break,
                Ok(DecodeMsg::Done { .. }) => panic!("truncated file must not decode"),
                Ok(DecodeMsg::Header { .. } | DecodeMsg::Preview { .. }) => {}
            }
        }
    }

    #[test]
    fn cancel_stops_the_worker() {
        // Dropping the loader must terminate the worker without a hang, and a
        // fresh handle cannot join the thread: start a loader on a big-ish file,
        // drop it at once, and assert that this test finishes.
        let tmp = temp_dir();
        let dir = tmp.path();
        let path = dir.join("img.png");
        image::DynamicImage::new_rgb8(16, 16).save(&path).unwrap();

        let surface = crate::surface::open_surface(&path).unwrap();
        let loader = Loader::start(surface, PreviewPx::new(512), &None);
        drop(loader);
        std::thread::sleep(Duration::from_millis(50));
        // Nothing to assert beyond "no panic, no hang": a `try_recv` on the
        // dropped receiver never becomes observable.
    }
}
