//! The display-list pass: `vello` paints a [`Primitive`] list into a
//! window-sized target, and the quad pipeline composites the result.
//!
//! A primitive is not a quad: a path needs analytic anti-aliasing, a gradient a
//! ramp, a clip a stack and a glyph an outline. `vello` answers all four on the
//! device and queue this crate already holds, so no second `wgpu` exists here.
//!
//! `vello` renders with compute work into an `Rgba8Unorm` texture that carries
//! `STORAGE_BINDING`, and [`SceneView::draw`] answers it in the form a quad draw
//! samples. The target is the size of the window and the transform maps surface
//! units onto window pixels, so a zoom re-renders the placed list rather than
//! re-rasterizing a patch.
//!
//! A list carries no scale and no region, so the encode is in surface units and
//! every frame places all of it with one [`Vello::append`]: a zoom or a pan costs
//! a copy of the encoded stream and never another walk of the paths, and `vello`
//! flattens the curves on the device at the frame's own zoom.
//!
//! The encode covers the window and no more (see [`band_of`]), because `vello`
//! flattens every curve it was given and its bump allocators are fixed sizes
//! picked for a bench scene: a book zoomed a few times overflows them and paints
//! *nothing*, with no error to report. A frame therefore keeps the primitives
//! whose boxes meet the window's box in surface units, padded by
//! [`BAND_MARGIN`], and always keeps a clip, a layer and a marker: the stack must
//! keep its shape.
//!
//! A band bounds one document's worth of work, not one primitive's. A
//! page-spanning path of twenty thousand curves starves the same allocators at a
//! deep zoom, so a path that alone asks for more than [`PRIMITIVE_BUDGET`] is
//! flattened to the band and clipped to it: a curve whose hull misses the band
//! becomes the chord between its own ends, and only the curves that reach the
//! band are flattened. That clip is the one place where a curve stops being
//! flattened at the frame's own zoom, so a band remembers the scale it was
//! flattened for and a frame past [`LADDER`] times it re-encodes (see
//! [`CLIP_PX`]).
//!
//! [`Work`] counts the lines a frame would flatten, and it over-reports (see
//! [`LINE_BUDGET`]), so a frame that will not fit is refused and shown as
//! whatever the caller keeps behind the list: a raster of the plane, which has no
//! such limit, or the last paint ([`Fallback::LastPaint`]), stale in sharpness
//! alone.
//!
//! A refusal gives up the band first, when the box this frame shows is worth it
//! ([`SceneView::tighten`]): a band outlives the frame that made it and [`Work`]
//! counts a primitive whole, so the bill of the widest frame the window ever held
//! would otherwise refuse every zoom that followed.
//!
//! A [`Primitive::Image`] carries pixels and not a texture, so the pass uploads
//! each leaf once, keyed by the leaf's address. The list lives in an
//! `Arc<[Primitive]>` that the view holds for as long as the plane does, so an
//! address stays stable, and a different list clears the table.

use std::{collections::HashMap, sync::Arc};

use derive_more::{Display, Error, From};
use vello::{
    AaConfig, AaSupport, Glyph, RenderParams, Renderer as VelloRenderer, RendererOptions,
    Scene as Vello,
    kurbo::{self, Affine, PathEl, Shape},
    peniko::{
        self as peniko, Blob, Color as VelloColor, ColorStop, Extend, Fill, FontData, Gradient,
        GradientKind, ImageAlphaType, ImageBrush, ImageData, ImageFormat, LinearGradientPosition,
        RadialGradientPosition,
    },
};

use crate::{
    DecodedImage,
    dim::{self, Rect},
    draw::{Color, Quad, Vec2},
    region,
    scene::{FillRule, GlyphRun, Paint, Primitive, Spread, Stop},
    texture::{Texture, Uploader},
};

/// How many parsed faces the pass keeps.
///
/// A document names a handful of faces and a treemap names one, so the table
/// stays small; a session that walks a directory of PDFs would otherwise pin
/// the fonts of every document it ever showed.
const FACES: usize = 8;

/// The anti-aliasing a scene renders with.
///
/// Area sampling is the one mode that is always available, and the fine
/// variants cost pipelines at startup that this viewer would not switch to.
const AA: AaConfig = AaConfig::Area;

/// Why the display-list pass did not come up.
#[derive(Debug, Display, Error, From)]
pub enum SceneError {
    /// `vello` refused the device for a missing feature or limit.
    #[display("vello refused the device: {_0}")]
    Renderer(#[from] vello::Error),
}

/// The CPU half of one display-list pass: the scene a list encodes into, what
/// that scene holds, and the tables the encode fills.
///
/// Everything here is `Send` and needs no window, so a caller can encode on a
/// worker: the encode walks every path and parses the face of every glyph run,
/// which is the work a frame cannot afford (see [`SceneView::take_encoder`]).
pub struct Encoder {
    /// The scene the next encode writes, in surface units.
    ///
    /// A list carries no scale and no region, so its geometry never changes: a
    /// frame places the whole encode with one [`Vello::append`], which leaves the
    /// paths, the ramps and the pictures alone.
    base: Vello,
    /// What `base` holds: the list, the plane its layers are clipped to, and the
    /// surface box it kept the primitives for.
    encoded: Option<Base>,
    /// What every primitive of the list asks `vello` to flatten, kept for the
    /// life of the list.
    ///
    /// A band change reads it instead of walking the paths again.
    counts: Option<Counts>,
    /// The picture of each [`Primitive::Image`] leaf, keyed by its address.
    images: HashMap<usize, ImageBrush>,
    /// The parsed face of each [`Primitive::Glyphs`] run, keyed by its bytes.
    ///
    /// Each entry keeps the bytes it parsed, so the address it is keyed on
    /// cannot be handed to another face while the entry lives, and the table
    /// outlives the list that named it: every label of a map names one shared
    /// face for the process.
    fonts: HashMap<usize, (Arc<[u8]>, FontData)>,
}

/// One encode a worker finished: the scene a frame appends, and what it holds.
///
/// The scene carries its own faces and pictures, so it paints without the
/// [`Encoder`] that wrote it.
pub struct Prepared {
    scene: Vello,
    base: Base,
}

impl Prepared {
    /// Whether this encode answers `ask`.
    ///
    /// A view that takes another picture over forgets the encode it asked for
    /// (see [`SceneView::forget`]), and an answer a worker writes anyway belongs
    /// to the file before it: [`SceneView::paints_held`] reads the plane and never
    /// the list.
    #[must_use]
    pub fn answers(&self, ask: &Ask) -> bool {
        Arc::ptr_eq(&self.base.list, &ask.list)
    }
}

/// One display-list pass: the `vello` renderer, its window-sized target and the
/// pictures of the list it draws.
pub struct SceneView {
    renderer: VelloRenderer,
    /// The encodes this pass holds, the newest first.
    ///
    /// The ones behind the newest are the bands a worker wrote ahead of a page
    /// step (see [`Self::ahead`]), so a step to the next spread paints from an
    /// encode the pass already holds.
    held: Vec<Held>,
    /// The scene of this frame: the held encode placed by the frame's
    /// transform, reused so a frame allocates no scene.
    framed: Vello,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    /// The composite side of `view`, which a quad draw samples.
    texture: Texture,
    /// The size of `target`, in window pixels.
    size: (u32, u32),
    uploader: Uploader,
    /// The encode half of the pass, or `None` once a caller took it to a worker.
    ///
    /// A taken encoder makes [`Self::frame`] answer [`Decision::Needs`] instead
    /// of encoding (see [`Self::install`]).
    encoder: Option<Encoder>,
    /// The frame `target` holds: its list, its transform and its size.
    ///
    /// A frame that asks for exactly this one draws the texture again instead of
    /// painting the list, because the answer would be the same picture.
    drawn: Option<Drawn>,
    /// The window size the frame before this one asked for.
    ///
    /// A size that moved since then means the window itself is moving, and the
    /// paint of each such frame would re-encode the whole list, so the frame that
    /// finds a moved size reuses the texture it has (see [`Self::place_stale`]).
    asked: Option<(u32, u32)>,
}

/// One encode the pass holds: the scene a frame appends, and what it holds.
struct Held {
    scene: Vello,
    base: Base,
}

/// How many encodes the pass keeps: the spread the window shows and the bands
/// of the spreads a page step would land on, one each way.
const HELD: usize = 3;

/// The list, the plane and the band an [`Encoder`]'s scene holds.
#[derive(Clone)]
struct Base {
    /// The list it encoded.
    list: Arc<[Primitive]>,
    /// The plane, in surface units, which bounds an opacity layer.
    ///
    /// The list is encoded without a window, so the plane is the one shape that
    /// bounds a layer for every frame.
    plane: (f32, f32),
    /// The surface box it kept the primitives for, padded.
    band: kurbo::Rect,
    /// What `vello` has to flatten for the primitives it kept, in surface units.
    ///
    /// A frame applies its own scale to it instead of walking the paths again.
    work: Work,
    /// The box of the plane the encoded list answers, or `None` for a list of
    /// the whole plane.
    ///
    /// The band says what the encode *kept*; this says what the list it kept it
    /// from *carried*, and a book lists the pages of a box (see [`list_holds`]).
    list_box: Option<region::Crop>,
    /// The scale a primitive was flattened to the band at, or `None` while the
    /// encode kept every path whole (see [`CLIP_PX`]).
    ///
    /// A flattened primitive is edges once and for all, so a zoom past [`LADDER`]
    /// times this scale shows the facets and the band is encoded again.
    clip_scale: Option<f64>,
}

impl Base {
    /// Whether this base is the answer for `list` on `plane`.
    ///
    /// The handle and not the contents: a list is immutable and lives for as
    /// long as the plane does, so the same handle is the same geometry.
    fn holds(&self, list: &Arc<[Primitive]>, plane: (f32, f32)) -> bool {
        self.plane == plane && Arc::ptr_eq(&self.list, list)
    }

    /// Whether the band holds every bit of the window `visible` names.
    ///
    /// A frame inside the band draws the encode it has; a frame that left it
    /// needs the primitives it now shows, and only a fresh encode has them.
    fn covers(&self, visible: kurbo::Rect) -> bool {
        self.band.x0 <= visible.x0
            && self.band.y0 <= visible.y0
            && visible.x1 <= self.band.x1
            && visible.y1 <= self.band.y1
    }

    /// Whether the flattening this base holds still reads sharp at `scale`.
    ///
    /// A clipped primitive is a polyline in surface units, so a frame that
    /// magnified it shows the facets; [`LADDER`] bounds how far a clipped edge may
    /// stretch past the scale it was flattened for.
    fn holds_scale(&self, scale: f64) -> bool {
        self.clip_scale
            .is_none_or(|flattened| scale <= flattened * LADDER)
    }
}

/// What one encode wrote.
#[derive(Clone, Copy, Default)]
struct Encoded {
    /// What the frame that draws this encode asks `vello` to flatten.
    work: Work,
    /// Whether the encode flattened a path to the band (see [`CLIP_PX`]).
    clipped: bool,
}

/// The frame the target holds.
#[derive(Clone)]
struct Drawn {
    /// The list it painted.
    ///
    /// The handle and not its address: a freed list hands its address to the next
    /// allocation, and a reuse would draw a picture that is not there.
    list: Arc<[Primitive]>,
    /// The surface-to-window transform it painted with.
    to_window: Affine,
    /// The surface size that transform maps from.
    ///
    /// A source that lays itself out for the window (a treemap) answers a plane of
    /// another size on the frame the window moves, and the paint covers the plane
    /// it was made for (see [`SceneView::place_stale`]).
    plane: (f32, f32),
    /// The target size it painted at.
    size: (u32, u32),
}

/// What a frame the pass cannot hold answers instead of a paint.
///
/// A frame past the estimate is one `vello` paints *nothing* of, and it says so to
/// nobody, so the pass refuses it here. What the refusal shows is the caller's to
/// state, because only the caller knows what it keeps behind the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// Nothing: the frame answers no paint, and a caller that holds a raster of
    /// the plane draws that instead, at the window's own scale.
    Nothing,
    /// The paint the pass already made, placed where this frame's transform puts
    /// it (see [`SceneView::place_stale`]).
    ///
    /// This is the answer for a list with no raster behind it: a document that
    /// arrived as a list alone, a source whose patch the plane moved away from (a
    /// treemap mid-drag), or one that holds no patch yet. A paint that lags in
    /// sharpness beats the window background, and a view that takes another picture
    /// over drops it first ([`SceneView::forget`]).
    LastPaint,
}

/// What one frame asks the pass for: where the list lands, at what size, what a
/// frame past the budget answers, and where a page step would take the window.
///
/// The four travel together because every one of them is a fact about that frame
/// alone.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    /// The transform that maps surface units onto the window.
    pub frame: &'a region::Frame,
    /// The target size, in pixels.
    pub size: (u32, u32),
    /// What a frame past the budget answers (see [`Fallback`]).
    pub fallback: Fallback,
    /// The frames a page step would land on, one each way, in the same window.
    ///
    /// A pass whose worker is idle encodes those bands (see [`SceneView::ahead`]),
    /// so the frame that lands there paints from an encode it already holds. A
    /// source with no spread column hands none.
    pub ahead: [Option<region::Frame>; 2],
    /// The box of its plane a list answers, or `None` for a list of the whole
    /// plane (`Surface::lists_a_box` tells the two apart).
    ///
    /// A book lists the pages a box reaches, so an encode of that list is the
    /// picture of every window inside the box and of nothing outside it: the pass
    /// paints from a held encode only while the box its list answers holds the
    /// window too (see [`SceneView::holding`]). A list of the whole plane answers
    /// no box, and then only the list the frame holds may paint it.
    pub list_box: Option<region::Crop>,
}

/// What one display pass answers: the texture to composite, the part of it the
/// picture fills, and where that part lands.
///
/// A painted frame fills its texture and lands on the whole window. A frame that
/// reused the paint of an earlier one answers that paint, scaled, turned and moved
/// by the transform between the two windows, so a window drag shows a picture that
/// sits where the drag put it and only lags in sharpness.
#[derive(Clone, Copy)]
pub struct Painted<'a> {
    /// The rendered list.
    pub texture: &'a Texture,
    /// The part of `texture` the picture fills, in its own pixels.
    pub src: Rect,
    /// Where that part lands, in window pixels.
    pub quad: Quad,
}

/// One encode a frame needs: the list, the plane, the band and the scale.
///
/// The pass answers one when the encode it holds is not the encode this frame
/// draws, and a caller that took the [`Encoder`] runs it on a worker and installs
/// the answer (see [`Ask::prepare`]).
#[derive(Clone)]
pub struct Ask {
    /// The list to encode.
    list: Arc<[Primitive]>,
    /// The plane the list is written in.
    plane: (f32, f32),
    /// The surface box the window reaches, padded.
    band: kurbo::Rect,
    /// The largest factor the frame's transform scales by.
    scale: f64,
    /// The box of the plane the list answers, which bounds the ink of the
    /// encode this ask builds (see [`Request::list_box`]).
    list_box: Option<region::Crop>,
    /// Whether the installed encode already answers this frame.
    ///
    /// Then the band outgrew it, and no encode is written before
    /// [`Encoder::tighten`] decides.
    holds: bool,
}

#[allow(
    clippy::missing_fields_in_debug,
    reason = "the list prints as its length: a Debug message must not dump a document"
)]
impl std::fmt::Debug for Ask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ask")
            .field("primitives", &self.list.len())
            .field("plane", &self.plane)
            .field("band", &self.band)
            .field("scale", &self.scale)
            .field("holds", &self.holds)
            .finish()
    }
}

impl Ask {
    /// Encode this ask, and answer what to install.
    ///
    /// `None` answers a frame the walk cannot pay for, which
    /// [`SceneView::refusal`] then answers for its caller.
    pub fn prepare(self, encoder: &mut Encoder) -> Option<Prepared> {
        encoder.prepare(
            &self.list,
            self.plane,
            self.band,
            self.scale,
            self.holds,
            self.list_box,
        )
    }

    /// Whether this ask is the frame `other` asks for: the same list, the same
    /// box, the same scale.
    ///
    /// A frame that asks for a box an encode already refused asks nothing new,
    /// so a refusal is not a walk per frame.
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "the same box is the same bits: an ask repeats only when nothing moved"
    )]
    pub fn same_frame(&self, other: &Ask) -> bool {
        Arc::ptr_eq(&self.list, &other.list)
            && self.plane == other.plane
            && self.band == other.band
            && self.scale == other.scale
    }
}

/// What one frame of the pass answers, before anything is composited.
#[derive(Clone, Debug)]
pub enum Decision {
    /// The target holds this frame's paint.
    Fresh,
    /// The paint on screen, placed where this frame's transform puts it.
    Stale,
    /// The pass needs this encode installed before it can paint.
    ///
    /// [`SceneView::painted`] answers the paint on screen for it, so a frame that
    /// waits for its encode shows the picture the drag before it showed. An encode
    /// of the same plane that this frame could still show is painted first, so a
    /// caller that keeps nothing better behind the list watches the picture follow
    /// the work instead of standing still.
    Needs(Ask),
    /// The frame paints nothing, and the caller shows its fallback.
    Nothing,
}

impl Encoder {
    /// The empty encoder: no list is encoded yet and no face is parsed.
    fn blank() -> Self {
        Self {
            base: Vello::new(),
            encoded: None,
            counts: None,
            images: HashMap::new(),
            fonts: HashMap::new(),
        }
    }

    /// Encode `list` for one [`Ask`], and answer the scene to install.
    ///
    /// `holds` is the ask's own answer to whether the encode it already has draws
    /// this frame; then [`Self::tighten`] decides whether the box is worth the walk
    /// before anything is written.
    ///
    /// `None` answers a box the walk cannot pay for, and the caller shows what
    /// [`SceneView::refusal`] answers for it.
    fn prepare(
        &mut self,
        list: &Arc<[Primitive]>,
        plane: (f32, f32),
        band: kurbo::Rect,
        scale: f64,
        holds: bool,
        list_box: Option<region::Crop>,
    ) -> Option<Prepared> {
        if holds {
            if !self.tighten(list, band, scale) {
                return None;
            }
            self.keep(list, plane, band, scale, list_box);
        } else {
            self.keep(list, plane, band, scale, list_box);
            if self
                .encoded
                .as_ref()
                .is_some_and(|base| base.work.too_heavy(scale))
                && self.tighten(list, band, scale)
            {
                self.keep(list, plane, band, scale, list_box);
            }
        }
        Some(Prepared {
            // The scene leaves the encoder: the pass that installs it is the
            // one that places it, and the next encode writes a new one.
            scene: std::mem::take(&mut self.base),
            base: self
                .encoded
                .clone()
                .expect("an encode leaves the base it wrote"),
        })
    }

    /// Encode `list` for `band` and keep it as the base every frame places.
    ///
    /// A base is the encode of one box, so a frame that outgrew it or shrank back
    /// into it hands its own box here.
    fn keep(
        &mut self,
        list: &Arc<[Primitive]>,
        plane: (f32, f32),
        band: kurbo::Rect,
        scale: f64,
        list_box: Option<region::Crop>,
    ) {
        if self
            .encoded
            .as_ref()
            .is_some_and(|base| !Arc::ptr_eq(&base.list, list))
        {
            // Another list is another set of leaves, so the pictures of the last
            // one cannot be trusted and the addresses they were keyed on may now
            // mean something else. The faces stay: a run carries its bytes, so a
            // face of this tree outlives the list that drew it, and vello caches
            // the outlines of a face by its bytes.
            self.images.clear();
        }
        self.base.reset();
        let (kept, _) = self.survey(list, band);
        let encoded = self.encode(list, plane, &kept, band, scale);
        self.encoded = Some(Base {
            list: Arc::clone(list),
            plane,
            band,
            list_box,
            work: encoded.work,
            clip_scale: encoded.clipped.then_some(scale),
        });
    }

    /// The primitives of `list` whose ink reaches `band`, in list order, each
    /// with what it asks `vello` to flatten, and the sum of those asks.
    ///
    /// The counts of a list are kept, so only the primitives no band has reached
    /// for are walked (see [`Counts`]). The count is what the whole path asks for,
    /// because a band that keeps a `vello` path whole pays all of it.
    fn survey(&mut self, list: &Arc<[Primitive]>, band: kurbo::Rect) -> (Vec<(usize, Work)>, Work) {
        let counts = match &mut self.counts {
            Some(counts) if counts.holds(list) => counts,
            room => room.insert(Counts::new(list)),
        };
        counts.survey(band)
    }

    /// Whether the box this frame shows is a box the pass should encode for.
    ///
    /// A base the frame outgrew is still the base of every frame that shrank back
    /// into it, and [`Work`] counts a primitive whole however little of it the
    /// window shows, so the bill of the widest frame the window ever held would
    /// otherwise refuse every zoom that followed. Counting the box of *this* frame
    /// instead is the way out.
    ///
    /// The first count of a primitive walks its path, so it is spent only where it
    /// can pay: a box whose bound would still run past [`LINE_BUDGET`] is refused
    /// at once. A primitive the encoder clips asks for the corner the box shows
    /// instead, so a box the survey calls too heavy is still worth an encode when a
    /// primitive over [`PRIMITIVE_BUDGET`] has a clip; a dashed stroke is the case
    /// without one.
    fn tighten(&mut self, list: &Arc<[Primitive]>, band: kurbo::Rect, scale: f64) -> bool {
        let Some(base) = self.encoded.as_ref() else {
            return false;
        };
        let (had, wants) = (base.band.area(), band.area());
        // A band this frame already is, and a box of no area or no bound, hold
        // nothing a second walk could bound.
        if base.band == band || !(had.is_finite() && wants > 0.0) {
            return false;
        }
        if base.work.lines_at(scale) / (had / wants) > LINE_BUDGET {
            return false;
        }
        let (kept, work) = self.survey(list, band);
        !work.too_heavy(scale)
            || kept.iter().any(|&(index, own)| {
                own.lines_at(scale) > PRIMITIVE_BUDGET && clippable(&list[index])
            })
    }

    /// Encode the primitives of `list` whose ink reaches `band`, in surface
    /// units.
    ///
    /// Nothing here is placed by a window: the frame that draws the band places all
    /// of it at once (see [`Self::draw`]), so the geometry of a zoom or a pan inside
    /// the band costs no encode.
    /// A primitive the band does not reach is dropped, because `vello` would pay
    /// for it in every frame, and a path that alone asks for more than
    /// [`PRIMITIVE_BUDGET`] is flattened to the band and clipped to it (see
    /// [`Self::clipped`]).
    fn encode(
        &mut self,
        list: &[Primitive],
        plane: (f32, f32),
        kept: &[(usize, Work)],
        band: kurbo::Rect,
        scale: f64,
    ) -> Encoded {
        let mut work = Work::default();
        let mut clipped = false;
        for &(index, own) in kept {
            // The frame's own scale is what says whether a path is too heavy to
            // hand over whole: a curve costs more the deeper the window zooms
            // into it (see [`Work::lines_at`]).
            if let Primitive::Path { .. } = &list[index]
                && own.lines_at(scale) > PRIMITIVE_BUDGET
                && let Some(flattened) = self.clipped(&list[index], band, CLIP_PX / scale)
            {
                work += flattened;
                clipped = true;
                continue;
            }
            work += own;
            match &list[index] {
                Primitive::Rect { rect, paint } => {
                    // A rect carries no transform, so both its shape and its
                    // paint live in surface units.
                    self.paint(Fill::NonZero, Affine::IDENTITY, paint, None, rect);
                }
                Primitive::Path {
                    path,
                    transform,
                    fill,
                    fill_rule,
                    stroke,
                } => {
                    // The shape carries its own transform; a ramp is written in
                    // surface units, so the brush takes the inverse it applied.
                    let paint_at = Some(transform.inverse());
                    if let Some(paint) = fill {
                        self.paint(
                            vello_fill_rule(*fill_rule),
                            *transform,
                            paint,
                            paint_at,
                            path,
                        );
                    }
                    if let Some(outline) = stroke {
                        self.outline(outline, *transform, paint_at, path);
                    }
                }
                Primitive::Glyphs {
                    run,
                    transform,
                    paint,
                } => {
                    self.glyphs(run, transform, paint);
                }
                Primitive::PushClip {
                    path,
                    transform,
                    fill_rule,
                } => {
                    self.base
                        .push_clip_layer(vello_fill_rule(*fill_rule), *transform, path);
                }
                Primitive::PopClip | Primitive::PopLayer => self.base.pop_layer(),
                Primitive::PushLayer { alpha } => {
                    // vello opens a layer only around a clip shape, and the encode
                    // has no window, so the plane bounds it: no window shows more
                    // of it than that.
                    let whole = kurbo::Rect::new(0.0, 0.0, f64::from(plane.0), f64::from(plane.1));
                    self.base.push_layer(
                        Fill::NonZero,
                        peniko::Mix::Normal,
                        *alpha,
                        Affine::IDENTITY,
                        &whole,
                    );
                }
                Primitive::Image { pixels, transform } => {
                    let key = pixels.as_rgba().as_ptr() as usize;
                    let brush = self
                        .images
                        .entry(key)
                        .or_insert_with(|| image_brush(pixels));
                    self.base.draw_image(brush.as_ref(), *transform);
                }
            }
        }
        Encoded { work, clipped }
    }

    /// Encode one path as the band's own part of it, and answer what the frame
    /// then asks `vello` to flatten.
    ///
    /// `tolerance` is in surface units: the deviation a flattened curve may show at
    /// the scale this encode is made for.
    ///
    /// A fill is clipped as the closed shape it is. A stroke is outlined first and
    /// the outline clipped as a fill, because the outline is what paints and the
    /// centre line is not: `vello` expands a stroke on the device, and this CPU
    /// outline is what makes a clipped stroke possible.
    ///
    /// `None` answers a path this pass cannot clip: a dashed stroke, whose dashes
    /// are laid along the whole path and would shift when a piece is left out, or a
    /// placement no box in the path's own units bounds.
    fn clipped(
        &mut self,
        primitive: &Primitive,
        band: kurbo::Rect,
        tolerance: f64,
    ) -> Option<Work> {
        if !clippable(primitive) {
            return None;
        }
        let Primitive::Path {
            path,
            transform,
            fill,
            fill_rule,
            stroke,
        } = primitive
        else {
            return None;
        };
        let local = tolerance / longest_axis(transform);
        let mut work = Work::default();
        if let Some(paint) = fill {
            let edges = edges(path, local_box(band, transform, 0.0)?, local);
            let shape = clip_polygons(&placed(&edges, *transform), band);
            work += edges_work(&shape);
            if !shape.is_empty() {
                self.paint(
                    vello_fill_rule(*fill_rule),
                    Affine::IDENTITY,
                    paint,
                    Some(Affine::IDENTITY),
                    &shape,
                );
            }
        }
        if let Some(outline) = stroke {
            // A join reaches past the outline by the miter limit, so the box
            // that decides which curves to flatten holds the widest one.
            let reach = outline.style.width * outline.style.miter_limit.clamp(1.0, 16.0);
            let edges = edges(path, local_box(band, transform, reach)?, local);
            let outline_shape = kurbo::stroke(
                edges.iter(),
                &outline.style,
                &kurbo::StrokeOpts::default(),
                local,
            );
            let shape = clip_polygons(&placed(&outline_shape, *transform), band);
            work += edges_work(&shape);
            if !shape.is_empty() {
                self.paint(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    &outline.paint,
                    Some(Affine::IDENTITY),
                    &shape,
                );
            }
        }
        Some(work)
    }

    /// Encode one glyph run, or nothing when its bytes name no face.
    ///
    /// The face is parsed once per run, keyed by its bytes, and the table outlives
    /// the list: a face comes from `sans_serif_face`, one `Arc` for the process, so
    /// every label of every map names the same bytes.
    ///
    /// `draw_glyphs` unwraps the same parse this check makes, so a face that does
    /// not resolve is refused here: a frame that drops one run still paints, where a
    /// panic there paints nothing ever again. The table takes no entry for a refused
    /// run.
    fn glyphs(&mut self, run: &GlyphRun, transform: &Affine, paint: &Paint) {
        if skrifa::FontRef::from_index(run.font.as_ref(), run.face).is_err() {
            tracing::warn!(
                face = run.face,
                bytes = run.font.len(),
                "a glyph run names no face"
            );
            return;
        }
        let key = run.font.as_ptr() as usize;
        if self.fonts.len() >= FACES && !self.fonts.contains_key(&key) {
            self.fonts.clear();
        }
        let (_, font) = self.fonts.entry(key).or_insert_with(|| {
            (
                Arc::clone(&run.font),
                FontData::new(Blob::from(run.font.to_vec()), run.face),
            )
        });
        let placed = *transform;
        let glyphs = run.glyphs.iter().map(|glyph| Glyph {
            id: glyph.id,
            x: glyph.x,
            y: glyph.y,
        });
        match brush(paint) {
            Brush::Solid(color) => {
                self.base
                    .draw_glyphs(font)
                    .font_size(run.size)
                    .brush(color)
                    .transform(placed)
                    .draw(Fill::NonZero, glyphs);
            }
            Brush::Ramp { gradient, space } => {
                // A glyph run's coordinates are in its own space, so the ramp
                // reaches it the way it reaches a path.
                let at = brush_at(Some(placed.inverse()), space);
                self.base
                    .draw_glyphs(font)
                    .font_size(run.size)
                    .brush(&gradient)
                    .brush_transform(Some(at))
                    .transform(placed)
                    .draw(Fill::NonZero, glyphs);
            }
        }
    }

    /// Fill a shape of the list with `paint`, in surface units.
    ///
    /// `paint_at` maps the paint's own space onto the shape's, which is the
    /// inverse of the shape transform because every ramp of this tree is
    /// written in surface units.
    fn paint(
        &mut self,
        style: Fill,
        placed: Affine,
        paint: &Paint,
        paint_at: Option<Affine>,
        shape: &impl kurbo::Shape,
    ) {
        match brush(paint) {
            Brush::Solid(color) => self.base.fill(style, placed, color, None, shape),
            Brush::Ramp { gradient, space } => {
                let at = Some(brush_at(paint_at, space));
                self.base.fill(style, placed, &gradient, at, shape);
            }
        }
    }

    /// Stroke `path` with the outline `outline` names.
    fn outline(
        &mut self,
        outline: &crate::scene::Stroke,
        placed: Affine,
        paint_at: Option<Affine>,
        path: &kurbo::BezPath,
    ) {
        match brush(&outline.paint) {
            Brush::Solid(color) => self.base.stroke(&outline.style, placed, color, None, path),
            Brush::Ramp { gradient, space } => {
                let at = Some(brush_at(paint_at, space));
                self.base
                    .stroke(&outline.style, placed, &gradient, at, path);
            }
        }
    }
}

impl SceneView {
    /// Build the pass on `device`.
    ///
    /// `vello` compiles its compute pipelines here, which costs a moment, so a
    /// caller builds this the first time a source answers a list and never for
    /// a picture.
    /// The pass is `Send` and the device is a shared handle, so a frame loop asks a
    /// worker for one and the frames before it lands paint their raster instead.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError`] when vello refuses the device.
    pub fn new(device: &wgpu::Device, uploader: Uploader) -> Result<Self, SceneError> {
        let renderer = VelloRenderer::new(
            device,
            RendererOptions {
                use_cpu: false,
                antialiasing_support: AaSupport::area_only(),
                num_init_threads: None,
                pipeline_cache: None,
            },
        )?;
        let (target, view, texture) = target_of(device, &uploader, (1, 1));
        Ok(Self {
            renderer,
            held: Vec::new(),
            framed: Vello::new(),
            target,
            view,
            texture,
            size: (1, 1),
            uploader,
            encoder: Some(Encoder::blank()),
            drawn: None,
            asked: None,
        })
    }

    /// Install one encode: this frame and the frames after it place `prepared`
    /// when it covers what they show.
    ///
    /// The pass keeps the encode it painted before beside the new one, because the
    /// frames of the glide that follows a page step place both: the band the window
    /// is leaving and the one it walks into.
    /// One encode per band, and [`HELD`] of them.
    pub fn install(&mut self, prepared: Prepared) {
        let Prepared { scene, base } = prepared;
        self.held.retain(|held| held.base.band != base.band);
        self.held.insert(0, Held { scene, base });
        // A glide needs the band it is leaving as much as the one it walks into,
        // so the pass keeps the bands nearest the one just installed.
        let new = self.held[0].base.band.center().y;
        self.held.sort_by(|a, b| {
            (a.base.band.center().y - new)
                .abs()
                .total_cmp(&(b.base.band.center().y - new).abs())
        });
        self.held.truncate(HELD);
    }

    /// Forget the picture on screen, so the next frame paints the list it is
    /// given instead of this one.
    ///
    /// A frame of another plane places the paint over that one (see
    /// [`paint_place`]), so a view that took another picture over drops it instead
    /// of stretching it across the plane it stepped to.
    /// The encode goes with the paint, because [`Self::paints_held`] reads the plane
    /// and never the list: two files of one page size measure one plane.
    /// Only the caller knows that another picture took the window over.
    pub fn forget(&mut self) {
        self.drawn = None;
        self.held.clear();
    }

    /// Take the encode half of the pass, so a caller can run it on a worker.
    ///
    /// After this the pass paints only what a caller installed: [`Self::frame`]
    /// answers [`Decision::Needs`] where it would have encoded, and the caller
    /// runs that [`Ask`] wherever it likes and installs the answer.
    pub fn take_encoder(&mut self) -> Option<Encoder> {
        self.encoder.take()
    }

    /// Draw `list` in window pixels and answer the texture to composite.
    ///
    /// This is [`Self::frame`] with the encode run in place. A pass whose encoder a
    /// caller took answers the paint on screen for a frame it cannot paint yet, and
    /// the caller installs the encode it asked a worker for.
    ///
    /// `frame` maps surface units onto the window, so the list encodes once and a
    /// zoom or a pan costs a copy of it and not an encode (see [`Encoder`]).
    ///
    /// A frame whose geometry would run past vello's fixed allocators answers what
    /// [`Request::fallback`] names, and an encode that does not land answers
    /// nothing.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError`] when vello refuses the frame, which a missing
    /// device feature causes.
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &Arc<[Primitive]>,
        request: Request<'_>,
    ) -> Result<Option<Painted<'_>>, SceneError> {
        // An encode that does not answer the frame that asked for it asks again
        // on the next pass, which would encode forever on a frame no encode can
        // hold: paint what is there instead, the way a refused frame does.
        let mut encodes = 0;
        loop {
            match self.frame(device, queue, list, request)? {
                Decision::Needs(ask) => {
                    let Some(encoder) = self.encoder.as_mut() else {
                        // A caller took the encoder and this frame is its own to
                        // install: paint the paint on screen and let it land.
                        return Ok(self.painted(&Decision::Needs(ask), request.frame));
                    };
                    let Some(prepared) = ask.prepare(encoder) else {
                        // The box this frame shows cannot pay for the walk, so
                        // the frame is past the budget and answers its fallback.
                        let refused = self.refusal(list, request.fallback);
                        return Ok(self.painted(&refused, request.frame));
                    };
                    self.install(prepared);
                    encodes += 1;
                    if encodes > 2 {
                        tracing::warn!("display list encode did not land");
                        return Ok(self.painted(&Decision::Nothing, request.frame));
                    }
                }
                decision @ (Decision::Fresh | Decision::Stale | Decision::Nothing) => {
                    return Ok(self.painted(&decision, request.frame));
                }
            }
        }
    }

    /// One frame of the pass, up to the paint.
    ///
    /// `frame` maps surface units onto the window, so a zoom and a pan cost a copy
    /// of the encoded list and not an encode (see [`Self::draw`]).
    ///
    /// # Errors
    ///
    /// Returns [`SceneError`] when vello refuses the frame.
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &Arc<[Primitive]>,
        request: Request<'_>,
    ) -> Result<Decision, SceneError> {
        let Request {
            frame,
            size,
            fallback,
            // The aims are the caller's prefetch, read by `vv-view`'s pass once
            // this frame is painted (see [`SceneView::ahead`]).
            ahead: _,
            list_box,
        } = request;
        let to_window = to_window(frame);
        let moved = self.asked != Some(size);
        self.asked = Some(size);
        // Another list is another picture: the paint on screen is the one before
        // it, so a caller that keeps a raster of this plane draws that one for the
        // waiting frame. A caller with nothing behind the list says
        // [`Fallback::LastPaint`] and keeps the stretched paint instead.
        if fallback == Fallback::Nothing
            && self
                .drawn
                .as_ref()
                .is_some_and(|drawn| !Arc::ptr_eq(&drawn.list, list))
        {
            self.drawn = None;
        }
        if let Some(drawn) = &self.drawn {
            // The same list under the same transform at the same size is the
            // picture the target already holds.
            if !moved
                && drawn.size == size
                && drawn.to_window == to_window
                && Arc::ptr_eq(&drawn.list, list)
            {
                return Ok(Decision::Fresh);
            }
            // A window that moved since the last frame is still moving, so this
            // frame places the paint it has and leaves the paint of the settled
            // size to the frame that finds the size at rest. A list this pass never
            // painted is painted.
            if moved && drawn.size != size && Arc::ptr_eq(&drawn.list, list) {
                return Ok(Decision::Stale);
            }
        }
        let plane = (frame.img.width, frame.img.height);
        let visible = window_hull(to_window, size);
        let band = band_of(visible, BAND_MARGIN);
        // What the frame asks `vello` to flatten is bounded by the largest
        // factor of the placing transform, which is its largest singular value:
        // the linear part is a turn composed with the two factors, so its two
        // column norms are those factors and a turn leaves them alone.
        // A budget must over-report and never under-report, so the larger one
        // is the answer even when the window shows more of the coarser axis.
        let [xx, yx, xy, yy, _, _] = to_window.as_coeffs();
        let scale = xx.hypot(yx).max(xy.hypot(yy));
        // The encode this frame paints from, if the pass holds one: the band the
        // window shows, or a band a worker wrote ahead of a page step.
        let holds = self.holding(list, plane, visible, band, scale);
        // Every question below is asked of the one encode this frame would paint:
        // its bill is what the renderer flattens and its band is what bounds it.
        let heavy = holds
            .and_then(|index| self.held.get(index))
            .is_some_and(|held| held.base.work.too_heavy(scale));
        let outgrew = holds.is_none_or(|index| self.held[index].base.band != band);
        if holds.is_none() || (heavy && outgrew) {
            // An encode of a list that does not answer this window would paint a
            // picture with holes in it: a book's list carries a box of its plane,
            // and the band this window shows may reach past it (see
            // [`Request::list_box`]).
            if !list_holds(list_box, band) {
                return Ok(Decision::Nothing);
            }
            // A frame that cannot encode here paints the encode it has: a source
            // whose own zoom lays it out again answers a new list on every frame of
            // a held key, and without this it would paint nothing until the key was
            // released, because every encode it asked for arrives after its list
            // moved on.
            if !heavy && let Some(index) = self.paints_held(fallback, plane, visible, scale) {
                self.paint(device, queue, to_window, size, index)?;
            }
            return Ok(Decision::Needs(Ask {
                list: Arc::clone(list),
                plane,
                band,
                scale,
                holds: holds.is_some(),
                list_box,
            }));
        }
        if heavy {
            return Ok(self.refusal(list, fallback));
        }
        if let Some(index) = holds {
            self.paint(device, queue, to_window, size, index)?;
        }
        Ok(Decision::Fresh)
    }

    /// The encode this frame paints from: the first one whose band the window
    /// fits in.
    ///
    /// A band a worker wrote ahead of a page step answers a frame that landed on
    /// that spread (see [`Self::ahead`]), which keeps every frame of a step on a
    /// display list instead of the coarse plane behind it.
    /// A book lists a box of its plane, so an encode is that box's ink and a window
    /// inside the band is inside it. Every other source lists its whole plane, so
    /// only the list the frame holds may paint it.
    fn holding(
        &self,
        list: &Arc<[Primitive]>,
        plane: (f32, f32),
        visible: kurbo::Rect,
        band: kurbo::Rect,
        scale: f64,
    ) -> Option<usize> {
        // An encode of the very band this frame asks for is the one that paints
        // it: its bill is the frame's own, and a neighbour band that happens to
        // cover the window is only the next best thing.
        let exact = |base: &Base| base.band == band;
        let paints = |base: &Base| {
            base.plane == plane
                && base.covers(visible)
                && base.holds_scale(scale)
                && match base.list_box {
                    // The list behind the encode answers a box of the plane, so
                    // the encode holds the ink of every window inside that box
                    // and of nothing outside it.
                    Some(_) => list_holds(base.list_box, visible),
                    // A list of the whole plane is the picture only when it is
                    // this frame's own: a source whose own zoom lays it out
                    // again answers a new one, and the pass must encode it.
                    None => base.holds(list, plane),
                }
        };
        self.held
            .iter()
            .position(|held| paints(&held.base) && exact(&held.base))
            .or_else(|| self.held.iter().position(|held| paints(&held.base)))
    }

    /// The ask a frame at `frame` needs, or `None` when the pass already holds
    /// an encode that covers it.
    ///
    /// The caller states where a page step would land (see [`Request::ahead`]), and
    /// a worker encodes that band while the view holds still, so the spread of a
    /// step is sharp in the frame of the press.
    /// That band is flattened at its own frame's scale, so the ask carries that
    /// scale and never this one's.
    #[must_use]
    pub fn ahead(
        &self,
        list: &Arc<[Primitive]>,
        frame: &region::Frame,
        size: (u32, u32),
        list_box: Option<region::Crop>,
    ) -> Option<Ask> {
        let to_window = to_window(frame);
        let plane = (frame.img.width, frame.img.height);
        let visible = window_hull(to_window, size);
        let [xx, yx, xy, yy, _, _] = to_window.as_coeffs();
        let scale = xx.hypot(yx).max(xy.hypot(yy));
        let band = band_of(visible, AHEAD_MARGIN);
        if self.holding(list, plane, visible, band, scale).is_some() {
            return None;
        }
        if !list_holds(list_box, band) {
            return None;
        }
        Some(Ask {
            list: Arc::clone(list),
            plane,
            band,
            scale,
            holds: false,
            list_box,
        })
    }

    /// Place the held encode `index` into the target under `to_window`, and
    /// record it as the paint on screen.
    ///
    /// The paint is a frame's own encode, or the one it asked past when a worker
    /// still writes that frame's band (see [`Decision::Needs`]).
    fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        to_window: Affine,
        size: (u32, u32),
        index: usize,
    ) -> Result<(), SceneError> {
        let Some((list, plane)) = self
            .held
            .get(index)
            .map(|held| (Arc::clone(&held.base.list), held.base.plane))
        else {
            return Ok(());
        };
        // Every frame that waits on the worker with no answer back finds the same
        // paint under the same transform here: it composites it again and paints
        // nothing, so a hold costs one render per encode that lands.
        let holds_this = self.drawn.as_ref().is_some_and(|drawn| {
            Arc::ptr_eq(&drawn.list, &list) && drawn.to_window == to_window && drawn.size == size
        });
        if holds_this {
            return Ok(());
        }
        self.resize(device, size);
        self.framed.reset();
        self.framed.append(&self.held[index].scene, Some(to_window));
        self.renderer.render_to_texture(
            device,
            queue,
            &self.framed,
            &self.view,
            &RenderParams {
                // Transparent, so the letterbox bars stay the window's own color
                // and the scene paints only where a primitive is.
                base_color: VelloColor::TRANSPARENT,
                width: self.size.0,
                height: self.size.1,
                antialiasing_method: AA,
            },
        )?;
        self.drawn = Some(Drawn {
            list,
            to_window,
            plane,
            size: self.size,
        });
        Ok(())
    }

    /// The encode this frame could paint instead of nothing: one of the same
    /// plane, a band that covers the window, and a flattening that still reads
    /// sharp at this scale.
    ///
    /// The list's handle is not part of it, and that is the point: a source that
    /// answers a new list of the same plane (a treemap laying itself out again for a
    /// level of its own zoom) still wants the frame on the wall while the encode of
    /// the newest one is written.
    ///
    /// It answers only a caller that keeps nothing better behind the list: a caller
    /// with a raster of this plane says [`Fallback::Nothing`], because its own
    /// picture is sharper than a lagging encode.
    fn paints_held(
        &self,
        fallback: Fallback,
        plane: (f32, f32),
        visible: kurbo::Rect,
        scale: f64,
    ) -> Option<usize> {
        // A pass that still holds its encoder encodes this frame in place, so
        // the picture it has is replaced in the same call and painting it first
        // would only cost a render.
        if fallback != Fallback::LastPaint || self.encoder.is_some() {
            return None;
        }
        self.held.iter().position(|held| {
            held.base.plane == plane && held.base.covers(visible) && held.base.holds_scale(scale)
        })
    }

    /// What a frame past the budget answers.
    ///
    /// A caller that holds a raster of this plane asks for nothing: its patch is
    /// sharp, and a stretched paint under it would only delay it
    /// ([`Fallback::Nothing`] answers [`Decision::Nothing`]). A list with nothing
    /// behind it shows the last encode instead, which is stale in sharpness only
    /// ([`Decision::Stale`]).
    ///
    /// A caller that encodes on a worker asks this for the frame an
    /// [`Ask::prepare`] declined.
    pub fn refusal(&mut self, list: &Arc<[Primitive]>, fallback: Fallback) -> Decision {
        let kept = matches!(
            (fallback, &self.drawn),
            (Fallback::LastPaint, Some(drawn)) if Arc::ptr_eq(&drawn.list, list)
        );
        tracing::debug!(budget = LINE_BUDGET, kept, "display list too heavy");
        if kept {
            return Decision::Stale;
        }
        self.drawn = None;
        Decision::Nothing
    }

    /// What `decision` composites, or `None` when the frame paints nothing.
    ///
    /// A frame waiting for its encode shows the paint on screen placed where this
    /// frame puts the same surface units, so it lags in sharpness and lands nowhere
    /// else.
    /// A paint that lands off the window is no picture at all, since a page step
    /// that lands at once moves it a whole window up, so that frame answers `None`.
    #[must_use]
    pub fn painted(&self, decision: &Decision, frame: &region::Frame) -> Option<Painted<'_>> {
        match decision {
            Decision::Fresh => Some(self.painted_whole()),
            Decision::Stale | Decision::Needs(_) => {
                let drawn = self.drawn.as_ref()?;
                let painted = self.place_stale(drawn, frame);
                paint_reaches_window(painted.quad, frame.win).then_some(painted)
            }
            Decision::Nothing => None,
        }
    }

    /// The paint on screen as the whole window it covers.
    fn painted_whole(&self) -> Painted<'_> {
        let whole = dim::whole(self.size.0 as f32, self.size.1 as f32);
        Painted {
            texture: &self.texture,
            src: whole,
            quad: Quad::rect(whole),
        }
    }

    /// The paint on screen placed where `frame` puts the surface it shows.
    ///
    /// The paint of `drawn` covers the window of the frame it painted, so the
    /// picture lands where the mapping `to_window ∘ drawn.to_window⁻¹` puts it: a
    /// drag changes the fit scale, and a frame pushed past the budget may have
    /// zoomed as well.
    /// A plane that moved under the paint is one stretch inside that chain (see
    /// [`paint_place`]).
    fn place_stale(&self, drawn: &Drawn, frame: &region::Frame) -> Painted<'_> {
        let (src, quad) = paint_place(drawn, frame);
        Painted {
            texture: &self.texture,
            src,
            quad,
        }
    }

    /// Take a window size, rebuilding the target when it moved.
    fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        if self.size == size {
            return;
        }
        let (target, view, texture) = target_of(device, &self.uploader, size);
        self.target = target;
        self.view = view;
        self.texture = texture;
        self.size = size;
    }
}

/// The render target, its view and the composite form of that view.
fn target_of(
    device: &wgpu::Device,
    uploader: &Uploader,
    size: (u32, u32),
) -> (wgpu::Texture, wgpu::TextureView, Texture) {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vv scene"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // The one format vello takes, and the format of every other texture in
        // this tree, so the bytes reach the screen unchanged.
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            // vello paints with compute work, so the target is a storage
            // binding and not only a render attachment.
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let texture = uploader.wrap(&view, size);
    (target, view, texture)
}

/// The transform that maps surface units onto window pixels.
///
/// This is the draw transform of [`region::Frame`]: the plane scales per axis,
/// turns by the frame's angle about its own center, and that center sits at the
/// window middle plus the pan.
#[must_use]
pub fn to_window(frame: &region::Frame) -> Affine {
    let (w, h) = (f64::from(frame.img.width), f64::from(frame.img.height));
    let scale = (f64::from(frame.scale.x), f64::from(frame.scale.y));
    let center = (
        f64::from(frame.win.width) / 2.0 + f64::from(frame.pan.x),
        f64::from(frame.win.height) / 2.0 + f64::from(frame.pan.y),
    );
    Affine::translate(center)
        * Affine::rotate(f64::from(frame.angle).to_radians())
        * Affine::scale_non_uniform(scale.0, scale.1)
        * Affine::translate((-w / 2.0, -h / 2.0))
}

/// How much of the window each side adds to the encoded band.
///
/// A pan or a nudge that stays inside the padding costs no encode, and a zoom that
/// shrinks the window keeps drawing the band it already has.
/// The margin is a fraction of the window, so a deep zoom pads a small box and a fit
/// view pads a large one.
const BAND_MARGIN: f64 = 0.5;

/// How much of the window each side adds to a band encoded ahead of a page step.
///
/// Two bands of a page step have to cover every frame of the glide between them, so
/// they overlap by more than one window: the step is one window, and a band padded
/// by one window on each side still holds the frame that lands on the spread beside
/// it. It is a worked band and not the band a frame asks for, so the extra is only
/// paid while the view holds still.
const AHEAD_MARGIN: f64 = 1.0;

/// The surface box the window `to_window` names.
///
/// The window's four corners mapped back through the frame, so a turn and a pan
/// both land in the box as they read: a turned window covers the box its corners
/// span, which is what a primitive must meet to be visible.
/// A frame with no drawable plane answers a box that is not finite, and
/// [`band_of`] then keeps everything.
#[must_use]
fn window_hull(to_window: Affine, size: (u32, u32)) -> kurbo::Rect {
    let inverse = to_window.inverse();
    let (w, h) = (f64::from(size.0), f64::from(size.1));
    let corners =
        [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| inverse * kurbo::Point::new(x, y));
    let mut hull = kurbo::Rect::new(corners[0].x, corners[0].y, corners[0].x, corners[0].y);
    for point in &corners[1..] {
        hull = hull.union(kurbo::Rect::new(point.x, point.y, point.x, point.y));
    }
    hull
}

/// The box of a plane that `frame` shows, padded by [`BAND_MARGIN`] on each
/// side, or `None` for a frame whose window maps onto no box.
///
/// This is the box [`SceneView`] culls its encode to, and the box a source that
/// lists one part of its plane is asked for (see
/// [`vv_source::surface::Surface::display_box`]): one policy for both, so a source
/// never builds a list of ink the frame cannot show.
#[must_use]
pub fn band_for(frame: &region::Frame) -> Option<region::Crop> {
    box_of(frame, BAND_MARGIN)
}

/// The box a band encoded ahead of a page step keeps, or `None` for a frame
/// whose window maps onto no box.
///
/// This is [`band_for`] widened by [`AHEAD_MARGIN`], and it is the box a source
/// that lists one part of its plane is asked for beside the box the window shows:
/// the list has to hold the ink of the spreads a step can reach, or the encode of
/// that band would paint the half of them its own list happened to keep.
#[must_use]
pub fn ahead_band(frame: &region::Frame) -> Option<region::Crop> {
    box_of(frame, AHEAD_MARGIN)
}

/// The surface box `frame` shows, padded by `margin` times its size on each
/// side, as a [`region::Crop`].
fn box_of(frame: &region::Frame, margin: f64) -> Option<region::Crop> {
    let size = (
        frame.win.width.max(0.0).round() as u32,
        frame.win.height.max(0.0).round() as u32,
    );
    let band = band_of(window_hull(to_window(frame), size), margin);
    let finite =
        band.x0.is_finite() && band.y0.is_finite() && band.x1.is_finite() && band.y1.is_finite();
    finite.then(|| {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a surface box is f32 everywhere else in the tree, and a box that does not \
                      fit an f32 is a frame no source can list"
        )]
        region::crop(
            band.x0 as f32,
            band.y0 as f32,
            band.width() as f32,
            band.height() as f32,
        )
    })
}

/// The band an encode keeps for the window `visible` names: that box, padded by
/// `margin` times its size on each side ([`BAND_MARGIN`] for a frame's own band
/// and [`AHEAD_MARGIN`] for one encoded ahead of a page step).
///
/// A box that is not finite (a frame whose scale is zero or NaN) answers a band that
/// holds everything, because dropping primitives would only add a second failure to
/// an unusable frame.
#[must_use]
fn band_of(visible: kurbo::Rect, margin: f64) -> kurbo::Rect {
    let finite = visible.x0.is_finite()
        && visible.y0.is_finite()
        && visible.x1.is_finite()
        && visible.y1.is_finite();
    if !finite {
        return kurbo::Rect::new(
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        );
    }
    visible.inflate(visible.width() * margin, visible.height() * margin)
}

/// Whether a list that answers `list_box` carries the ink of the box `visible`
/// names.
///
/// A box of `None` is a list of the whole plane, which holds every box.
/// A book answers one list per box (see `Surface::lists_a_box`), and that list
/// carries the pages its box reaches and nothing else, so a window past the box is
/// ink the list never had.
/// A box that is not finite answers `true`, the way [`band_of`] keeps everything for
/// a frame that maps onto no box.
#[must_use]
fn list_holds(list_box: Option<region::Crop>, visible: kurbo::Rect) -> bool {
    let Some(list_box) = list_box else {
        return true;
    };
    let (x0, y0, x1, y1) = (visible.x0, visible.y0, visible.x1, visible.y1);
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return true;
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a surface box is f32 everywhere else in the tree, and a box that does not fit \
                  an f32 is a frame no source can list"
    )]
    let asked = region::crop(x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32);
    list_box.contains_rect(&asked)
}

/// Whether a primitive of `bounds` must enter the encode for `band`.
///
/// `bounds` is [`bounds_of`]'s answer, kept beside the count in [`Counts`] because
/// measuring it walks every element of the path.
/// A clip, a layer and a marker carry no ink of their own and the stack must keep
/// the order the producer wrote, so they always stay: dropping a `PushClip` would
/// leave its `PopClip` to close a clip it never opened.
#[must_use]
fn reaches(bounds: Option<kurbo::Rect>, band: kurbo::Rect) -> bool {
    match bounds {
        // The pass cannot state the box, so it keeps the primitive.
        None => true,
        // A shape of no area is one `vello` may still draw (a zero-width stroke
        // is a hairline), so it never culls.
        Some(bounds) if bounds.is_zero_area() => true,
        Some(bounds) => !bounds.intersect(band).is_zero_area(),
    }
}

/// The box a primitive paints inside, in surface units, or `None` when the pass
/// must keep it.
///
/// The box is conservative on purpose: a glyph's own outline is not in the run, so
/// a run's box is the hull of its origins padded by two ems and a stroked path's box
/// reaches half its width past the centre line. A box that is too large only costs
/// the encode of a primitive the frame does not show.
#[must_use]
fn bounds_of(primitive: &Primitive) -> Option<kurbo::Rect> {
    match primitive {
        Primitive::Rect { rect, .. } => Some(*rect),
        Primitive::Path {
            path,
            transform,
            stroke,
            ..
        } => {
            let reach = stroke.as_ref().map_or(0.0, |outline| {
                outline.style.width * longest_axis(transform) / 2.0
            });
            Some(
                transform
                    .transform_rect_bbox(path.bounding_box())
                    .inflate(reach, reach),
            )
        }
        Primitive::Glyphs { run, transform, .. } => {
            let reach = f64::from(run.size) * longest_axis(transform) * 2.0;
            let mut hull: Option<kurbo::Rect> = None;
            for glyph in run.glyphs.iter() {
                let origin = *transform * kurbo::Point::new(f64::from(glyph.x), f64::from(glyph.y));
                let point = kurbo::Rect::new(origin.x, origin.y, origin.x, origin.y);
                // The hull of the origins, and never a box that also holds the
                // origin of the plane: a run that landed somewhere else would
                // keep itself in every band.
                hull = Some(hull.map_or(point, |hull| hull.union(point)));
            }
            Some(hull.unwrap_or(kurbo::Rect::ZERO).inflate(reach, reach))
        }
        Primitive::Image { pixels, transform } => {
            let (w, h) = (
                f64::from(pixels.width().raw()),
                f64::from(pixels.height().raw()),
            );
            Some(transform.transform_rect_bbox(kurbo::Rect::new(0.0, 0.0, w, h)))
        }
        Primitive::PushClip { .. }
        | Primitive::PopClip
        | Primitive::PushLayer { .. }
        | Primitive::PopLayer => None,
    }
}

/// The longest axis a transform maps a unit vector onto.
///
/// A stroke width and an em are stated in the shape's own units, so a box that
/// reaches for them has to ask the transform how far they land.
#[must_use]
fn longest_axis(transform: &Affine) -> f64 {
    let [xx, yx, xy, yy, _, _] = transform.as_coeffs();
    xx.hypot(yx).max(xy.hypot(yy))
}

/// Whether [`SceneView::clipped`] has an answer for `primitive`.
///
/// A fill always does, and so does a stroke whose outline is laid along the path
/// alone. A dashed stroke is the one shape the clip cannot state, and a placement
/// that maps no length at all has no box to flatten to.
#[must_use]
fn clippable(primitive: &Primitive) -> bool {
    let Primitive::Path {
        transform, stroke, ..
    } = primitive
    else {
        return false;
    };
    let stretch = longest_axis(transform);
    stretch.is_finite()
        && stretch > 0.0
        && stroke
            .as_ref()
            .is_none_or(|outline| outline.style.dash_pattern.is_empty())
}

/// The most flattened lines one frame may ask `vello` for.
///
/// `vello_encoding::BufferSizes::new` fixes that buffer at `1 << 21` entries
/// ("hand picked to accommodate the vello test scenes as well as paris-30k"), and a
/// frame that runs past it is abandoned without an error.
/// [`Work`] over-reports what the flattener writes, by 1.16 at an eighth of the fit
/// scale, 2.2 at one to one and 4.5 at a deep zoom, so this budget keeps a third
/// of the buffer clear in the worst case (see `docs/measurements/display-budget.md`).
const LINE_BUDGET: f64 = ((1u32 << 21) * 3 / 4) as f64;

/// The most lines one primitive may ask `vello` to flatten before the encoder
/// clips it to the band.
///
/// A path is a document's own geometry, so nothing bounds what a producer wrote:
/// one page-spanning path of twenty thousand curves asks for more than a whole band,
/// and clipping it is the only way that frame paints at all. A primitive under the
/// budget is handed over whole, because the clip walks and flattens the path on the
/// frame thread, which is 20 to 45 ms on the fixtures this tree tests.
const PRIMITIVE_BUDGET: f64 = LINE_BUDGET;

/// The deviation, in device pixels, a clipped curve may show at the scale its
/// band was encoded for.
///
/// A clipped primitive becomes edges, so this is the one place where a curve stops
/// being flattened by `vello` at the frame's own zoom and becomes a polyline. A
/// quarter pixel is under what area sampling resolves.
const CLIP_PX: f64 = 0.25;

/// The factor a frame's scale may grow past the one its band was flattened for
/// before the band is encoded again.
///
/// [`CLIP_PX`] is the deviation at the encode's scale, so the top of the ladder shows
/// half a pixel and a deeper frame re-encodes, walking only the curves that reach the
/// new band.
const LADDER: f64 = 2.0;

/// The reciprocal square root of the tolerance `vello` flattens to.
///
/// It is the tolerance `vello_encoding` sizes its own buffers with — 0.2 device
/// pixels, so the factor of the line count below is `1 / sqrt(0.2)`.
const RSQRT_OF_TOLERANCE: f64 = 2.236_067_977_5;

/// `sqrt(n * (n - 1) / 8)` of Wang's formula, for each curve degree.
const QUAD_DEGREE: f64 = 0.5;
const CUBIC_DEGREE: f64 = 0.866_025_403_78;

/// The floor this pass puts under one curve, in lines.
///
/// `vello_encoding` floors its own count at five, and the sweep in
/// `docs/measurements/display-budget.md` found that short: a wave of eight units at a
/// quarter of the fit scale flattens to six lines a curve, and an estimate floored at
/// five answered 0.84 of the lines the renderer wrote. Eight is flat over the sweep's
/// small scales, where a curve is a few Euler-spiral pieces and each piece draws at
/// least one line.
const LINES_PER_CURVE: f64 = 8.0;

/// How many curves a glyph's outline stands for, when the face cannot say.
///
/// The pass reads the curve count of a glyph from its own outline (see [`Faces`]),
/// so this is only the answer for a glyph the face does not carry: `vello` draws
/// `.notdef` there, and a count that must never under-report charges one em-sized
/// glyph several times over.
const CURVES_PER_GLYPH: f64 = 40.0;

/// The outlines of every glyph a list's runs name, read from the face itself.
///
/// A run carries glyph ids and its face's bytes and never geometry, so the pass
/// cannot measure its ink without resolving the outlines `vello` will resolve.
/// It resolves one outline per glyph id and keeps what it found, so a map of fifteen
/// hundred labels walks the few dozen letters it names once.
#[derive(Default)]
struct Faces {
    /// One entry per face a run has named, keyed by the address of its bytes and
    /// its index.
    faces: HashMap<(usize, u32), Face>,
}

/// What the outline of each glyph one face has been asked for is made of.
struct Face {
    /// The bytes the outlines were read from, kept so the address they are keyed on
    /// cannot be handed to another face while the entry lives.
    bytes: Arc<[u8]>,
    /// The face index the run named.
    index: u32,
    /// The outline of each glyph id this face has answered for.
    glyphs: HashMap<u32, Outline>,
}

/// What flattening one glyph outline costs.
///
/// The two halves are counted apart because they behave apart: a straight segment is
/// one line at any zoom, and a curve is the lines Wang's formula gives it at the
/// frame's scale.
#[derive(Clone, Copy, Debug, Default)]
struct Outline {
    /// The quadratics and cubics the outline draws.
    curves: f64,
    /// The straight segments, a close included, which carry one line each.
    lines: f64,
}

impl Faces {
    /// What the outline of glyph `id` in the face of `run` asks a flattener for.
    ///
    /// A bound rather than nothing when the face does not resolve or carries no such
    /// glyph, because a count that over-reports is a frame kept back and a count that
    /// under-reports is a frame `vello` paints nothing of.
    fn outline(&mut self, run: &GlyphRun, id: u32) -> Outline {
        let entry = self
            .faces
            .entry((run.font.as_ptr() as usize, run.face))
            .or_insert_with(|| Face {
                bytes: Arc::clone(&run.font),
                index: run.face,
                glyphs: HashMap::new(),
            });
        if let Some(outline) = entry.glyphs.get(&id) {
            return *outline;
        }
        let outline = read_outline(&entry.bytes, entry.index, id).unwrap_or(Outline {
            curves: CURVES_PER_GLYPH,
            lines: 0.0,
        });
        entry.glyphs.insert(id, outline);
        outline
    }
}

/// What the outline of glyph `id` in the face of `bytes` is made of, or `None`
/// when the face or the glyph does not resolve.
fn read_outline(bytes: &[u8], index: u32, id: u32) -> Option<Outline> {
    use skrifa::{
        FontRef, GlyphId, MetadataProvider as _,
        instance::{LocationRef, Size},
        outline::DrawSettings,
    };
    let font = FontRef::from_index(bytes, index).ok()?;
    let glyph = font.outline_glyphs().get(GlyphId::new(id))?;
    let mut pen = CurvePen::default();
    glyph
        .draw(
            DrawSettings::unhinted(Size::new(1.0), LocationRef::default()),
            &mut pen,
        )
        .ok()?;
    Some(pen.outline)
}

/// Counts what one glyph outline is made of.
///
/// The coordinates do not matter here: a curve flattens by the length it spans, which
/// the run's own size states (see [`count`]), and a straight segment flattens to one
/// line whatever it spans.
#[derive(Default)]
struct CurvePen {
    /// What the outline asked for so far.
    outline: Outline,
}

impl skrifa::outline::OutlinePen for CurvePen {
    fn move_to(&mut self, _x: f32, _y: f32) {}

    fn line_to(&mut self, _x: f32, _y: f32) {
        self.outline.lines += 1.0;
    }

    fn quad_to(&mut self, _cx: f32, _cy: f32, _x: f32, _y: f32) {
        self.outline.curves += 1.0;
    }

    fn curve_to(&mut self, _a: f32, _b: f32, _c: f32, _d: f32, _x: f32, _y: f32) {
        self.outline.curves += 1.0;
    }

    fn close(&mut self) {
        self.outline.lines += 1.0;
    }
}

/// What one band asks `vello` to flatten.
///
/// `vello` flattens in device units, and the lines a curve becomes grow with the
/// square root of the scale it lands at (Wang's formula), so the counts are kept in
/// surface units and the frame applies its own square root: a zoom or a pan costs no
/// walk of the paths.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    /// The segments that flatten to one line each, at any scale.
    lines: f64,
    /// The lines the curve segments become at one to one.
    curves: f64,
    /// The number of curve segments, which carry [`LINES_PER_CURVE`] each.
    curve_count: f64,
}

impl Work {
    /// The lines this work becomes when the band lands at `scale`.
    #[must_use]
    fn lines_at(&self, scale: f64) -> f64 {
        if !(scale.is_finite() && scale > 0.0) {
            return f64::INFINITY;
        }
        let curves = self.curves * scale.sqrt() * RSQRT_OF_TOLERANCE;
        self.lines + curves.max(LINES_PER_CURVE * self.curve_count)
    }

    /// Whether `vello` cannot hold the band at `scale`.
    #[must_use]
    fn too_heavy(&self, scale: f64) -> bool {
        self.lines_at(scale) > LINE_BUDGET
    }

    /// Add `curves` glyph curves, each spanning at most `span` units at one to
    /// one.
    ///
    /// A run whose em cannot be stated still occupies the flatten pass, so it falls to
    /// one line a curve rather than to a count of nothing.
    fn glyphs(&mut self, curves: f64, span: f64) {
        let bound = curves * span;
        if bound.is_finite() {
            self.curves += bound;
            self.curve_count += curves;
        } else {
            self.lines += curves.max(1.0);
        }
    }

    /// Add one curve, whose Wang bound at one to one is `lines` lines.
    fn curve(&mut self, lines: f64) {
        if lines.is_finite() && lines > 0.0 {
            self.curves += lines;
            self.curve_count += 1.0;
        } else {
            // A segment the bound cannot state still occupies the flatten pass.
            self.lines += 1.0;
        }
    }
}

impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, other: Self) {
        self.lines += other.lines;
        self.curves += other.curves;
        self.curve_count += other.curve_count;
    }
}

/// What the pass has measured of one primitive.
///
/// The box and the count are pure functions of the primitive and its own transform,
/// so they never change while the list lives. They are kept rather than measured
/// again because measuring them walks every element of the path, and a book's page is
/// one merged glyph-outline path of a hundred thousand curves.
#[derive(Clone, Copy, Default)]
struct Counted {
    /// The box the primitive's ink reaches ([`bounds_of`]), once a band has
    /// reached for it.
    reach: Reach,
    /// What it asks `vello` to flatten ([`count`]), or `None` until a band keeps
    /// it.
    ///
    /// A list measures every box on its first band, but counts only the ink it keeps:
    /// a frame that shows one page of a book pays for that page and never for the
    /// whole document.
    work: Option<Work>,
}

/// The box of one primitive, as far as the pass has got with it.
#[derive(Clone, Copy, Default)]
enum Reach {
    /// No band has asked for it yet.
    #[default]
    Unmeasured,
    /// [`bounds_of`]'s answer, and `None` for a primitive the pass keeps
    /// whatever the band: a clip, a layer or a marker.
    Measured(Option<kurbo::Rect>),
}

/// The counts of one list, one per primitive.
///
/// The list is the key, the rule [`Base`] and the image table follow: another list is
/// another set of paths, and the counts of one say nothing about another.
struct Counts {
    /// The list every entry was counted from.
    list: Arc<[Primitive]>,
    /// One per primitive of `list`, in its order.
    per: Vec<Counted>,
    /// The outlines the list's glyph runs were counted from, which outlive the
    /// band that first reached them.
    faces: Faces,
}

impl Counts {
    /// Measure nothing yet of `list`: both halves are filled the first time a
    /// band asks for them.
    fn new(list: &Arc<[Primitive]>) -> Self {
        Self {
            list: Arc::clone(list),
            per: vec![Counted::default(); list.len()],
            faces: Faces::default(),
        }
    }

    /// Whether these are the counts of `list`.
    fn holds(&self, list: &Arc<[Primitive]>) -> bool {
        Arc::ptr_eq(&self.list, list)
    }

    /// The primitives whose ink reaches `band`, in list order, each with what it
    /// asks `vello` to flatten, and the sum of those asks.
    fn survey(&mut self, band: kurbo::Rect) -> (Vec<(usize, Work)>, Work) {
        let Counts { list, per, faces } = self;
        let mut kept = Vec::new();
        let mut work = Work::default();
        for (index, (primitive, counted)) in list.iter().zip(per).enumerate() {
            let bounds = match counted.reach {
                Reach::Measured(bounds) => bounds,
                Reach::Unmeasured => {
                    let bounds = bounds_of(primitive);
                    counted.reach = Reach::Measured(bounds);
                    bounds
                }
            };
            if !reaches(bounds, band) {
                continue;
            }
            let asks = *counted.work.get_or_insert_with(|| {
                let mut asks = Work::default();
                count(&mut asks, primitive, faces);
                asks
            });
            kept.push((index, asks));
            work += asks;
        }
        (kept, work)
    }

    /// How many primitives are counted, which a test reads to prove that a
    /// second survey of the same list counts nothing again.
    #[cfg(test)]
    fn counted(&self) -> usize {
        self.per
            .iter()
            .filter(|counted| counted.work.is_some())
            .count()
    }

    /// How many primitives are measured, which a test reads to prove that one
    /// survey measures the boxes of the whole list and counts only its band.
    #[cfg(test)]
    fn measured(&self) -> usize {
        self.per
            .iter()
            .filter(|counted| matches!(counted.reach, Reach::Measured(_)))
            .count()
    }
}

/// Add what `vello` flattens for `primitive` to `work`.
///
/// The counts land in surface units — a primitive's own transform is applied here —
/// so a frame scales them without a second walk of the paths.
/// `faces` answers the curve count of a glyph run, and holds what it resolved so one
/// band of a list never reads an outline twice.
fn count(work: &mut Work, primitive: &Primitive, faces: &mut Faces) {
    match primitive {
        // A rect carries no transform, so its four sides are surface units
        // already, plus the close a fill adds.
        Primitive::Rect { .. } => work.lines += 5.0,
        Primitive::Path {
            path,
            transform,
            stroke,
            ..
        } => {
            let width = stroke.as_ref().map_or(0.0, |outline| outline.style.width);
            count_path(work, path, Some(transform), width);
        }
        // A clip path is flattened like a fill, so it is counted like one.
        Primitive::PushClip {
            path, transform, ..
        } => {
            count_path(work, path, Some(transform), 0.0);
        }
        Primitive::Glyphs { run, transform, .. } => {
            // A run carries no outline, so its ink is the outlines of the face it
            // names, read once per glyph id (see [`Faces`]). `vello` flattens a curve
            // of them at the em the run lands at, which grows with the zoom the way a
            // path's does.
            let em = f64::from(run.size) * longest_axis(transform);
            let mut curves = 0.0;
            for glyph in run.glyphs.iter() {
                let outline = faces.outline(run, glyph.id);
                work.lines += outline.lines;
                curves += outline.curves;
            }
            work.glyphs(curves, CUBIC_DEGREE * em.sqrt());
        }
        // A picture is a brush: it uploads and samples, and flattens nothing.
        Primitive::Image { .. }
        | Primitive::PushLayer { .. }
        | Primitive::PopLayer
        | Primitive::PopClip => {}
    }
}

/// Add the segments of `path`, placed by `transform`, to `work`.
///
/// `width` is the stroke the path is outlined by, in the path's own units, and zero
/// for a fill: a stroke is two offset curves of its centre line, and every vertex adds
/// a join or a cap of its own width, which flattens like a curve spanning that width.
fn count_path(work: &mut Work, path: &kurbo::BezPath, transform: Option<&Affine>, width: f64) {
    let at = transform.copied();
    let place = |point: kurbo::Point| match at {
        Some(affine) => affine * point,
        None => point,
    };
    let sides = if width > 0.0 { 2.0 } else { 1.0 };
    let join = width * at.map_or(1.0, |affine| longest_axis(&affine));
    let mut start: Option<kurbo::Point> = None;
    let mut last: Option<kurbo::Point> = None;
    let vertex = |work: &mut Work| {
        work.lines += sides;
        if width > 0.0 {
            work.curve(QUAD_DEGREE * join.sqrt());
        }
    };
    for element in path.elements() {
        match *element {
            PathEl::MoveTo(point) => {
                if last.is_some() && start.is_some() {
                    vertex(work);
                }
                start = Some(point);
                last = Some(point);
            }
            PathEl::LineTo(point) => {
                vertex(work);
                last = Some(point);
            }
            PathEl::QuadTo(control, point) => {
                let from = last.or(start).unwrap_or(point);
                let deviation = (place(from).to_vec2() - place(control).to_vec2() * 2.0
                    + place(point).to_vec2())
                .hypot();
                work.curve(sides * QUAD_DEGREE * deviation.max(0.0).sqrt());
                last = Some(point);
            }
            PathEl::CurveTo(control_a, control_b, point) => {
                let from = last.or(start).unwrap_or(point);
                let first = (place(from).to_vec2() - place(control_a).to_vec2() * 2.0
                    + place(control_b).to_vec2())
                .hypot();
                let second = (place(control_a).to_vec2() - place(control_b).to_vec2() * 2.0
                    + place(point).to_vec2())
                .hypot();
                work.curve(sides * CUBIC_DEGREE * first.max(second).max(0.0).sqrt());
                last = Some(point);
            }
            PathEl::ClosePath => {
                if last.is_some() && start.is_some() {
                    vertex(work);
                }
                last = start;
            }
        }
    }
}

/// `path` as edges: every curve the box `local` misses becomes the chord
/// between its own ends, and every curve that reaches the box is flattened to
/// `tolerance`.
///
/// `local` is the band in the path's own units, and `tolerance` is in those units
/// too, so one walk of the path answers edges a single clip can use at any placement.
///
/// The substitution is exact rather than an approximation: a curve lies inside the
/// hull of its control points, so a hull the box misses cannot bulge into it, and a
/// chord between those ends lies in the same hull. Only the curves that do reach the
/// band are walked, which is what keeps a deep zoom cheap.
fn edges(path: &kurbo::BezPath, local: kurbo::Rect, tolerance: f64) -> kurbo::BezPath {
    let mut out = kurbo::BezPath::new();
    let mut start = kurbo::Point::ZERO;
    let mut from = kurbo::Point::ZERO;
    for element in path.elements() {
        match *element {
            PathEl::MoveTo(point) => {
                out.move_to(point);
                start = point;
                from = point;
            }
            PathEl::LineTo(point) => {
                out.line_to(point);
                from = point;
            }
            PathEl::QuadTo(control, point) => {
                let hull = hull_of(&[from, control, point]);
                if reaches(Some(hull), local) {
                    flatten_into(
                        &[PathEl::MoveTo(from), PathEl::QuadTo(control, point)],
                        tolerance,
                        &mut out,
                    );
                } else {
                    out.line_to(point);
                }
                from = point;
            }
            PathEl::CurveTo(control_a, control_b, point) => {
                let hull = hull_of(&[from, control_a, control_b, point]);
                if reaches(Some(hull), local) {
                    flatten_into(
                        &[
                            PathEl::MoveTo(from),
                            PathEl::CurveTo(control_a, control_b, point),
                        ],
                        tolerance,
                        &mut out,
                    );
                } else {
                    out.line_to(point);
                }
                from = point;
            }
            PathEl::ClosePath => {
                out.close_path();
                from = start;
            }
        }
    }
    out
}

/// The box that holds `points`.
fn hull_of(points: &[kurbo::Point]) -> kurbo::Rect {
    let mut hull = kurbo::Rect::new(points[0].x, points[0].y, points[0].x, points[0].y);
    for point in &points[1..] {
        hull = hull.union(kurbo::Rect::new(point.x, point.y, point.x, point.y));
    }
    hull
}

/// Push the lines of `elements` flattened to `tolerance` into `out`.
fn flatten_into(elements: &[PathEl], tolerance: f64, out: &mut kurbo::BezPath) {
    kurbo::flatten(elements.iter().copied(), tolerance, |element| {
        if let PathEl::LineTo(point) = element {
            out.line_to(point);
        }
    });
}

/// `path` placed in surface units.
///
/// The copy is what `apply_affine` needs: the edges of a path are walked once per
/// encode and dropped once the encode is made.
fn placed(path: &kurbo::BezPath, transform: Affine) -> kurbo::BezPath {
    let mut out = path.clone();
    out.apply_affine(transform);
    out
}

/// The band in the units of a path placed by `transform`, reached by `reach`,
/// or `None` for a placement no box bounds.
///
/// A box of the band's inverse image is a superset of it, so a curve this box misses
/// misses the band too, and one it keeps is only walked and clipped: the answer is
/// conservative in cost and exact in geometry.
fn local_box(band: kurbo::Rect, transform: &Affine, reach: f64) -> Option<kurbo::Rect> {
    let inverse = transform.inverse();
    if inverse
        .as_coeffs()
        .iter()
        .any(|coefficient| !coefficient.is_finite())
    {
        return None;
    }
    let boxed = inverse.transform_rect_bbox(band);
    boxed.is_finite().then(|| boxed.inflate(reach, reach))
}

/// The polygons of `path` that lie inside `band`, `path` read as closed.
///
/// Sutherland–Hodgman, one side of the rect at a time: a rect is convex, so each pass
/// is a walk of the polygon's edges and the four of them answer exactly the part of it
/// the rect holds.
/// A subpath survives as one polygon or as nothing, so a hole stays a hole under
/// either fill rule.
fn clip_polygons(path: &kurbo::BezPath, band: kurbo::Rect) -> kurbo::BezPath {
    let mut out = kurbo::BezPath::new();
    let mut polygon: Vec<kurbo::Point> = Vec::new();
    for element in path.elements() {
        match *element {
            PathEl::MoveTo(point) => {
                push_polygon(&mut polygon, band, &mut out);
                polygon.push(point);
            }
            // `edges` writes lines, so a curve here is the one shape this clip
            // cannot split: its chord is the edge a fill would draw between the
            // same ends.
            PathEl::LineTo(point) | PathEl::QuadTo(_, point) | PathEl::CurveTo(_, _, point) => {
                polygon.push(point);
            }
            PathEl::ClosePath => push_polygon(&mut polygon, band, &mut out),
        }
    }
    push_polygon(&mut polygon, band, &mut out);
    out
}

/// Clip `polygon` to `band` and append it to `out`, then empty it.
fn push_polygon(polygon: &mut Vec<kurbo::Point>, band: kurbo::Rect, out: &mut kurbo::BezPath) {
    let clipped = clip_polygon(polygon, band);
    polygon.clear();
    if clipped.len() < 3 {
        return;
    }
    out.move_to(clipped[0]);
    for point in &clipped[1..] {
        out.line_to(*point);
    }
    out.close_path();
}

/// The part of `points` inside `band`, read as a closed polygon.
fn clip_polygon(points: &[kurbo::Point], band: kurbo::Rect) -> Vec<kurbo::Point> {
    if points.len() < 3 {
        return Vec::new();
    }
    let mut polygon = points.to_vec();
    polygon = clip_half(
        &polygon,
        |point| point.x >= band.x0,
        |a, b| cross_x(a, b, band.x0),
    );
    polygon = clip_half(
        &polygon,
        |point| point.x <= band.x1,
        |a, b| cross_x(a, b, band.x1),
    );
    polygon = clip_half(
        &polygon,
        |point| point.y >= band.y0,
        |a, b| cross_y(a, b, band.y0),
    );
    polygon = clip_half(
        &polygon,
        |point| point.y <= band.y1,
        |a, b| cross_y(a, b, band.y1),
    );
    polygon
}

/// The part of `polygon` on the side `inside` names, one pass of a clip.
fn clip_half(
    polygon: &[kurbo::Point],
    inside: impl Fn(kurbo::Point) -> bool,
    cross: impl Fn(kurbo::Point, kurbo::Point) -> kurbo::Point,
) -> Vec<kurbo::Point> {
    let mut out = Vec::with_capacity(polygon.len() + 4);
    for (index, &current) in polygon.iter().enumerate() {
        // The edge before the first vertex closes the polygon, because a fill
        // closes a subpath whether the producer wrote it or not.
        let previous = polygon[(index + polygon.len() - 1) % polygon.len()];
        let (current_inside, previous_inside) = (inside(current), inside(previous));
        if current_inside != previous_inside {
            out.push(cross(previous, current));
        }
        if current_inside {
            out.push(current);
        }
    }
    out
}

/// Where the edge `a` to `b` crosses the vertical line `x`.
fn cross_x(a: kurbo::Point, b: kurbo::Point, x: f64) -> kurbo::Point {
    let t = (x - a.x) / (b.x - a.x);
    kurbo::Point::new(x, a.y + t * (b.y - a.y))
}

/// Where the edge `a` to `b` crosses the horizontal line `y`.
fn cross_y(a: kurbo::Point, b: kurbo::Point, y: f64) -> kurbo::Point {
    let t = (y - a.y) / (b.y - a.y);
    kurbo::Point::new(a.x + t * (b.x - a.x), y)
}

/// What `vello` flattens for a path that is already edges, in surface units.
///
/// Every vertex is one line, and the close of a subpath is one more.
fn edges_work(path: &kurbo::BezPath) -> Work {
    let mut work = Work::default();
    count_path(&mut work, path, None, 0.0);
    work
}

/// The brush of a paint, whether a flat color or a ramp this call owns.
enum Brush {
    /// One color.
    Solid(VelloColor),
    /// A ramp, and the space its own geometry is written in.
    ///
    /// A linear ramp is written in surface units, so its space is the identity; a
    /// radial keeps its circles in its own space and lets that space squash them, so
    /// the space travels with the ramp (see [`brush_at`]).
    Ramp { gradient: Gradient, space: Affine },
}

/// The brush of `paint`.
fn brush(paint: &Paint) -> Brush {
    match paint {
        Paint::Solid(color) => Brush::Solid(vello_color(*color)),
        Paint::Linear {
            from,
            to,
            stops,
            spread,
        } => Brush::Ramp {
            gradient: Gradient {
                kind: GradientKind::Linear(LinearGradientPosition {
                    start: kurbo::Point::new(from.0, from.1),
                    end: kurbo::Point::new(to.0, to.1),
                }),
                extend: extend(*spread),
                stops: ramp(stops),
                ..Gradient::default()
            },
            // A linear ramp of this list is stated in surface units.
            space: Affine::IDENTITY,
        },
        Paint::Radial {
            center,
            radius,
            focus,
            focus_radius,
            transform,
            stops,
            spread,
        } => Brush::Ramp {
            gradient: Gradient {
                kind: GradientKind::Radial(RadialGradientPosition {
                    start_center: kurbo::Point::new(focus.0, focus.1),
                    start_radius: *focus_radius as f32,
                    end_center: kurbo::Point::new(center.0, center.1),
                    end_radius: *radius as f32,
                }),
                extend: extend(*spread),
                stops: ramp(stops),
                ..Gradient::default()
            },
            space: *transform,
        },
    }
}

/// The brush transform of a ramp whose own space lands on the plane by `space`.
///
/// `shape_at` is the inverse of the shape's transform, which is the brush transform a
/// ramp written in surface units takes: it hands the ramp to the shape's own space,
/// where the fill reads it.
/// A ramp with a space of its own goes through that space first, so `space`
/// multiplies in on the right and the ramp still lands in surface units.
fn brush_at(shape_at: Option<Affine>, space: Affine) -> Affine {
    shape_at.map_or(space, |inverse| inverse * space)
}

/// The stops of a ramp, as vello reads them.
fn ramp(stops: &[Stop]) -> peniko::ColorStops {
    let mut out = peniko::ColorStops::new();
    for stop in stops {
        out.push(ColorStop {
            offset: stop.offset,
            color: vello_color(stop.color).into(),
        });
    }
    out
}

/// What a ramp does past its last stop.
const fn extend(spread: Spread) -> Extend {
    match spread {
        Spread::Pad => Extend::Pad,
        Spread::Repeat => Extend::Repeat,
        // A mirror is a reflect: the ramp runs backwards past its last stop.
        Spread::RepeatMirror => Extend::Reflect,
    }
}

/// The fill rule of a shape.
const fn vello_fill_rule(rule: FillRule) -> Fill {
    match rule {
        FillRule::NonZero => Fill::NonZero,
        FillRule::EvenOdd => Fill::EvenOdd,
    }
}

/// One of this tree's colors as vello's.
fn vello_color(color: Color) -> VelloColor {
    VelloColor::from_rgba8(color.r, color.g, color.b, color.a)
}

/// Where the paint of a frame lands in a window that another frame names.
///
/// The paint covers the window of `drawn.to_window`, so the whole texture fills the
/// rect that `to_window ∘ drawn.to_window⁻¹` names: its middle is the image of the
/// old window's middle, and its scale and turn are the ones of that mapping.
///
/// A plane that moved under the paint is one more stretch in that chain, and the only
/// source that moves one is a treemap, whose plane takes the shape of the window: the
/// paint is stretched from the plane of its own frame onto the plane this one names.
///
/// The stretch belongs *inside* that chain and never beside it: scaling the texture by
/// the plane's ratio on its own applies the old frame's pan and zoom twice.
#[must_use]
fn paint_place(drawn: &Drawn, frame: &region::Frame) -> (Rect, Quad) {
    let plane = (frame.img.width, frame.img.height);
    place_paint(
        drawn.size,
        to_window(frame)
            * Affine::scale_non_uniform(
                f64::from(plane.0) / f64::from(drawn.plane.0),
                f64::from(plane.1) / f64::from(drawn.plane.1),
            )
            * drawn.to_window.inverse(),
    )
}

/// Whether a placed paint lands on any part of the window.
///
/// The quad is the window the paint drew, moved and scaled by the transform between
/// the two frames, so its own box is the picture it composites: a drag moves the paint
/// a fraction of a window and meets it, while a page step that lands at once moves it a
/// whole window and leaves the frame empty.
///
/// The test reads the box of the four corners, so a turned paint whose box meets the
/// window is drawn: over-reporting costs one stale picture, and under-reporting drops a
/// paint the frame could have shown.
#[must_use]
fn paint_reaches_window(quad: Quad, win: dim::WindowSize) -> bool {
    let mut min = Vec2::new(f32::INFINITY, f32::INFINITY);
    let mut max = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    for corner in quad.p {
        min.x = min.x.min(corner.x);
        min.y = min.y.min(corner.y);
        max.x = max.x.max(corner.x);
        max.y = max.y.max(corner.y);
    }
    min.x < win.width && max.x > 0.0 && min.y < win.height && max.y > 0.0
}

/// The paint of `drawn_size` pixels placed by `delta`.
///
/// The whole texture fills the quad `delta` names for it: its corners are the images
/// of the texture's own, which is the one reading a similarity and an anisotropic
/// stretch of the picture both take (see [`paint_place`]).
/// The four land in the order [`Quad::rect`] names them, so the texture's own corners
/// keep their texels whatever the mapping does to the picture.
#[must_use]
fn place_paint(drawn_size: (u32, u32), delta: Affine) -> (Rect, Quad) {
    let (width, height) = (f64::from(drawn_size.0), f64::from(drawn_size.1));
    let src = dim::whole(drawn_size.0 as f32, drawn_size.1 as f32);
    let corner = |x: f64, y: f64| {
        let point = delta * kurbo::Point::new(x, y);
        Vec2::new(point.x as f32, point.y as f32)
    };
    let quad = Quad::new([
        corner(0.0, 0.0),
        corner(width, 0.0),
        corner(width, height),
        corner(0.0, height),
    ]);
    // A mapping that is not finite cannot place a picture, and the window it
    // names shows nothing either: the paint is drawn at its own size in the
    // window's corner, where a picture of a frame that failed to place stands.
    if quad
        .p
        .iter()
        .any(|corner| !(corner.x.is_finite() && corner.y.is_finite()))
    {
        return (src, Quad::rect(dim::whole(src.width(), src.height())));
    }
    (src, quad)
}

/// The picture of an image leaf, as a brush a fill samples.
///
/// The bytes stay straight alpha, the convention of the whole tree: every decoder
/// writes straight bytes and the SVG backend un-premultiplies before it hands a picture
/// over.
fn image_brush(pixels: &DecodedImage) -> ImageBrush {
    let (width, height) = (pixels.width().raw(), pixels.height().raw());
    let data = ImageData {
        data: Blob::from(pixels.as_rgba().to_vec()),
        format: ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width,
        height,
    };
    ImageBrush::new(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{PlacedGlyph, Stroke};

    /// A solid paint, for the primitives the band tests build.
    fn solid() -> Paint {
        Paint::Solid(Color::WHITE)
    }

    /// Whether the band keeps `primitive`, measured as it comes: the walk the kept
    /// counts stand in for.
    fn hits(primitive: &Primitive, band: kurbo::Rect) -> bool {
        reaches(bounds_of(primitive), band)
    }

    /// A rect as a path, which is what a producer that places a rect by a
    /// transform writes.
    fn rect_path(rect: kurbo::Rect) -> kurbo::BezPath {
        let mut path = kurbo::BezPath::new();
        path.move_to(rect.origin());
        path.line_to((rect.x1, rect.y0));
        path.line_to((rect.x1, rect.y1));
        path.line_to((rect.x0, rect.y1));
        path.close_path();
        path
    }

    /// A frame that shows a window of `win` over a plane of `plane` at `scale`,
    /// panned by `pan` and turned by `angle`.
    fn frame(plane: (f32, f32), win: (f32, f32), pan: (f32, f32), scale: f32) -> region::Frame {
        region::Frame {
            img: dim::SurfaceSize::new(plane.0, plane.1),
            win: dim::WindowSize::new(win.0, win.1),
            pan: dim::WindowVector::new(pan.0, pan.1),
            scale: region::Scale::uniform(scale),
            angle: 0.0,
        }
    }

    /// A pan inside the pad costs no encode and one that left it asks for a new one.
    #[test]
    fn a_band_holds_the_window_and_the_pan_around_it() {
        let plane = (400.0, 8000.0);
        let win = (800.0, 600.0);
        let hull =
            |pan_y| window_hull(to_window(&frame(plane, win, (0.0, pan_y), 8.0)), (800, 600));
        let visible = hull(0.0);
        assert!(
            (visible.width() - 100.0).abs() < 1e-9 && (visible.height() - 75.0).abs() < 1e-9,
            "a window of 800 by 600 at scale 8 covers 100 by 75 surface units: {visible:?}"
        );
        let base = Base {
            list: Arc::from(Vec::<Primitive>::new()),
            plane,
            band: band_of(visible, BAND_MARGIN),
            list_box: None,
            work: Work::default(),
            clip_scale: None,
        };
        assert!(
            base.covers(visible),
            "a band covers the window it was made for"
        );
        assert!(
            base.covers(hull(200.0)),
            "the pad holds a pan of half a window"
        );
        assert!(
            !base.covers(hull(1000.0)),
            "a window that left the band is not covered"
        );
    }

    /// A frame whose two axes carry different factors maps each axis at its own.
    #[test]
    fn a_frame_scales_each_axis_at_its_own_factor() {
        let mut squashed = frame((100.0, 400.0), (800.0, 600.0), (0.0, 0.0), 1.0);
        squashed.scale = region::Scale::axes(8.0, 1.5);
        let mapped = to_window(&squashed);
        assert_eq!(
            mapped * kurbo::Point::new(0.0, 0.0),
            kurbo::Point::new(0.0, 0.0)
        );
        assert_eq!(
            mapped * kurbo::Point::new(100.0, 400.0),
            kurbo::Point::new(800.0, 600.0),
            "the box fills the window on both axes"
        );
        let visible = window_hull(mapped, (800, 600));
        assert!(
            (visible.width() - 100.0).abs() < 1e-9 && (visible.height() - 400.0).abs() < 1e-9,
            "the two axes bound different spans: {visible:?}"
        );
    }

    #[test]
    fn a_turned_window_covers_the_box_of_its_corners() {
        let mut turned = frame((400.0, 8000.0), (800.0, 600.0), (0.0, 0.0), 8.0);
        turned.angle = 90.0;
        let hull = window_hull(to_window(&turned), (800, 600));
        assert!(
            (hull.width() - 75.0).abs() < 1e-9 && (hull.height() - 100.0).abs() < 1e-9,
            "a quarter turn swaps the sides: {hull:?}"
        );
    }

    /// A band keeps the ink it reaches and drops the rest, and always keeps a clip,
    /// a layer and their markers.
    #[test]
    fn a_band_keeps_the_primitives_it_reaches() {
        let band = kurbo::Rect::new(0.0, 0.0, 100.0, 100.0);
        let rect = |x: f64| Primitive::Rect {
            rect: kurbo::Rect::new(x, 10.0, x + 20.0, 30.0),
            paint: solid(),
        };
        assert!(hits(&rect(10.0), band), "a rect inside the band stays");
        assert!(!hits(&rect(200.0), band), "a rect outside the band drops");
        let flat = Primitive::Rect {
            rect: kurbo::Rect::new(10.0, 10.0, 90.0, 10.0),
            paint: solid(),
        };
        assert!(
            hits(&flat, band),
            "a shape of no area may still draw a hairline"
        );

        let path = |at: Affine, stroke: Option<Stroke>, fill: bool| Primitive::Path {
            path: rect_path(kurbo::Rect::new(0.0, 0.0, 10.0, 10.0)),
            transform: at,
            fill: fill.then(solid),
            fill_rule: FillRule::NonZero,
            stroke,
        };
        assert!(hits(
            &path(Affine::translate((50.0, 50.0)), None, true),
            band
        ));
        assert!(
            !hits(&path(Affine::translate((150.0, 50.0)), None, true), band),
            "a path that landed outside the band drops"
        );
        let outline = |width| {
            Some(Stroke {
                style: kurbo::Stroke::new(width),
                paint: solid(),
            })
        };
        let hairline = path(Affine::translate((120.0, 50.0)), outline(1.0), false);
        assert!(!hits(&hairline, band), "a hairline well outside is culled");
        let wide = path(Affine::translate((120.0, 50.0)), outline(60.0), false);
        assert!(hits(&wide, band), "a wide stroke reaches into the band");

        let picture = |at: Affine| Primitive::Image {
            pixels: DecodedImage::from_exact(dim::ImgW::new(10), dim::ImgH::new(10), vec![0; 400]),
            transform: at,
        };
        assert!(hits(&picture(Affine::translate((50.0, 50.0))), band));
        assert!(!hits(&picture(Affine::translate((500.0, 500.0))), band));

        let run = |at: Affine| Primitive::Glyphs {
            run: GlyphRun {
                font: Arc::from(Vec::<u8>::new()),
                face: 0,
                size: 10.0,
                glyphs: Arc::from(vec![
                    PlacedGlyph {
                        id: 0,
                        x: 0.0,
                        y: 0.0,
                    },
                    PlacedGlyph {
                        id: 0,
                        x: 50.0,
                        y: 0.0,
                    },
                ]),
            },
            transform: at,
            paint: solid(),
        };
        assert!(hits(&run(Affine::IDENTITY), band));
        assert!(!hits(&run(Affine::translate((300.0, 0.0))), band));

        // The stack stays whole: a clip carries no ink of its own, and a
        // `PopClip` without its `PushClip` would close some other clip.
        let stack = [
            Primitive::PushClip {
                path: rect_path(kurbo::Rect::new(0.0, 0.0, 10.0, 10.0)),
                transform: Affine::IDENTITY,
                fill_rule: FillRule::NonZero,
            },
            Primitive::PopClip,
            Primitive::PushLayer { alpha: 0.5 },
            Primitive::PopLayer,
        ];
        for primitive in stack {
            assert!(
                hits(&primitive, band),
                "the stack stays whole: {primitive:?}"
            );
        }
    }

    /// A path of `curves` cubics, each spanning `reach` surface units, as a
    /// producer that draws a coastline or a flattened export writes it.
    fn wave(curves: usize, reach: f64) -> Primitive {
        let mut path = kurbo::BezPath::new();
        path.move_to((0.0, 0.0));
        for step in 0..curves {
            let x = step as f64 * reach / 4.0;
            path.curve_to(
                (x, reach),
                (x + reach / 4.0, -reach),
                (x + reach / 2.0, 0.0),
            );
        }
        Primitive::Path {
            path,
            transform: Affine::IDENTITY,
            fill: Some(solid()),
            fill_rule: FillRule::NonZero,
            stroke: None,
        }
    }

    /// A run of six glyphs, `size` units an em, in the face of `bytes`.
    fn run_of(bytes: &[u8], glyphs: usize, size: f32) -> Primitive {
        Primitive::Glyphs {
            run: GlyphRun {
                font: Arc::from(bytes.to_vec()),
                face: 0,
                size,
                glyphs: Arc::from(
                    (0..glyphs)
                        .map(|step| crate::scene::PlacedGlyph {
                            id: 36 + step as u32,
                            x: step as f32 * size,
                            y: size,
                        })
                        .collect::<Vec<_>>(),
                ),
            },
            transform: Affine::IDENTITY,
            paint: solid(),
        }
    }

    /// A face that does not resolve is charged the bound rather than nothing, because
    /// the count must never under-report: an unreadable face is charged
    /// [`CURVES_PER_GLYPH`] curves a glyph, which is what the run would cost if `vello`
    /// drew `.notdef` for every one of them.
    #[test]
    fn a_glyph_run_counts_its_face_or_the_bound() {
        let mut unknown = Work::default();
        count(
            &mut unknown,
            &run_of(b"not a font", 6, 18.0),
            &mut Faces::default(),
        );
        assert_eq!(
            unknown.curve_count,
            6.0 * CURVES_PER_GLYPH,
            "a face the pass cannot read is counted at the bound"
        );
        assert!(
            unknown.lines_at(1.0) >= LINES_PER_CURVE * 6.0 * CURVES_PER_GLYPH,
            "and never below the lines a curve the flattener writes"
        );

        // A one-glyph run of the same face costs a sixth, so the count follows
        // the run and not the primitive.
        let mut one = Work::default();
        count(
            &mut one,
            &run_of(b"not a font", 1, 18.0),
            &mut Faces::default(),
        );
        assert!(
            (one.curve_count - CURVES_PER_GLYPH).abs() < 1e-9,
            "one glyph is one bound: {}",
            one.curve_count
        );
    }

    /// Many faces draw half their capitals as straight segments, and a count that
    /// folded them into the per-curve floor answered eight lines for a glyph the
    /// flattener writes eleven of: a band sized by that count can pass the budget and
    /// still starve the buffer the budget protects.
    #[test]
    fn a_straight_glyph_is_counted_as_its_lines() {
        use skrifa::outline::OutlinePen as _;

        let mut pen = CurvePen::default();
        pen.move_to(0.0, 0.0);
        for step in 0..11 {
            pen.line_to(step as f32, 1.0);
        }
        pen.close();
        assert_eq!(pen.outline.curves, 0.0, "a straight glyph carries no curve");
        assert_eq!(pen.outline.lines, 12.0, "eleven segments and their close");

        let mut work = Work::default();
        work.lines += pen.outline.lines;
        work.glyphs(pen.outline.curves, CUBIC_DEGREE * 4.0_f64.sqrt());
        assert_eq!(work.lines_at(1.0), 12.0, "and they cost their twelve lines");
        assert_eq!(
            work.lines_at(64.0),
            12.0,
            "the same twelve at any zoom, because a line needs no flattening"
        );
    }

    /// [`Work::glyphs`] is the guard [`Work::curve`] is for a path: a non-finite bound
    /// would otherwise add nothing and leave the band believing it paints no ink.
    #[test]
    fn a_glyph_run_of_no_stated_em_still_costs_its_curves() {
        let mut work = Work::default();
        work.glyphs(9.0, f64::NAN);
        assert_eq!(work.curves, 0.0);
        assert_eq!(work.curve_count, 0.0);
        assert_eq!(work.lines, 9.0, "one line a curve");
        assert!(work.lines_at(1.0) > 0.0);
    }

    /// The count is the flattener's and not a constant per glyph: a shrunk run costs
    /// no less than the floor a curve is counted at.
    #[test]
    fn a_glyph_run_grows_with_its_em() {
        let at = |size: f32| {
            let mut work = Work::default();
            count(
                &mut work,
                &run_of(b"not a font", 6, size),
                &mut Faces::default(),
            );
            work.lines_at(1.0)
        };

        assert!(
            at(64.0) > at(18.0) * 1.5,
            "a big run flattens to more lines: {} against {}",
            at(64.0),
            at(18.0)
        );
        assert!(
            at(2.0) >= LINES_PER_CURVE * 6.0 * CURVES_PER_GLYPH,
            "a tiny run still pays the six hundred lines its curves carry: {}",
            at(2.0)
        );
    }

    /// A flatten pass divides a curve by the device tolerance and a line needs no
    /// division at all.
    #[test]
    fn a_curve_costs_more_as_the_window_zooms() {
        let mut straight = Work::default();
        count(
            &mut straight,
            &Primitive::Path {
                path: rect_path(kurbo::Rect::new(0.0, 0.0, 10.0, 10.0)),
                transform: Affine::IDENTITY,
                fill: Some(solid()),
                fill_rule: FillRule::NonZero,
                stroke: None,
            },
            &mut Faces::default(),
        );
        let mut curved = Work::default();
        count(&mut curved, &wave(100, 400.0), &mut Faces::default());

        assert_eq!(
            straight.lines_at(1.0),
            straight.lines_at(64.0),
            "four sides flatten the same at any zoom"
        );
        assert!(
            curved.lines_at(64.0) > curved.lines_at(1.0) * 2.0,
            "a hundred curves of a deep zoom cost more than twice the lines"
        );
    }

    /// `vello` answers *nothing* on a frame past its lines buffer and reports nothing
    /// at all, so the caller must be told. What `LINE_BUDGET` is worth against the real
    /// buffer is a measurement no test here can assert.
    #[test]
    fn a_heavy_band_is_refused() {
        let mut light = Work::default();
        count(&mut light, &wave(4, 10.0), &mut Faces::default());
        let mut heavy = Work::default();
        // Two thousand curves across a page, the shape a flattened export hands
        // over: a band keeps it whole, and the flatten pass divides it whole.
        count(&mut heavy, &wave(2000, 400.0), &mut Faces::default());

        for scale in [1.0, 4.0, 16.0] {
            assert!(
                !light.too_heavy(scale),
                "a handful of small curves paints at {scale}x"
            );
            assert!(
                !heavy.too_heavy(scale),
                "the page-spanning path still fits at {scale}x"
            );
        }
        assert!(
            heavy.too_heavy(256.0),
            "a deep zoom of that path cannot fit the renderer"
        );
    }

    /// The clip walks and flattens the path on the frame thread, so it is paid only
    /// where the primitive alone is more than a band can hold: eight times the fit is a
    /// frame the renderer holds whole, and four hundred times is past
    /// [`PRIMITIVE_BUDGET`].
    #[test]
    fn a_page_is_clipped_only_past_the_budget() {
        let mut page = Work::default();
        // The waves of the display pass's heavy page: a sixty-unit swing over a
        // fifteen-unit step, twenty thousand of them across the plane.
        count(&mut page, &wave(20_000, 60.0), &mut Faces::default());

        assert!(
            page.lines_at(8.0) < PRIMITIVE_BUDGET,
            "eight times the fit is handed over whole: {} lines",
            page.lines_at(8.0)
        );
        assert!(
            page.lines_at(400.0) > PRIMITIVE_BUDGET,
            "four hundred times is past it: {} lines",
            page.lines_at(400.0)
        );
    }

    /// A flat curve needs fewer lines as it shrinks, until the count stops at the
    /// pieces `vello` fits it with: the sweep in `docs/measurements/display-budget.md`
    /// measured six lines a curve for a wave of eight units at a quarter of the fit
    /// scale, and six again at a sixteenth.
    #[test]
    fn a_small_curve_is_counted_at_the_floor() {
        let mut small = Work::default();
        count(&mut small, &wave(20_000, 8.0), &mut Faces::default());

        assert!(
            small.lines_at(0.25) >= 6.0 * 20_000.0,
            "a quarter of the fit counts the six lines a curve the sweep measured: {}",
            small.lines_at(0.25)
        );
        assert!(
            small.lines_at(0.015_625) >= 6.0 * 20_000.0,
            "and four more shrinks do not count less: {}",
            small.lines_at(0.015_625)
        );
    }

    /// What `list` asks `vello` to flatten for `band`, walked from scratch: the oracle
    /// the kept counts are checked against.
    fn walked(list: &[Primitive], band: kurbo::Rect) -> Work {
        let mut work = Work::default();
        let mut faces = Faces::default();
        for primitive in list.iter().filter(|p| reaches(bounds_of(p), band)) {
            count(&mut work, primitive, &mut faces);
        }
        work
    }

    /// A view that takes another picture over forgets the encode it asked a worker for,
    /// and the answer that worker writes anyway belongs to the file before it, so it is
    /// dropped instead of installed.
    #[test]
    fn an_encode_answers_only_the_ask_it_was_made_for() {
        let mut encoder = Encoder::blank();
        let ask = |x: f64| Ask {
            list: Arc::from(vec![Primitive::Rect {
                rect: kurbo::Rect::new(x, 10.0, x + 20.0, 30.0),
                paint: solid(),
            }]),
            plane: (100.0, 100.0),
            band: kurbo::Rect::new(0.0, 0.0, 100.0, 100.0),
            scale: 1.0,
            holds: false,
            list_box: None,
        };
        let asked = ask(0.0);
        let prepared = asked
            .clone()
            .prepare(&mut encoder)
            .expect("the list encodes");
        assert!(prepared.answers(&asked), "an encode answers its own ask");
        assert!(
            !prepared.answers(&ask(0.0)),
            "another list is another ask, however alike the primitives read"
        );
    }

    /// A page of a book: a wave of curves inside its own slot of the plane.
    fn page(slot: usize, curves: usize) -> Primitive {
        let mut primitive = wave(curves, 40.0);
        if let Primitive::Path { transform, .. } = &mut primitive {
            *transform = Affine::translate((0.0, f64::from(slot as u32) * 200.0));
        }
        primitive
    }

    /// The substitution is exact: the curve lies in the hull of its control points, so
    /// a hull the box misses cannot reach it.
    #[test]
    fn a_curve_the_box_misses_becomes_its_chord() {
        let mut path = kurbo::BezPath::new();
        path.move_to((0.0, 0.0));
        path.curve_to((1.0, 10.0), (9.0, 10.0), (10.0, 0.0));
        // A box that holds the curve, and one a thousand units away from it.
        let near = kurbo::Rect::new(-1.0, -1.0, 11.0, 11.0);
        let far = kurbo::Rect::new(1000.0, 1000.0, 1001.0, 1001.0);

        let flattened = edges(&path, near, 0.01);
        assert!(
            flattened
                .elements()
                .iter()
                .all(|element| !matches!(element, PathEl::CurveTo(..))),
            "a curve the box reaches is flattened"
        );
        assert!(
            flattened.elements().len() > 4,
            "a flattened curve is a run of lines, not one of them"
        );

        let chaffed = edges(&path, far, 0.01);
        let elements: Vec<PathEl> = chaffed.elements().to_vec();
        assert_eq!(
            elements,
            vec![
                PathEl::MoveTo((0.0, 0.0).into()),
                PathEl::LineTo((10.0, 0.0).into())
            ],
            "a curve the box misses is the chord between its ends"
        );
    }

    /// The clip keeps the part of a polygon the band holds, and the whole of a
    /// polygon the band holds.
    #[test]
    fn a_polygon_is_kept_to_the_band() {
        let band = kurbo::Rect::new(0.0, 0.0, 100.0, 100.0);
        let inside = rect_path(kurbo::Rect::new(25.0, 25.0, 75.0, 75.0));
        let kept = clip_polygons(&inside, band);
        assert_eq!(
            kept.elements().len(),
            5,
            "a polygon inside the band is four sides and a close: {kept:?}"
        );
        for element in kept.elements() {
            let (PathEl::MoveTo(point) | PathEl::LineTo(point)) = *element else {
                continue;
            };
            assert!(
                band.contains(point),
                "every vertex of a kept polygon is inside the band: {point:?}"
            );
        }

        // A square that straddles the right side is cut to the band, and the cut
        // keeps its area.
        let straddling = rect_path(kurbo::Rect::new(50.0, 25.0, 150.0, 75.0));
        let kept = clip_polygons(&straddling, band);
        assert!(
            (area(&kept) - 2500.0).abs() < 1e-9,
            "the clip keeps the half of the square the band holds: {}",
            area(&kept)
        );
    }

    /// A hole stays a hole: a subpath the band misses is dropped, and the order of the
    /// vertices never reverses.
    #[test]
    fn a_clipped_hole_survives_the_clip() {
        let band = kurbo::Rect::new(0.0, 0.0, 100.0, 100.0);
        let mut path = rect_path(kurbo::Rect::new(10.0, 10.0, 90.0, 90.0));
        // A hole of the opposite turn, and a subpath the band never reaches.
        path.extend(
            rect_path(kurbo::Rect::new(30.0, 30.0, 50.0, 50.0))
                .elements()
                .iter()
                .rev()
                .copied(),
        );
        path.extend(
            rect_path(kurbo::Rect::new(300.0, 300.0, 400.0, 400.0))
                .elements()
                .iter()
                .copied(),
        );

        let kept = clip_polygons(&path, band);
        let mut turns: Vec<f64> = Vec::new();
        let mut polygon: Vec<kurbo::Point> = Vec::new();
        for element in kept.elements() {
            match *element {
                PathEl::MoveTo(point) => {
                    if polygon.len() > 2 {
                        turns.push(turn(&polygon));
                    }
                    polygon.clear();
                    polygon.push(point);
                }
                PathEl::LineTo(point) => polygon.push(point),
                PathEl::ClosePath => {
                    turns.push(turn(&polygon));
                    polygon.clear();
                }
                PathEl::QuadTo(..) | PathEl::CurveTo(..) => {}
            }
        }
        assert_eq!(turns.len(), 2, "the outer shape and its hole survive");
        assert!(
            turns[0].signum() != turns[1].signum(),
            "the hole still turns against its shape: {turns:?}"
        );
    }

    /// A book lists the pages a box reaches, so a window inside the box is a picture
    /// the list carries and a window outside it is ink the list never had: a band built
    /// from a list that does not answer it is a picture with holes in it.
    #[test]
    fn a_list_answers_its_own_box() {
        let whole = kurbo::Rect::new(0.0, 0.0, 100.0, 200.0);
        let box_ = region::crop(0.0, 50.0, 100.0, 100.0);
        // A list of the whole plane holds every box.
        assert!(list_holds(None, whole));
        // A box holds what it reaches, and the window has to be inside it, down
        // to the last unit: a spread one unit past the box is a page the list
        // never carried.
        assert!(list_holds(
            Some(box_),
            kurbo::Rect::new(0.0, 50.0, 100.0, 150.0)
        ));
        assert!(list_holds(
            Some(box_),
            kurbo::Rect::new(10.0, 60.0, 90.0, 140.0)
        ));
        assert!(!list_holds(
            Some(box_),
            kurbo::Rect::new(0.0, 49.0, 100.0, 150.0)
        ));
        assert!(!list_holds(
            Some(box_),
            kurbo::Rect::new(0.0, 50.0, 100.0, 151.0)
        ));
        // A frame that maps onto no box keeps everything, the way `band_of` does.
        assert!(list_holds(
            Some(box_),
            kurbo::Rect::new(f64::NEG_INFINITY, 0.0, f64::INFINITY, 1.0)
        ));
    }

    /// The band is encoded again when a zoom doubles the scale it was flattened for,
    /// and not before.
    #[test]
    fn a_flattened_band_is_encoded_again_past_the_ladder() {
        let base = |clip_scale| Base {
            list: Arc::from(Vec::<Primitive>::new()),
            plane: (400.0, 8000.0),
            band: kurbo::Rect::new(0.0, 0.0, 100.0, 75.0),
            list_box: None,
            work: Work::default(),
            clip_scale,
        };
        let flattened = base(Some(4.0));
        assert!(
            flattened.holds_scale(4.0),
            "a band is sharp at its own scale"
        );
        assert!(
            flattened.holds_scale(4.0 * LADDER),
            "and at the top of the ladder its deviation allows"
        );
        assert!(
            !flattened.holds_scale(4.0 * LADDER * 1.01),
            "past it the facets show and the band is encoded again"
        );
        assert!(
            base(None).holds_scale(4096.0),
            "a band that clipped nothing keeps every frame"
        );
    }

    /// The signed area of a closed path, in square surface units.
    fn area(path: &kurbo::BezPath) -> f64 {
        kurbo::Shape::area(path)
    }

    /// The signed area of a polygon, whose turn names the winding of a subpath.
    fn turn(points: &[kurbo::Point]) -> f64 {
        let mut path = kurbo::BezPath::new();
        path.move_to(points[0]);
        for point in &points[1..] {
            path.line_to(*point);
        }
        path.close_path();
        area(&path)
    }

    /// The kept counts answer what a walk of the same band answers, for every band a
    /// glide and a zoom ask for: the cache is the whole of the spread step's cost, and
    /// a book's page is one path of a hundred thousand curves.
    #[test]
    fn a_kept_count_answers_what_a_walk_of_the_band_does() {
        let list: Arc<[Primitive]> = Arc::from(vec![page(0, 400), page(1, 400), page(2, 400)]);
        let mut counts = Counts::new(&list);
        let bands = [
            kurbo::Rect::new(-400.0, -300.0, 400.0, 300.0),
            // A band of the second page alone.
            kurbo::Rect::new(-400.0, 100.0, 400.0, 300.0),
            // A band that reaches every page.
            kurbo::Rect::new(-400.0, -300.0, 400.0, 900.0),
            // A band that reaches nothing.
            kurbo::Rect::new(-4000.0, -4000.0, -3000.0, -3000.0),
            // The first band again, which the counts now answer from memory.
            kurbo::Rect::new(-400.0, -300.0, 400.0, 300.0),
        ];
        for band in bands {
            let (kept, work) = counts.survey(band);
            // A tolerance and not an equality: the kept counts add a primitive's
            // total, and the walk adds its curves one by one, so the two sums
            // differ in the last bits.
            let (kept_lines, walked_lines) =
                (work.lines_at(1.0), walked(&list, band).lines_at(1.0));
            assert!(
                (kept_lines - walked_lines).abs() <= walked_lines * 1e-9,
                "the kept count of {band:?} is the count a walk answers: {kept_lines} against \
                 {walked_lines}"
            );
            assert!(
                kept.iter()
                    .all(|&(index, _)| reaches(bounds_of(&list[index]), band)),
                "a kept primitive is one the band reaches, at {band:?}"
            );
            assert!(
                (0..list.len()).all(|index| {
                    kept.iter().any(|&(kept, _)| kept == index)
                        == reaches(bounds_of(&list[index]), band)
                }),
                "every primitive the band reaches is kept, at {band:?}"
            );
        }
        assert_eq!(
            counts.counted(),
            list.len(),
            "each primitive is counted once and kept"
        );
        assert_eq!(
            counts.measured(),
            list.len(),
            "every box of the list is measured once"
        );
    }

    /// The frame that opens a book spends its walk on the ink it shows.
    #[test]
    fn a_band_counts_only_the_ink_it_reaches() {
        let list: Arc<[Primitive]> = Arc::from(vec![page(0, 400), page(1, 400), page(2, 400)]);
        let mut counts = Counts::new(&list);
        let first_page = kurbo::Rect::new(-400.0, -100.0, 400.0, 100.0);
        let (kept, _) = counts.survey(first_page);
        assert_eq!(
            kept.iter().map(|&(index, _)| index).collect::<Vec<_>>(),
            vec![0],
            "the band keeps the page it shows"
        );
        assert_eq!(counts.counted(), 1, "and counts that page alone");
        assert_eq!(counts.measured(), 3, "while it measured every box it asks");
    }

    /// Another list starts from nothing: the counts of one list say nothing about
    /// another.
    #[test]
    fn a_survey_counts_each_primitive_once() {
        let list: Arc<[Primitive]> = Arc::from(vec![page(0, 40)]);
        let mut counts = Counts::new(&list);
        let band = kurbo::Rect::new(-400.0, -300.0, 400.0, 300.0);
        assert_eq!(counts.counted(), 0, "a fresh list carries no count");
        let (_, first) = counts.survey(band);
        assert_eq!(
            counts.counted(),
            1,
            "the band counted the primitive it kept"
        );
        let (_, again) = counts.survey(band);
        assert_eq!(
            first.lines_at(1.0),
            again.lines_at(1.0),
            "a second survey answers the work the first did"
        );
        assert_eq!(
            counts.counted(),
            1,
            "the second survey counted no path a second time"
        );

        let other: Arc<[Primitive]> = Arc::from(vec![page(3, 40), page(4, 40)]);
        assert!(
            !counts.holds(&other),
            "another list is another set of paths"
        );
        let fresh = Counts::new(&other);
        assert_eq!(fresh.counted(), 0, "another list starts uncounted");
    }

    /// A band it cannot state would drop primitives a working frame shows.
    #[test]
    fn a_frame_with_no_window_keeps_everything() {
        let hull = window_hull(
            to_window(&frame((400.0, 800.0), (800.0, 600.0), (0.0, 0.0), 0.0)),
            (800, 600),
        );
        let band = band_of(hull, BAND_MARGIN);
        let far = Primitive::Rect {
            rect: kurbo::Rect::new(1e6, 1e6, 2e6, 2e6),
            paint: solid(),
        };
        assert!(
            hits(&far, band),
            "a band that is not finite holds everything"
        );
    }

    /// A paint of `size` pixels made by the frame `to_window` maps `plane` onto.
    fn drawn(size: (u32, u32), plane: (f32, f32), to_window: Affine) -> Drawn {
        Drawn {
            list: std::sync::Arc::from(Vec::new()),
            to_window,
            plane,
            size,
        }
    }

    /// A frame that fits a plane of `img` into a window of `win`, unturned and
    /// unpanned.
    fn fit(win: (f32, f32), img: (f32, f32)) -> Affine {
        to_window(&region::Frame {
            img: dim::SurfaceSize::new(img.0, img.1),
            win: dim::WindowSize::new(win.0, win.1),
            pan: dim::WindowVector::new(0.0, 0.0),
            scale: region::Scale::uniform((win.0 / img.0).min(win.1 / img.1)),
            angle: 0.0,
        })
    }

    /// The four corners of a window, in the order [`Quad::rect`] names them.
    fn window_corners(size: (u32, u32)) -> [kurbo::Point; 4] {
        let (w, h) = (f64::from(size.0), f64::from(size.1));
        [
            kurbo::Point::new(0.0, 0.0),
            kurbo::Point::new(w, 0.0),
            kurbo::Point::new(w, h),
            kurbo::Point::new(0.0, h),
        ]
    }

    /// The pass answers one rect and one angle, so this pins the reading of the
    /// similarity out of the affine: a sign, a corner order or a turn direction that
    /// disagreed would land a corner somewhere else.
    #[test]
    fn a_reused_paint_follows_the_mapping_of_the_two_windows() {
        let plane = (400.0, 300.0);
        let cases = [
            // The same window twice.
            ((800.0, 600.0), (800.0, 600.0), 0.0),
            // A window that grew on both axes.
            ((800.0, 600.0), (1200.0, 900.0), 0.0),
            // A turned one.
            ((800.0, 600.0), (800.0, 600.0), 90.0),
            // A grown and turned one.
            ((900.0, 700.0), (1400.0, 1000.0), 30.0),
            // A shrunk one.
            ((900.0, 700.0), (500.0, 900.0), -15.0),
        ];
        for (from, to, angle) in cases {
            let painted = fit(from, plane);
            let now = region::Frame {
                img: dim::SurfaceSize::new(plane.0, plane.1),
                win: dim::WindowSize::new(to.0, to.1),
                pan: dim::WindowVector::new(10.0, -20.0),
                scale: region::Scale::uniform((to.0 / plane.0).min(to.1 / plane.1)),
                angle,
            };
            let size = (from.0 as u32, from.1 as u32);
            let (src, quad) = paint_place(&drawn(size, plane, painted), &now);
            assert_eq!(
                src,
                dim::whole(from.0, from.1),
                "the paint fills its own texture"
            );
            let delta = to_window(&now) * painted.inverse();
            for (got, corner) in quad.p.into_iter().zip(window_corners(size)) {
                let want = delta * corner;
                assert!(
                    got.abs_diff_eq(Vec2::new(want.x as f32, want.y as f32), 0.01),
                    "a corner of {from:?} -> {to:?} at {angle} deg landed at {got:?} instead of \
                     ({:.2}, {:.2})",
                    want.x,
                    want.y
                );
            }
        }
    }

    /// A treemap takes its plane from the window, so the fit of each frame is 1:1 and
    /// the mapping between two windows is the identity: a paint placed by it would
    /// hold the map at its old pixel size in the middle of a window it no longer
    /// filled.
    #[test]
    fn a_paint_of_another_plane_fills_the_frame_that_plane_became() {
        let plane = (1280.0, 800.0);
        let old = frame(plane, plane, (0.0, 0.0), 1.0);
        let paint = drawn((1280, 800), plane, to_window(&old));
        let grown = frame((1300.0, 800.0), (1300.0, 800.0), (0.0, 0.0), 1.0);
        let (src, quad) = paint_place(&paint, &grown);
        assert_eq!(
            src,
            dim::whole(1280.0, 800.0),
            "the paint fills its own texture"
        );
        let want = Quad::rect(dim::whole(1300.0, 800.0));
        for (got, want) in quad.p.into_iter().zip(want.p) {
            assert!(
                got.abs_diff_eq(want, 0.01),
                "a corner landed at {got:?} instead of {want:?}"
            );
        }
        // A plane that did not move keeps the mapping of the two windows.
        let same = frame(plane, (640.0, 400.0), (0.0, 0.0), 0.5);
        let (_, shrunk) = paint_place(&paint, &same);
        let want = Quad::rect(dim::whole(640.0, 400.0));
        for (got, want) in shrunk.p.into_iter().zip(want.p) {
            assert!(
                got.abs_diff_eq(want, 0.01),
                "a halved window landed at {got:?} instead of {want:?}"
            );
        }
    }

    /// The stretch from the plane before to the plane now belongs inside the chain that
    /// maps a window pixel back through its own plane and onto the window again:
    /// scaling the texture by the plane's ratio on its own put the pan in twice.
    #[test]
    fn a_panned_map_keeps_its_pan_across_a_plane_that_moved() {
        let plane = (1280.0, 800.0);
        let pan = (50.0, 0.0);
        let old = frame(plane, plane, pan, 1.0);
        let paint = drawn((1280, 800), plane, to_window(&old));
        let grown = frame((1290.0, 800.0), (1290.0, 800.0), pan, 1.0);
        let (_, quad) = paint_place(&paint, &grown);
        // The texture holds the old window, so the plane's origin sits at its pixel
        // `pan.x` rather than at its corner.
        let (left, right) = (quad.p[0].x, quad.p[1].x);
        let x_at = |texture_x: f32| left + (right - left) * (texture_x / 1280.0);
        assert!(
            (x_at(50.0) - 50.0).abs() < 0.05,
            "the plane's origin keeps its pan and landed at {:.2}",
            x_at(50.0)
        );
        assert!(
            (right - 1290.0).abs() < 0.5,
            "the panned picture still reaches the window's far edge, and it landed at {right:.2}"
        );
    }

    #[test]
    fn a_doubled_window_stretches_the_fit_over_it() {
        let plane = (400.0, 300.0);
        let paint = drawn((800, 600), plane, fit((800.0, 600.0), plane));
        let (_, quad) = paint_place(&paint, &frame(plane, (1600.0, 1200.0), (0.0, 0.0), 4.0));
        let want = Quad::rect(dim::whole(1600.0, 1200.0));
        for (got, want) in quad.p.into_iter().zip(want.p) {
            assert!(
                got.abs_diff_eq(want, 0.01),
                "a corner landed at {got:?} instead of {want:?}"
            );
        }
    }
}
