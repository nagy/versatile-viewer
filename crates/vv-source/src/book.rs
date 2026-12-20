//! A document as a book: every spread, one below the next, in one surface
//! plane.
//!
//! A [`BookSurface`] wraps a multi-plane source (a PDF) and shows it the way a
//! book reads: a cover page alone in the right slot of the first spread, then
//! the pages in pairs, each spread stacked directly under the one before.
//! The whole book is a single [`Surface`] plane, so the loader, the fit, the
//! pan, the turn and the visible-region patch treat it as one tall picture.
//!
//! Every spread measures the widest and tallest page of the document, doubled
//! plus [`GUTTER`], so the pages of one spread line up in two columns down the
//! whole book.
//! A narrower page centers inside its slot, and a spread that holds one page
//! leaves the other slot transparent, so the window background shows through.
//!
//! The book keeps its own unit: **base units**, not points.
//! A document of a thousand pages stands far taller than one texture, and the
//! main thread never resizes a buffer, so the surface bakes a base scale
//! ([`BookSurface::units_per_point`]) that lands the whole book inside
//! [`MAX_TEXTURE_SIDE`] and [`MAX_RENDER_PIXELS`] at scale 1.0.
//! `bounds` answers in base units, so a scale-1.0 render matches it, and a
//! region patch at a settled zoom converts back to points and rasterizes only
//! the page parts the window shows.
//!
//! A listed book answers the pages a box reaches and never the whole plane
//! ([`BookSurface::display_box`]): the plane of a manual is every page of it, so
//! a list of the plane would be the document, while a list of the box a window
//! shows is a spread and the ink beside it.
//! The image view asks for the box its frame shows, so a hundred page manual
//! costs what a two page article costs.
//!
//! The grid never uses this wrapper: a cell shows page 0 and nothing else.
//!
//! [`BookSurface::spread_count`] and [`BookSurface::spread_box`] publish the
//! geometry the image view needs to step from one spread to the next, so the
//! step reads the book's own numbers instead of guessing them from the plane.
//!
//! The constants at the top of the file hold every book setting, so a
//! configuration system can lift them later without a code motion.

use std::sync::{Arc, Mutex};

use kurbo::Affine;

use crate::{
    DecodedImage, MAX_TEXTURE_SIDE,
    dim::{ImgH, ImgW},
    region,
    scene::Primitive,
    surface::{Crop, Size, Surface, SurfaceError, View},
};

/// The pages before the first pair.
///
/// Each one sits alone in its own spread, like a book cover.
/// Zero pairs every page, so page 0 shares the first spread with page 1.
pub const COVER_SLOTS: usize = 1;

/// Whether a cover page takes the right slot of its spread.
///
/// True for a left-to-right book, where the cover faces the window edge.
pub const COVER_ON_RIGHT: bool = true;

/// The gap between the two pages of one spread, in points.
///
/// The gap stays part of the book, so the pair reads as two pages and the
/// window background shows through.
pub const GUTTER: f32 = 0.5;

/// The gap between two spreads, in points, so the pages touch and the book
/// reads as one continuous sheet.
pub const ROW_GAP: f32 = 0.0;

/// The slots of one spread, left and right.
pub const SLOTS: usize = 2;

/// The most output pixels one render makes.
///
/// A page backend clamps a huge render on its own, and two pages that clamp
/// apart would disagree in size, so the book clamps first and paints every page
/// at the one scale that fits.
pub const MAX_RENDER_PIXELS: f32 = 64.0 * 1024.0 * 1024.0;

/// A placed page list keyed by the pages a box reached.
type BoxSceneEntry = (Box<[usize]>, Option<Arc<[Primitive]>>);

/// A multi-plane source shown as a column of book spreads.
///
/// See the [module documentation](self).
pub struct BookSurface {
    inner: Arc<dyn Surface>,
    /// The widest page of the document, which sizes one slot.
    slot: Size,
    /// The whole book in points: a column of spreads.
    canvas: Size,
    rows: usize,
    units_per_point: f32,
    /// The last box list placed, keyed by the pages the box reached.
    ///
    /// A page's placement depends only on its slot, so two boxes that reach the
    /// same pages answer the same list. Keeping it saves placing and deep-copying
    /// every primitive on the next pan or zoom ask.
    box_scene: Mutex<Option<BoxSceneEntry>>,
}

impl std::fmt::Debug for BookSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BookSurface")
            .field("pages", &self.inner.plane_count())
            .field("slot", &self.slot)
            .field("canvas", &self.canvas)
            .field("rows", &self.rows)
            .field("units_per_point", &self.units_per_point)
            .finish_non_exhaustive()
    }
}

impl BookSurface {
    /// Wrap `inner`, measure every page, and bake the base scale.
    ///
    /// A page that cannot measure keeps the others usable.
    ///
    /// # Errors
    ///
    /// The function errors when the source has no planes, when no plane
    /// measures, or when the measured canvas stays empty.
    pub fn new(inner: Arc<dyn Surface>) -> Result<BookSurface, SurfaceError> {
        let planes = inner.plane_count();
        if planes == 0 {
            return Err(SurfaceError::Plane(0));
        }
        let mut slot = Size { w: 0.0, h: 0.0 };
        let mut failure = None;
        for plane in 0..planes {
            match inner.bounds(plane) {
                Ok(size) => {
                    slot.w = slot.w.max(size.w);
                    slot.h = slot.h.max(size.h);
                }
                Err(err) => {
                    if failure.is_none() {
                        failure = Some(err);
                    }
                }
            }
        }
        if let Some(err) = failure
            && (slot.w <= 0.0 || slot.h <= 0.0)
        {
            return Err(err);
        }
        if !(slot.w > 0.0 && slot.h > 0.0) {
            return Err(SurfaceError::Unsupported("empty document".to_string()));
        }
        let rows = Self::spread_count(planes);
        let canvas = Size {
            w: slot.w * SLOTS as f32 + GUTTER * (SLOTS - 1) as f32,
            h: rows as f32 * slot.h + ROW_GAP * (rows - 1) as f32,
        };
        // The base scale keeps the whole-book render uploadable as one
        // texture, and under the render cap.
        let long = canvas.w.max(canvas.h);
        let units_per_point = 1.0_f32
            .min(MAX_TEXTURE_SIDE as f32 / long)
            .min((MAX_RENDER_PIXELS / (canvas.w * canvas.h)).sqrt());
        // A spread that stacks near the first page, or a book whose pages
        // measure other than they declare, reads as one bad number here: the
        // base scale a whole-book plane bakes, and the slot every page lands
        // in.
        tracing::debug!(
            pages = planes,
            spreads = rows,
            slot_w = slot.w,
            slot_h = slot.h,
            units_per_point,
            "book"
        );
        Ok(BookSurface {
            inner,
            slot,
            canvas,
            rows,
            units_per_point,
            box_scene: Mutex::new(None),
        })
    }

    /// The wrapped source, so a caller can ask what the book holds.
    #[must_use]
    pub fn inner(&self) -> &Arc<dyn Surface> {
        &self.inner
    }

    /// How many spreads `planes` pages make, with [`COVER_SLOTS`] alone first.
    #[must_use]
    pub fn spread_count(planes: usize) -> usize {
        let cover = COVER_SLOTS.min(planes);
        cover + (planes - cover).div_ceil(SLOTS)
    }

    /// How many spreads the book stacks.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Base units per point, so a scale-1.0 render of the whole book fits one
    /// texture.
    #[must_use]
    pub fn units_per_point(&self) -> f32 {
        self.units_per_point
    }

    /// The canvas of the book in points, before the base scale.
    #[must_use]
    pub fn canvas(&self) -> Size {
        self.canvas
    }

    /// The plane size: the canvas in base units.
    #[must_use]
    fn size(&self) -> Size {
        Size {
            w: self.canvas.w * self.units_per_point,
            h: self.canvas.h * self.units_per_point,
        }
    }

    /// The first spread, in base units: the cover page alone, in the right
    /// slot, which is the box a fresh open frames.
    #[must_use]
    pub fn first_spread(&self) -> Size {
        Size {
            w: (self.slot.w * SLOTS as f32 + GUTTER * (SLOTS - 1) as f32) * self.units_per_point,
            h: self.slot.h * self.units_per_point,
        }
    }

    /// The pages of spread `spread`, by slot (left, right).
    ///
    /// A slot holds `None` when the document has no page for it.
    ///
    /// # Errors
    ///
    /// The function errors when the spread index is out of range.
    fn pages(&self, spread: usize) -> Result<[Option<usize>; SLOTS], SurfaceError> {
        if spread >= self.rows {
            return Err(SurfaceError::Plane(spread));
        }
        let planes = self.inner.plane_count();
        let cover = COVER_SLOTS.min(planes);
        let mut pages = [None; SLOTS];
        if spread < cover {
            pages[usize::from(COVER_ON_RIGHT)] = Some(spread);
        } else {
            let left = cover + (spread - cover) * SLOTS;
            pages[0] = Some(left);
            pages[1] = (left + 1 < planes).then_some(left + 1);
        }
        Ok(pages)
    }

    /// The top-left corner of a page of `size` inside slot `side` of `row`, in
    /// points: the page centers in its slot.
    fn page_origin(&self, row: usize, side: usize, size: Size) -> (f32, f32) {
        let slot_x = side as f32 * (self.slot.w + GUTTER);
        let slot_y = row as f32 * (self.slot.h + ROW_GAP);
        (
            slot_x + (self.slot.w - size.w) / 2.0,
            slot_y + (self.slot.h - size.h) / 2.0,
        )
    }

    /// The slot page `page` fills, in base units, or `None` when the document
    /// holds no such page.
    ///
    /// The box is the one [`Self::paint`] draws the page in, so the caller that
    /// holds a page-sized picture can put it where the page will land.
    #[must_use]
    fn page_slot(&self, page: usize) -> Option<Crop> {
        if page >= self.inner.plane_count() {
            return None;
        }
        let cover = COVER_SLOTS.min(self.inner.plane_count());
        let (row, side) = if page < cover {
            (page, usize::from(COVER_ON_RIGHT))
        } else {
            let k = page - cover;
            (cover + k / SLOTS, k % SLOTS)
        };
        if row >= self.rows {
            return None;
        }
        let size = self.inner.bounds(page).ok()?;
        let (x, y) = self.page_origin(row, side, size);
        let upp = self.units_per_point;
        Some(region::crop(x * upp, y * upp, size.w * upp, size.h * upp))
    }

    /// Paint `region` (in base units) at `scale` output pixels per base unit.
    fn paint(&self, region: Crop, scale: f32) -> Result<DecodedImage, SurfaceError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SurfaceError::Scale(scale));
        }
        let rect = intersect(region, self.size().whole()).ok_or(SurfaceError::Buffer)?;
        // The request in points, and the output pixels per point, under the
        // render cap.
        let (x0, y0) = (
            rect.min_x() / self.units_per_point,
            rect.min_y() / self.units_per_point,
        );
        let (w, h) = (
            rect.width() / self.units_per_point,
            rect.height() / self.units_per_point,
        );
        let scale = (scale * self.units_per_point).min((MAX_RENDER_PIXELS / (w * h)).sqrt());
        let width = (w * scale).floor().max(1.0) as u32;
        let height = (h * scale).floor().max(1.0) as u32;
        // Transparent first: a slot with no page, and the gaps, show the window
        // background.
        let mut out = vec![0u8; width as usize * height as usize * 4];
        // Only the spreads the request touches cost a render.
        let row_h = self.slot.h + ROW_GAP;
        let first = (y0 / row_h).floor().max(0.0) as usize;
        let last = ((y0 + h) / row_h).ceil().max(0.0) as usize;
        for row in first..last.min(self.rows) {
            for (side, page) in self.pages(row)?.iter().enumerate() {
                let Some(page) = *page else {
                    continue;
                };
                let page_size = self.inner.bounds(page)?;
                let (origin_x, origin_y) = self.page_origin(row, side, page_size);
                let on_canvas = region::crop(origin_x, origin_y, page_size.w, page_size.h);
                let Some(hit) = intersect(on_canvas, region::crop(x0, y0, w, h)) else {
                    continue;
                };
                // The request in page points, moved to the page origin.
                let part = region::crop(
                    hit.min_x() - origin_x,
                    hit.min_y() - origin_y,
                    hit.width(),
                    hit.height(),
                );
                let image = self.inner.render(View::region(page, part, scale))?;
                let dx = ((hit.min_x() - x0) * scale).round().max(0.0) as u32;
                let dy = ((hit.min_y() - y0) * scale).round().max(0.0) as u32;
                blit(&mut out, width, height, &image, dx, dy);
            }
        }
        Ok(DecodedImage::from_exact(
            ImgW::new(width),
            ImgH::new(height),
            out,
        ))
    }
}

impl Surface for BookSurface {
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
        let region = self.bounds(plane)?.whole();
        self.paint(region, scale)
    }

    fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        // The region anchor: only the page parts the window asked for.
        if view.plane != 0 {
            return Err(SurfaceError::Plane(view.plane));
        }
        let region = view.region.unwrap_or_else(|| self.size().whole());
        self.paint(region, view.scale)
    }

    fn progressive(&self) -> Result<Option<Box<dyn crate::surface::ChunkSource>>, SurfaceError> {
        // The byte stream of the inner source holds pages, not the rendered
        // book, so a book has no progressive path.
        Ok(None)
    }

    fn previews(&self) -> bool {
        // Rasterizing every page takes a moment, so a cheap preview lands
        // before the full book.
        self.inner.previews()
    }

    fn can_refine(&self) -> bool {
        self.inner.can_refine()
    }

    fn display(&self, plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        // A book is one plane of every page, so a list of the plane is the whole
        // document: a reader that answers lists asks for the box its window shows
        // instead (see [`Self::display_box`]).
        Ok(None)
    }

    fn lists_a_box(&self) -> bool {
        true
    }

    /// The pages whose slots `part` reaches, placed in those slots.
    ///
    /// A page outside `part` is a page no window this list is asked for can
    /// show, so leaving it out is what keeps a five hundred page manual as cheap
    /// as a two page article.
    /// A page inside `part` that answers no list still keeps the book a raster
    /// for this part, because a list that dropped it would show a hole the raster
    /// would have filled.
    fn display_box(
        &self,
        plane: usize,
        part: Crop,
    ) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        let row_h = (self.slot.h + ROW_GAP) * self.units_per_point;
        let first = ((part.min_y() / row_h).floor().max(0.0) as usize).min(self.rows);
        let last = ((part.max_y() / row_h).ceil().max(0.0) as usize).min(self.rows);
        let mut reached = Vec::new();
        for row in first..last {
            for page in self.pages(row)?.into_iter().flatten() {
                let Some(slot) = self.page_slot(page) else {
                    return Ok(None);
                };
                if slot.intersects(&part) {
                    reached.push((page, slot));
                }
            }
        }
        let pages: Box<[usize]> = reached.iter().map(|(page, _)| *page).collect();
        if let Ok(held) = self.box_scene.lock()
            && let Some((built, list)) = held.as_ref()
            && built.as_ref() == pages.as_ref()
        {
            return Ok(list.clone());
        }
        let mut out = Vec::new();
        for (page, slot) in reached {
            let Some(list) = self.inner.display(page)? else {
                // One page that a list cannot express keeps the whole book on
                // the raster path, because a list without it is not the book.
                if let Ok(mut held) = self.box_scene.lock() {
                    *held = Some((pages, None));
                }
                return Ok(None);
            };
            // A page's list is in points and its slot in base units, so the
            // placement converts the page's own units first and then moves it.
            // Scaling the slot as well would shrink every page's offset by
            // `units_per_point` and stack the pages on top of each other.
            let at = Affine::translate((f64::from(slot.min_x()), f64::from(slot.min_y())))
                * Affine::scale(f64::from(self.units_per_point));
            out.extend(list.iter().map(|primitive| primitive.placed(at)));
        }
        let list = Some(Arc::from(out));
        if let Ok(mut held) = self.box_scene.lock() {
            *held = Some((pages, list.clone()));
        }
        Ok(list)
    }

    fn open_box(&self, plane: usize) -> Option<Size> {
        // The reader starts on the cover spread, not on the whole book.
        (plane == 0).then(|| self.first_spread())
    }

    fn spread_count(&self) -> usize {
        self.rows
    }

    fn spread_box(&self, spread: usize) -> Option<Crop> {
        if spread >= self.rows {
            return None;
        }
        // Every spread spans the whole canvas and stands one page tall, so a
        // step from one to the next moves the pan by one row.
        Some(region::crop(
            0.0,
            spread as f32 * (self.slot.h + ROW_GAP) * self.units_per_point,
            self.canvas.w * self.units_per_point,
            self.slot.h * self.units_per_point,
        ))
    }

    fn page_box(&self, page: usize) -> Option<Crop> {
        self.page_slot(page)
    }
}

fn intersect(a: Crop, b: Crop) -> Option<Crop> {
    let x = a.min_x().max(b.min_x());
    let y = a.min_y().max(b.min_y());
    let right = (a.min_x() + a.width()).min(b.min_x() + b.width());
    let bottom = (a.min_y() + a.height()).min(b.min_y() + b.height());
    (right > x && bottom > y).then_some(region::crop(x, y, right - x, bottom - y))
}

/// Copy `src` into the `dw` x `dh` buffer at (`dx`, `dy`), clipped to it.
///
/// The pages of a book never overlap, so the copy overwrites instead of
/// blending.
fn blit(dst: &mut [u8], dw: u32, dh: u32, src: &DecodedImage, dx: u32, dy: u32) {
    let (sw, sh) = (src.width().raw(), src.height().raw());
    if dx >= dw || dy >= dh {
        return;
    }
    let w = sw.min(dw - dx);
    let h = sh.min(dh - dy);
    let row = w as usize * 4;
    for line in 0..h {
        let from = (line * sw) as usize * 4;
        let to = (((dy + line) * dw + dx) as usize) * 4;
        dst[to..to + row].copy_from_slice(&src.as_rgba()[from..from + row]);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // the asserted values are exact book arithmetic
mod tests {
    use super::*;

    /// A document of solid pages, so a test can name a page by its pixels.
    struct Pages(Vec<(f32, f32)>);

    impl Surface for Pages {
        fn plane_count(&self) -> usize {
            self.0.len()
        }

        fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
            let (w, h) = *self.0.get(plane).ok_or(SurfaceError::Plane(plane))?;
            Ok(Size { w, h })
        }

        fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
            let size = self.bounds(plane)?;
            let width = (size.w * scale).round().max(1.0) as u32;
            let height = (size.h * scale).round().max(1.0) as u32;
            let red = ((10 * (plane + 1)) % 256) as u8;
            let mut data = vec![0u8; width as usize * height as usize * 4];
            for px in data.as_chunks_mut::<4>().0 {
                px.copy_from_slice(&[red, 0, 0, 255]);
            }
            Ok(DecodedImage::from_exact(
                ImgW::new(width),
                ImgH::new(height),
                data,
            ))
        }

        fn progressive(
            &self,
        ) -> Result<Option<Box<dyn crate::surface::ChunkSource>>, SurfaceError> {
            Ok(None)
        }
    }

    fn book(pages: Vec<(f32, f32)>) -> BookSurface {
        BookSurface::new(Arc::new(Pages(pages))).expect("a book")
    }

    /// The RGBA pixel at (`x`, `y`) of a render.
    fn pixel(img: &DecodedImage, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * img.width().raw() + x) as usize) * 4;
        img.as_rgba()[i..i + 4].try_into().expect("four channels")
    }

    #[test]
    fn a_cover_page_takes_a_spread_of_its_own() {
        // One cover page, then pairs: 0 | 1,2 | 3,4.
        assert_eq!(BookSurface::spread_count(0), 0);
        assert_eq!(BookSurface::spread_count(1), 1);
        assert_eq!(BookSurface::spread_count(2), 2);
        assert_eq!(BookSurface::spread_count(3), 2);
        assert_eq!(BookSurface::spread_count(4), 3);
        assert_eq!(BookSurface::spread_count(5), 3);
        assert_eq!(BookSurface::spread_count(6), 4);
    }

    #[test]
    fn a_small_book_keeps_point_size_and_stacks_every_spread() {
        let b = book(vec![(100.0, 200.0), (120.0, 180.0)]);
        assert_eq!(b.units_per_point(), 1.0);
        assert_eq!(b.rows(), 2);
        assert_eq!(
            b.bounds(0).unwrap(),
            Size {
                w: 120.0 * SLOTS as f32 + GUTTER,
                h: 400.0
            }
        );
        assert_eq!(b.bounds(1).unwrap_err().to_string(), "plane out of range");
        assert_eq!(b.plane_count(), 1);
    }

    #[test]
    fn the_cover_sits_in_the_right_slot_of_the_first_row() {
        let b = book(vec![(100.0, 200.0), (100.0, 200.0), (100.0, 200.0)]);
        let img = b.render_whole(0, 1.0).unwrap();
        assert_eq!(
            (img.width().raw(), img.height().raw()),
            ((100.0 * SLOTS as f32 + GUTTER) as u32, 400)
        );
        // Row 0: the left slot stays transparent, the cover paints.
        assert_eq!(pixel(&img, 10, 100), [0, 0, 0, 0]);
        assert_eq!(pixel(&img, 110, 100), [10, 0, 0, 255]);
        assert_eq!(pixel(&img, 100, 100), [0, 0, 0, 0]);
        assert_eq!(pixel(&img, 10, 300), [20, 0, 0, 255]);
        assert_eq!(pixel(&img, 110, 300), [30, 0, 0, 255]);
    }

    #[test]
    fn a_region_takes_pixels_from_both_pages_and_both_rows() {
        let b = book(vec![
            (100.0, 200.0),
            (100.0, 200.0),
            (100.0, 200.0),
            (100.0, 200.0),
        ]);
        // Row 1 holds pages 1 and 2: a window across the seam sees both.
        let seam = region::crop(90.0, 200.0, 30.0, 200.0);
        let img = b.render(View::region(0, seam, 1.0)).unwrap();
        assert_eq!((img.width().raw(), img.height().raw()), (30, 200));
        assert_eq!(pixel(&img, 0, 100), [20, 0, 0, 255]);
        assert_eq!(pixel(&img, 29, 100), [30, 0, 0, 255]);
        let down = region::crop(150.0, 380.0, 50.0, 20.0);
        let img = b.render(View::region(0, down, 1.0)).unwrap();
        assert_eq!(pixel(&img, 10, 10), [30, 0, 0, 255]);
    }

    #[test]
    fn a_region_past_the_canvas_clips_instead_of_failing() {
        let b = book(vec![(100.0, 200.0), (100.0, 200.0)]);
        let region = region::crop(-10.0, -10.0, 50.0, 50.0);
        let img = b.render(View::region(0, region, 1.0)).unwrap();
        assert_eq!((img.width().raw(), img.height().raw()), (40, 40));
        let far = region::crop(1000.0, 1000.0, 10.0, 10.0);
        assert!(b.render(View::region(0, far, 1.0)).is_err());
    }

    #[test]
    fn a_long_book_bakes_a_base_scale_that_fits_one_texture() {
        // 40 pages of a letter page make a book taller than any texture.
        let b = book(vec![(612.0, 792.0); 40]);
        assert!(b.units_per_point() < 1.0, "base {}", b.units_per_point());
        assert_eq!(b.rows(), 21);
        assert_eq!(b.bounds(0).unwrap().h, 792.0 * 21.0 * b.units_per_point());
        let img = b.render_whole(0, 1.0).unwrap();
        assert_eq!(img.height().raw(), MAX_TEXTURE_SIDE);
        assert!(img.width().raw() < img.height().raw());
        // The patch converts back to points, so the backend rasterizes 100 x 100
        // points of text.
        let region = region::crop(
            0.0,
            0.0,
            100.0 * b.units_per_point(),
            100.0 * b.units_per_point(),
        );
        let patch = b.render(View::region(0, region, 4.0)).unwrap();
        assert_eq!(
            patch.width().raw(),
            (100.0 * b.units_per_point() * 4.0).floor().max(1.0) as u32
        );
    }

    #[test]
    fn a_huge_scale_clamps_to_the_render_cap() {
        let b = book(vec![(100.0, 200.0), (100.0, 200.0)]);
        let img = b.render_whole(0, 1000.0).unwrap();
        let pixels = u64::from(img.width().raw()) * u64::from(img.height().raw());
        assert!(
            pixels <= MAX_RENDER_PIXELS as u64,
            "pixels {pixels} past the cap"
        );
    }

    #[test]
    fn a_page_names_the_slot_it_fills() {
        // Page 0 is the cover; pages 1 and 2 share row 1, and page 3 sits alone
        // in the left slot of row 2.
        let b = book(vec![(100.0, 200.0); 4]);
        let cover = b.page_box(0).unwrap();
        assert_eq!(
            cover,
            region::crop(100.0 + GUTTER, 0.0, 100.0, 200.0),
            "the cover takes the right slot"
        );
        assert_eq!(
            b.page_box(1).unwrap(),
            region::crop(0.0, 200.0, 100.0, 200.0)
        );
        assert_eq!(
            b.page_box(2).unwrap(),
            region::crop(100.0 + GUTTER, 200.0, 100.0, 200.0)
        );
        assert_eq!(
            b.page_box(3).unwrap(),
            region::crop(0.0, 400.0, 100.0, 200.0)
        );
        assert!(b.page_box(4).is_none(), "a page the document does not hold");
    }

    #[test]
    fn a_narrow_page_centers_in_its_slot() {
        // Every slot measures the widest page, so page 0 leaves an even border
        // inside the right slot, and its own size stays whole.
        let b = book(vec![(50.0, 200.0), (100.0, 200.0)]);
        assert_eq!(
            b.page_box(0).unwrap(),
            region::crop(100.0 + GUTTER + 25.0, 0.0, 50.0, 200.0)
        );
    }

    #[test]
    fn the_opening_box_is_the_first_spread() {
        let b = book(vec![(612.0, 792.0), (612.0, 792.0)]);
        assert_eq!(
            b.bounds(0).unwrap(),
            Size {
                w: 612.0 * SLOTS as f32 + GUTTER,
                h: 1584.0
            }
        );
        assert_eq!(
            b.open_box(0).unwrap(),
            Size {
                w: 612.0 * SLOTS as f32 + GUTTER,
                h: 792.0
            }
        );
        assert!(b.open_box(1).is_none());
    }

    #[test]
    fn the_spreads_stack_evenly_and_name_their_boxes() {
        let b = book(vec![(100.0, 200.0), (120.0, 180.0), (100.0, 200.0)]);
        assert_eq!(b.spread_count(), 2);
        let first = b.spread_box(0).unwrap();
        // The widest page of the document sizes both slots, so the spread spans
        // two of them plus the gutter.
        assert_eq!(
            first,
            region::crop(0.0, 0.0, 120.0 * SLOTS as f32 + GUTTER, 200.0)
        );
        // The pair spread sits one page under the cover spread.
        assert_eq!(
            b.spread_box(1).unwrap(),
            region::crop(0.0, 200.0, 120.0 * SLOTS as f32 + GUTTER, 200.0)
        );
        assert!(b.spread_box(2).is_none());
        assert_eq!(
            b.open_box(0).unwrap(),
            Size {
                w: first.width(),
                h: first.height()
            }
        );
    }

    #[test]
    fn a_step_aims_the_window_at_the_pages_of_one_spread() {
        // The cover page alone, then pages 1 and 2, then pages 3 and 4.
        let b = book(vec![(100.0, 200.0); 5]);
        let fit = b.open_box(0).unwrap();
        // A window of exactly one spread, so the fit scale is 1.
        let (win_w, win_h) = (fit.w, fit.h);
        let scale = (win_w / fit.w).min(win_h / fit.h);
        let plane = b.bounds(0).unwrap();
        // The pan of a spread step: it puts the top of the spread on the top
        // of the window (see `spread_pan` in `main.rs`).
        let spread_pan = |row: usize| {
            let spread = b.spread_box(row).unwrap();
            (plane.h * scale - win_h) / 2.0 - spread.min_y() * scale
        };
        // The window, expressed as a region of the plane.
        let window = |pan: f32| {
            region::crop(
                -((win_w - plane.w * scale) / 2.0) / scale,
                -((win_h - plane.h * scale) / 2.0 + pan) / scale,
                win_w / scale,
                win_h / scale,
            )
        };
        // Spread 0 frames the cover page in the right slot.
        let cover = b
            .render(View::region(0, window(spread_pan(0)), scale))
            .unwrap();
        assert_eq!(
            (cover.width().raw(), cover.height().raw()),
            ((100.0 * SLOTS as f32 + GUTTER) as u32, 200)
        );
        assert_eq!(pixel(&cover, 10, 100), [0, 0, 0, 0]);
        assert_eq!(pixel(&cover, 110, 100), [10, 0, 0, 255]);
        let pair = b
            .render(View::region(0, window(spread_pan(1)), scale))
            .unwrap();
        assert_eq!(pixel(&pair, 10, 100), [20, 0, 0, 255]);
        assert_eq!(pixel(&pair, 110, 100), [30, 0, 0, 255]);
        let last = b
            .render(View::region(0, window(spread_pan(2)), scale))
            .unwrap();
        assert_eq!(pixel(&last, 10, 100), [40, 0, 0, 255]);
        assert_eq!(pixel(&last, 110, 100), [50, 0, 0, 255]);
    }

    #[test]
    fn an_empty_document_does_not_wrap() {
        let err = BookSurface::new(Arc::new(Pages(Vec::new()))).unwrap_err();
        assert_eq!(err.to_string(), "plane out of range");
    }

    /// A book whose pages answer a list of one paper rect each.
    #[derive(Debug)]
    struct Listed(Vec<(f32, f32)>);

    impl Surface for Listed {
        fn plane_count(&self) -> usize {
            self.0.len()
        }

        fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
            let (w, h) = *self.0.get(plane).ok_or(SurfaceError::Plane(plane))?;
            Ok(Size { w, h })
        }

        fn render_whole(&self, _plane: usize, _scale: f32) -> Result<DecodedImage, SurfaceError> {
            Err(SurfaceError::Render("a listed page has no raster".into()))
        }

        fn progressive(
            &self,
        ) -> Result<Option<Box<dyn crate::surface::ChunkSource>>, SurfaceError> {
            Ok(None)
        }

        fn display(&self, plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
            let size = self.bounds(plane)?;
            Ok(Some(Arc::from(vec![Primitive::Rect {
                rect: kurbo::Rect::new(0.0, 0.0, f64::from(size.w), f64::from(size.h)),
                paint: crate::scene::Paint::Solid(crate::draw::Color::new(1, 2, 3, 255)),
            }])))
        }

        fn can_refine(&self) -> bool {
            true
        }
    }

    /// Every page a box reaches lands in its own slot, in base units.
    ///
    /// A book of a few short pages bakes `units_per_point` to 1.0, where a
    /// wrong placement of the scale agrees with the right one, so the fixture
    /// is tall enough to bake a smaller one.
    #[test]
    fn a_listed_book_places_every_page_in_its_slot() {
        let pages = vec![(100.0, 600.0); 40];
        let book = BookSurface::new(Arc::new(Listed(pages.clone()))).expect("a book");
        assert!(
            book.units_per_point() < 0.9,
            "the fixture bakes a base scale below one: {}",
            book.units_per_point()
        );
        let size = book.size();
        let list = book
            .display_box(0, region::crop(0.0, 0.0, size.w, size.h))
            .expect("a list")
            .expect("the book lists");
        assert_eq!(list.len(), pages.len(), "one paper per page: {list:?}");
        let mut seen: Vec<Crop> = Vec::new();
        for (page, primitive) in list.iter().enumerate() {
            let slot = book.page_slot(page).expect("a slot");
            let Primitive::Path {
                path, transform, ..
            } = primitive
            else {
                panic!("a placed paper is a path: {primitive:?}");
            };
            // The paper covers the page, so the ink of the placed primitive is
            // the box the page has to fill.
            let ink = transform.transform_rect_bbox(kurbo::Shape::bounding_box(path.as_ref()));
            let near = |a: f64, b: f32| (a - f64::from(b)).abs() < 1e-3;
            assert!(
                near(ink.x0, slot.min_x())
                    && near(ink.y0, slot.min_y())
                    && near(ink.max_x(), slot.max_x())
                    && near(ink.max_y(), slot.max_y()),
                "page {page} covers its slot: ink {ink:?} slot {slot:?}"
            );
            assert!(slot.max_x() <= size.w && slot.max_y() <= size.h);
            assert!(
                !seen.contains(&slot),
                "page {page} lands on top of another page"
            );
            seen.push(slot);
        }
    }

    #[test]
    fn a_book_lists_the_pages_a_box_reaches() {
        let pages = vec![(100.0, 150.0); 300];
        let book = BookSurface::new(Arc::new(Listed(pages))).expect("a book");
        assert!(
            book.lists_a_box(),
            "a book is the source that lists one part of its plane"
        );
        assert!(
            book.display(0).expect("an answer").is_none(),
            "a list of the whole plane is the whole document, which a book does not answer"
        );

        // A box inside the third spread, clear of the boundary it shares with
        // the spread above it.
        let spread = book.spread_box(3).expect("a spread");
        let inside = region::crop(
            spread.min_x(),
            spread.min_y() + 1.0,
            spread.width(),
            spread.height() - 2.0,
        );
        let list = book
            .display_box(0, inside)
            .expect("a list")
            .expect("the spread lists");
        assert_eq!(list.len(), SLOTS, "one spread is two papers: {list:?}");
        // The placement of every paper is the slot of a page of that spread, so
        // the box chose the pages and nothing else moved them.
        let mut landed: Vec<(f64, f64)> = list
            .iter()
            .map(|primitive| {
                let Primitive::Path { transform, .. } = primitive else {
                    panic!("a placed paper is a path");
                };
                let [_xx, _yx, _xy, _yy, x, y] = transform.as_coeffs();
                (x, y)
            })
            .collect();
        landed.sort_by(|a, b| a.partial_cmp(b).expect("a slot is a number"));
        let mut slots: Vec<(f64, f64)> = book
            .pages(3)
            .expect("the spread exists")
            .into_iter()
            .flatten()
            .map(|page| {
                let slot = book.page_slot(page).expect("a slot of the spread");
                (f64::from(slot.min_x()), f64::from(slot.min_y()))
            })
            .collect();
        slots.sort_by(|a, b| a.partial_cmp(b).expect("a slot is a number"));
        assert_eq!(landed, slots, "the spread lands in its own slots");
    }

    #[test]
    fn boxes_that_reach_the_same_pages_reuse_the_placed_list() {
        let pages = vec![(100.0, 150.0); 20];
        let book = BookSurface::new(Arc::new(Listed(pages))).expect("a book");
        let spread = book.spread_box(3).expect("a spread");
        let one = region::crop(
            spread.min_x() + 1.0,
            spread.min_y() + 1.0,
            spread.width() - 2.0,
            spread.height() - 2.0,
        );
        let two = region::crop(
            spread.min_x() + 2.0,
            spread.min_y() + 2.0,
            spread.width() - 4.0,
            spread.height() - 4.0,
        );
        let first = book
            .display_box(0, one)
            .expect("a list")
            .expect("the spread lists");
        let again = book
            .display_box(0, two)
            .expect("a list")
            .expect("the spread lists");
        assert!(
            Arc::ptr_eq(&first, &again),
            "the same pages reuse the placed list"
        );
    }

    #[test]
    fn one_unlisted_page_keeps_the_book_a_raster() {
        /// A source whose second page answers no list.
        #[derive(Debug)]
        struct Half(Vec<(f32, f32)>);

        impl Surface for Half {
            fn plane_count(&self) -> usize {
                self.0.len()
            }

            fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
                let (w, h) = *self.0.get(plane).ok_or(SurfaceError::Plane(plane))?;
                Ok(Size { w, h })
            }

            fn render_whole(
                &self,
                _plane: usize,
                _scale: f32,
            ) -> Result<DecodedImage, SurfaceError> {
                Err(SurfaceError::Render("a listed page has no raster".into()))
            }

            fn progressive(
                &self,
            ) -> Result<Option<Box<dyn crate::surface::ChunkSource>>, SurfaceError> {
                Ok(None)
            }

            fn display(&self, plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
                self.bounds(plane)?;
                Ok((plane == 0).then(|| Arc::from(Vec::new())))
            }

            fn can_refine(&self) -> bool {
                true
            }
        }

        let book = BookSurface::new(Arc::new(Half(vec![(10.0, 10.0); 2]))).expect("a book");
        let whole = book.size();
        assert!(
            book.display_box(0, region::crop(0.0, 0.0, whole.w, whole.h))
                .expect("an answer")
                .is_none(),
            "the page that cannot list takes the book with it"
        );
        // The page alone is still a list, which is what a window that shows only
        // that page asks for.
        let first = book.page_slot(0).expect("a slot");
        assert!(
            book.display_box(0, first).expect("an answer").is_some(),
            "a box that misses the page which cannot list lists the one it holds"
        );
    }
}
