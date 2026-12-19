//! The document bytes that more than one module of this crate reads.
//!
//! `grid` and `loader` test their document paths with a real PDF, and a crate
//! compiles its own `#[cfg(test)]` items alone, so the bytes live here instead
//! of in `vv-source::pdf`.
//! `crates/vv-source/src/pdf.rs` carries the same two strings for the parser
//! tests of that crate: keep the two copies in step.
//! The view and viewer tests also share an empty [`ViewState`], and the viewer
//! stage tests use a [`RecordingHost`] that records pointer and title calls
//! without a window.

use crate::{
    draw::Vec2,
    surface::Size,
    view::{Mode, OpenAlign, Prefetch, Ramps, ViewState, ZoomMode},
    viewer::Host,
};

/// A minimal single-page PDF (8.5x11 in letter, one text object).
pub(crate) const MINIMAL_PDF: &[u8] = b"%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 60>>stream
BT /F1 24 Tf 72 700 Td (Hello vv) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
trailer<</Root 1 0 R/Size 6>>";

/// A two-page PDF with different page sizes, for the plane-grid tests.
pub(crate) const TWO_PAGE_PDF: &[u8] = b"%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R 6 0 R]/Count 2>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 60>>stream
BT /F1 24 Tf 72 700 Td (Hello vv) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
6 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 100]/Contents 7 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
7 0 obj<</Length 40>>stream
BT /F1 12 Tf 10 50 Td (page two) Tj ET
endstream
endobj
trailer<</Root 1 0 R/Size 8>>";

/// A host that records the pointer and title calls a stage makes, for tests
/// without a window.
#[derive(Debug, Default)]
pub(crate) struct RecordingHost {
    pub(crate) grabs: usize,
    pub(crate) releases: usize,
    pub(crate) placements: Vec<Vec2>,
    pub(crate) titles: Vec<String>,
}

impl Host for RecordingHost {
    fn set_title(&mut self, title: &str) {
        self.titles.push(title.to_owned());
    }

    fn grab_pointer(&mut self) {
        self.grabs += 1;
    }

    fn release_pointer(&mut self) {
        self.releases += 1;
    }

    fn place_pointer(&mut self, at: Vec2) {
        self.placements.push(at);
    }
}

/// An empty image-view state with its own region channel and no source, for the
/// viewer stage tests that run without a device.
pub(crate) fn view_state() -> ViewState {
    let (crop_tx, crop_rx) = std::sync::mpsc::channel();
    ViewState {
        mode: Mode::Image,
        open_id: None,
        view_from_grid: None,
        view_tex: None,
        view_loading: false,
        img: Size { w: 0.0, h: 0.0 },
        zoom: ZoomMode::FitDown,
        pan: Vec2::ZERO,
        target_pan: Vec2::ZERO,
        view_scale: None,
        alt_zoom: 1.0,
        alt_zoom_target: 1.0,
        viewport: None,
        zoom_anchor: None,
        angle: 0.0,
        pivot: None,
        selection: None,
        ramps: Ramps::default(),
        pixelated: false,
        loader: None,
        blur_bg: None,
        source: None,
        source_plane: 0,
        loader_plane: None,
        plane_stale: false,
        list_drawn: false,
        open_box: None,
        cell_box: None,
        open_align: OpenAlign::Free,
        spread_glide: None,
        prefetch: Prefetch::Idle,
        prefetch_seq: 0,
        crop: None,
        crop_pending: false,
        crop_gen: 0,
        picture_gen: 0,
        crop_seen: None,
        crop_quiet_at: std::time::Instant::now(),
        crop_tx,
        crop_rx,
        wake: vv_core::wake::Wake::default(),
        scene: None,
        scene_box: None,
        asked_box: None,
        scene_wanted: false,
        scene_pending: false,
    }
}
