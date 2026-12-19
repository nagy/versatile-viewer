//! The compose stage: patches, background, display list and overlays.
//!
//! The stage drains the region workers, updates the opening latch, and paints
//! one frame into the renderer's batch: the grid or the image view, the display
//! list pass or its raster fallback, the region patches, the selection veil and
//! the debug crosshair. It also owns the frame timer's slow-frame reports.

use std::time::Instant;

use super::{FrameCtx, OPENING_WAIT, Viewer};
use crate::{
    dim::{self, WinH, WinW},
    display::{Fallback, Request},
    draw::{Color, Vec2},
    input::Input,
    ms_since,
    surface::Size,
    view::{
        Mode, draw_cell, draw_patch, draw_selection, draw_turned, patch_covers, plane_drawn_at,
        selection_rect, view_filter,
    },
};

/// Start the frame clock, trace the pressed keys and report a long frame gap.
pub(super) fn begin(input: &Input, dt: f32, debug: bool) -> Option<Instant> {
    // The debug level, read once per frame: the drawing below arms its crosshair
    // on it, and the events carry their own level for the filter.
    // A long frame is reported at the end of the frame, so the start clock is
    // armed only when a filter asks for it.
    let frame_started = debug.then(Instant::now);
    // A key press is the finest event of this layer, so it rides TRACE.
    for k in input.pressed_keys() {
        tracing::trace!(key = ?k, "pressed");
    }
    // A frame longer than a key tap can hide the whole press, so this event
    // names the frame that swallowed it.
    if dt > 0.1 {
        tracing::debug!(dt_ms = dt * 1000.0, "slow frame start");
    }
    frame_started
}

/// Paint one frame, after every stage has advanced the view.
#[allow(clippy::too_many_lines)]
pub(super) fn draw(viewer: &mut Viewer, ctx: &FrameCtx) {
    let win = ctx.win();
    let (win_w, win_h) = (win.x, win.y);
    let debug = ctx.debug;
    let Viewer {
        device,
        queue,
        renderer: r,
        scene_pass,
        st,
        grid,
        map,
        input,
        gesture,
        opening,
        painted_gen,
        elapsed,
        ..
    } = viewer;

    if st.mode == Mode::Map {
        if let Some(map) = map.as_mut() {
            map.draw(r, scene_pass, device, queue, ctx.size);
        }
        return;
    }

    // The visible-region patch of a vector file: adopt a parsed source and a
    // finished paint, then repaint once the view holds still.
    if st.mode == Mode::Image {
        st.drain_crops();
        // A caller that adopted a source had no window to name, so the box the
        // window shows is asked for here (see `ViewState::request_box_scene`).
        st.request_box_scene(win);
        st.tick_crop(Instant::now(), win, &r.uploader());
    }

    // `VV_BLUR_BG` in the grid mode: the background follows the selected entry
    // with a slow crossfade.
    if st.mode == Mode::Grid
        && let (Some(bg), Some(g)) = (st.blur_bg.as_mut(), grid.as_ref())
        && let Some(e) = g.entries.get(g.selected)
        && let Some(data) = &e.blur
    {
        bg.transition(&r.uploader(), data, e.id);
    }

    // The region the image view marks now, read before the draw borrows `r`. A
    // drag in flight answers a fresh rect from the pointer position, so the veil
    // and the border follow the cursor every frame.
    let selection = if st.mode == Mode::Image {
        selection_rect(
            st.frame(win),
            st.selection,
            gesture.region_drag,
            dim::window_point(input.cursor_position()),
        )
    } else {
        None
    };

    // The session's first picture has landed, or the wait for it ends here: the
    // list the last frame drew, a raster paint of the plane this window frames,
    // or the clock.
    // A launch that draws its grid has shown its first picture already, and so
    // has a document: its cell's page is a picture placed in that page's slot
    // and sized by the page (`ViewState::cell_box`).
    *opening = *opening
        && st.mode == Mode::Image
        && st.cell_box.is_none()
        && !st.list_drawn
        && !st.holds_plane_paint()
        && *elapsed < OPENING_WAIT;

    if st.mode == Mode::Grid {
        // `VV_BLUR_BG`: the blurred background draws before the grid, so the
        // fades run under the thumbnails.
        if let Some(bg) = &mut st.blur_bg {
            bg.draw(r, WinW::new(win_w), WinH::new(win_h));
        }
        // A blank launch holds no grid, so nothing draws over the clear.
        if let Some(grid) = grid.as_ref() {
            grid.draw(r, (WinW::new(win_w), WinH::new(win_h)));
        }
    } else {
        // `VV_BLUR_BG`: the blurred copy of the image, scaled to cover the whole
        // window (fit on the narrower side, the other axis cropped) behind the
        // sharp image.
        // A launch that still waits for its picture draws no background: that
        // copy is the picture of the window before this one.
        if !*opening && let Some(bg) = &mut st.blur_bg {
            bg.draw(r, WinW::new(win_w), WinH::new(win_h));
        }
        // A source that answers primitives draws them at any zoom: the list is in
        // surface units, so the frame's transform places it and there is no patch
        // to paint. The list *is* the picture.
        // A frame the list cannot paint yet shows what this view keeps behind it:
        // a region patch is the plane at the window's own scale, so a view that
        // holds one paints it, and a view without one keeps the paint the pass
        // already has (see `vv_gpu::display::Fallback`).
        // A treemap is the second kind on most frames of a drag: its plane takes
        // the shape of the window, so every plane it lands on drops the patch, and
        // the whole-plane texture holds the layout of a window the drag has left.
        let fallback = if st.holds_patch() {
            Fallback::Nothing
        } else {
            Fallback::LastPaint
        };
        // The pass holds the paint of the picture it drew last, and a frame of
        // another plane places that paint over this one, so a step to the next
        // file would show the file before it until the first encode came back
        // (see `vv_gpu::display::Fallback`).
        // A window that moved is not another picture, so the counter tells the two
        // apart and the plane does not.
        if st.picture_gen != *painted_gen {
            *painted_gen = st.picture_gen;
            scene_pass.forget();
        }
        let listed = match (st.scene.clone(), st.frame(win)) {
            (Some(list), Some(frame)) => scene_pass.draw(
                r,
                device,
                queue,
                &list,
                Request {
                    frame: &frame,
                    size: ctx.size,
                    fallback,
                    ahead: st.spread_aims(win),
                    // The box the list on screen answers, so the pass knows how
                    // wide its ink reaches.
                    list_box: st.scene_box,
                    picture: true,
                },
            ),
            _ => false,
        };
        // What this frame drew is what the next one may skip (see
        // `ViewState::wants_patch`).
        st.list_drawn = listed;
        // The region patch covers the window on its own, so the whole-image
        // texture draws only where the patch cannot reach: the frames of a resize
        // or a pan that outran the repaint, and both over the same pixels would
        // double the alpha of an antialiased edge.
        // A launch that still waits for its picture draws no raster paint and no
        // patch (see [`OPENING_WAIT`]): both would be pictures the next frames
        // replace.
        if !*opening && !listed && !patch_covers(st, win_w, win_h) {
            if let Some(texture) = &st.view_tex {
                // The image turns around its own center on screen, which is the pan
                // offset on top of the window middle.
                let center = Vec2::new(win_w / 2.0 + st.pan.x, win_h / 2.0 + st.pan.y);
                let scale = st.view_scale.unwrap().coarsest();
                // A texture of another shape holds the paint of the plane the window
                // left, so it draws at its own shape instead (see
                // [`plane_drawn_at`]).
                draw_turned(
                    r,
                    texture,
                    plane_drawn_at(st.img, (texture.width(), texture.height()), win, scale),
                    scale,
                    center,
                    st.angle,
                    view_filter(st.pixelated),
                );
            } else if let Some(g) = grid.as_ref()
                && let Some(id) = st.open_id
                && let Some(e) = g.index_of(id).and_then(|i| g.entries.get(i))
                // The decoded thumb first, then its few-byte placeholder.
                && let Some(tex) = e.cell.texture()
            {
                // No full-res frame yet, so the entry thumb shows instead of a
                // black frame, or its ThumbHash placeholder while the thumb itself
                // still decodes.
                // A book's cell holds page 0 and never the whole book, so that
                // picture lands in the page slot (see [`draw_cell`]).
                draw_cell(
                    r,
                    st,
                    tex,
                    Size {
                        w: e.width.as_f32(),
                        h: e.height.as_f32(),
                    },
                    win,
                );
            }
        }
        // The region patches draw turned and scaled like the image, so their
        // pixels land where the whole-image texture would put them, and a patch
        // that still matches the view scale lands on whole window pixels (see
        // `draw_patch`), so its text stays sharp.
        if !*opening
            && !listed
            && let Some(frame) = st.frame(win)
        {
            for patch in st.crop.iter().chain(st.prefetch.on_screen_patch()) {
                draw_patch(r, patch, &frame, view_filter(st.pixelated));
            }
        }
        // A region selection dims the picture outside it and marks the rect with
        // a bright border, and the bands draw over the whole image and the patches,
        // so the dim holds whatever the view paints below it.
        if let Some(selection) = selection
            && let Some(frame) = st.frame(win)
        {
            draw_selection(r, frame, selection);
        }
        // The debug level: while the pointer is captured, a crosshair marks where
        // vv thinks the pointer is (clamped to the window), and a ring marks the
        // grab point, so a wrong restore is visible.
        if debug && gesture.capture.pointer_captured {
            let vx = gesture.capture.drag_virtual.x.clamp(0.0, win_w);
            let vy = gesture.capture.drag_virtual.y.clamp(0.0, win_h);
            r.circle(
                Vec2::new(gesture.capture.grab_pos.x, gesture.capture.grab_pos.y),
                6.0,
                Color::SKYBLUE,
            );
            r.line_v(
                Vec2::new(vx - 12.0, vy),
                Vec2::new(vx + 12.0, vy),
                Color::YELLOW,
            );
            r.line_v(
                Vec2::new(vx, vy - 12.0),
                Vec2::new(vx, vy + 12.0),
                Color::YELLOW,
            );
        }
    }
    if let Some(started) = ctx.frame_started {
        let ms = ms_since(started);
        if ms > 50.0 {
            tracing::debug!(ms = ms, "slow frame");
        }
    }
}
