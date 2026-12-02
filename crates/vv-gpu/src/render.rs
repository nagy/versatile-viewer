//! One instanced-quad pipeline: the whole draw surface of the viewer.
//!
//! One pipeline, one vertex shader and one instance per quad draw the whole
//! surface, so a picture, the region veil and the selection border are the same
//! draw.
//!
//! # One instance is four corners
//!
//! An [`QuadInstance`] names four window-space corners, a source rect in normalized
//! texture coordinates and a tint.
//! The corners arrive already turned, so the shader needs no trigonometry: the
//! CPU turns a picture through [`crate::draw::Quad::turned`], which is one
//! `sin_cos` per quad.
//! A triangle is a quad whose last corner repeats the first, so the second
//! triangle has no area and the call needs no second primitive.
//!
//! The corner list is the general form: a rect, a turned rect, a veil band and
//! a selection border all name four points around their perimeter, and none of
//! them needs a different pipeline.
//!
//! # Three blend and cull facts
//!
//! - straight alpha, `SRC_ALPHA` over `ONE_MINUS_SRC_ALPHA`;
//! - `cull_mode: None`, so a quad never depends on its winding;
//! - a non-sRGB target, so the pixel values stay what the decoder wrote.
//!
//! # Batching
//!
//! A frame collects instances into one list and one call per texture, so a grid
//! of a thousand cells costs one draw call per visible cell and one buffer
//! upload, not one bind per quad.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use vv_core::theme::Theme;

use crate::{
    dim::{self, Rect},
    draw::{Color, Quad, Turn, Vec2},
    gpu::{FrameError, Gpu},
    texture::{Filter, Texture, TextureError, Uploader},
};

/// How many instances one frame begins with.
///
/// The buffer grows on demand, so this is the first allocation and not a cap.
const START_INSTANCES: u32 = 1024;

/// The `picture` flag of a quad the theme maps.
const PICTURE: f32 = 1.0;

/// The `picture` flag of a quad the theme leaves alone.
const PLAIN: f32 = 0.0;

/// How many floats the shader's `Theme` struct holds: its ink, its paper and its
/// flags, three `vec4f` each.
///
/// `NO_THEME` and [`theme_uniform`] carry it, and the bind group layout names
/// the same size as its `min_binding_size`, so a fourth `vec4f` in the shader
/// fails the pipeline instead of the first frame that recolors.
const THEME_FLOATS: usize = 12;

/// The color the theme map runs on when no theme is on, which is never read.
const NO_THEME: [f32; THEME_FLOATS] = [0.0; THEME_FLOATS];

/// The one shader of the viewer.
///
/// A float `vec2f` per corner keeps the instance at 68 bytes and every
/// attribute inside its alignment.
///
/// The fragment stage maps a picture through the recolor theme when the frame
/// asks for it (see [`vv_core::theme`]): black lands on the ink, white on the
/// paper, and a color between them keeps its hue as its lightness travels.
/// The map runs here, on the pixels the quad samples, so no decoder, no resize
/// and no cache entry ever carries a recolored byte: the toggle is one uniform
/// write and the next frame repaints.
const SHADER: &str = r"
struct Globals {
    viewport: vec4f,
};

struct Theme {
    // rgb are the channels, and a is their weighted lightness, which the CPU
    // computes once so the map does not remultiply it per fragment.
    ink: vec4f,
    paper: vec4f,
    // x is on or off, y is the lightness adjustment.
    flags: vec4f,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<uniform> theme: Theme;

// The weights of the lightness, which must sum to one.
const LUMA = vec3f(0.30, 0.59, 0.11);
// The width below which a hue counts as grey, and below which the span
// between the two lightnesses counts as none.
// It also absorbs the f32 residue of LUMA summing to one, which is what lands a
// black pixel on the ink exactly instead of a bit beside it.
const EPS = 0.0000001;

struct QuadInstance {
    @location(0) p0: vec2f,
    @location(1) p1: vec2f,
    @location(2) p2: vec2f,
    @location(3) p3: vec2f,
    @location(4) src: vec4f,
    @location(5) tint: vec4f,
    @location(6) picture: f32,
};

struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) tint: vec4f,
    @location(2) @interpolate(flat) picture: f32,
};

@vertex
fn vmain(@builtin(vertex_index) index: u32, inst: QuadInstance) -> VOut {
    var points = array<vec2f, 4>(inst.p0, inst.p1, inst.p2, inst.p3);
    var corners = array<vec2f, 4>(
        vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0),
    );
    var order = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = order[index];
    let point = points[corner];

    var out: VOut;
    out.clip = vec4f(
        point.x / globals.viewport.x * 2.0 - 1.0,
        1.0 - point.y / globals.viewport.y * 2.0,
        0.0,
        1.0,
    );
    out.uv = mix(inst.src.xy, inst.src.zw, corners[corner]);
    out.tint = inst.tint;
    out.picture = inst.picture;
    return out;
}

// How far a color may walk along `h` before it leaves the RGB cube, in the
// equal-lightness plane at `l` and then rescaled to the span `l1..l2`.
//
// The rescale forces the answer to zero at both ends of the span, so the paper
// and the ink stay the exact colors the theme names instead of drifting toward
// the boundary of the cube.
fn colorumax(h: vec3f, l: f32, l1: f32, l2: f32) -> f32 {
    if (abs(h.x) <= EPS && abs(h.y) <= EPS && abs(h.z) <= EPS) {
        return 0.0;
    }
    // A theme whose two colors share a lightness has no span to remap: the
    // division below would answer an infinity, and a pixel whose lightness sits
    // exactly on that theme divides zero by zero. Neither is a color a target
    // can show, and `Theme` keeps its colors public, so the shader refuses the
    // span here. Such a theme flattens the picture to one lightness instead.
    if (abs(l2 - l1) <= EPS) {
        return 0.0;
    }
    let lv = (l - l1) / (l2 - l1);
    var u = 1e30;
    var v = 1e30;
    for (var k = 0; k < 3; k++) {
        let c = h[k];
        if (c > EPS) {
            u = min(abs((1.0 - l) / c), u);
            v = min(abs((1.0 - lv) / c), v);
        } else if (c < -EPS) {
            u = min(abs(l / c), u);
            v = min(abs(lv / c), v);
        }
    }
    return min(u, abs(l2 - l1) * v);
}

// One color through the map: lightness between the two, hue kept.
//
// `toward_ink` is how black a pixel is and `toward_paper` how white, which the
// theme's own chroma rides in on: without that term a black pixel keeps the
// lightness of the ink but not its color, and a grey page would recolor to grey
// instead of to the theme.
fn recolor(rgb: vec3f) -> vec3f {
    let ink_luma = theme.ink.a;
    let paper_luma = theme.paper.a;
    let ink_chroma = theme.ink.rgb - vec3f(ink_luma);
    let paper_chroma = theme.paper.rgb - vec3f(paper_luma);
    let toward_ink = 1.0 - max(max(rgb.r, rgb.g), rgb.b);
    let toward_paper = min(min(rgb.r, rgb.g), rgb.b);

    let l = dot(rgb, LUMA);
    let h = rgb - vec3f(l);
    let u = colorumax(h, l, 0.0, 1.0);
    let s = select(0.0, 1.0 / u, abs(u) > EPS);
    var lightness = l;
    if (theme.flags.y > 0.5) {
        // The ends keep their contrast and the middle travels toward the ink.
        let flat = l * l * l * l;
        lightness = (l - flat) * (s * 0.5) + flat;
    }
    lightness = lightness * (paper_luma - ink_luma) + ink_luma;
    let walk = s * colorumax(h, lightness, ink_luma, paper_luma);
    return toward_ink * ink_chroma + toward_paper * paper_chroma + vec3f(lightness) + walk * h;
}

@group(1) @binding(0) var tex_sampler: sampler;
@group(1) @binding(1) var tex: texture_2d<f32>;

@fragment
fn fmain(in: VOut) -> @location(0) vec4f {
    // Straight alpha in, straight alpha out: the blend state does the rest.
    var color = textureSample(tex, tex_sampler, in.uv);
    // A picture is mapped before the tint, so a dimmed grid cell stays dimmed:
    // the map would otherwise pull the veil back to the paper.
    if (in.picture > 0.5 && theme.flags.x > 0.5) {
        color = vec4f(recolor(color.rgb), color.a);
    }
    return color * in.tint;
}
";

/// One quad: four window-space corners, a source rect, a tint and whether the
/// quad is a picture.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct QuadInstance {
    /// The corners, around the perimeter, in window pixels.
    pub p: [[f32; 2]; 4],
    /// `u0, v0, u1, v1` of the source rect, normalized to the texture.
    pub src: [f32; 4],
    /// The straight-alpha multiplier, `[r, g, b, a]`.
    pub tint: [f32; 4],
    /// One for a picture, which the recolor theme maps, and zero for a coat of
    /// color over it.
    pub picture: f32,
}

impl QuadInstance {
    /// A solid quad over the one-by-one white texture.
    ///
    /// A fill is a color and not a picture, so the theme leaves it alone: a
    /// veil band, a selection border and a grid gap keep the shade the view
    /// asked for.
    #[must_use]
    pub fn solid(quad: Quad, color: Color) -> Self {
        Self {
            p: quad.p.map(|point| [point.x, point.y]),
            src: [0.0, 0.0, 1.0, 1.0],
            tint: color.to_f32(),
            picture: PLAIN,
        }
    }

    /// A textured quad over `src` pixels of a texture of `dims`.
    ///
    /// Every texture the viewer draws is a picture (a plane, a region patch, a
    /// grid cell, the blurred background or the display list's own target), so
    /// a textured quad is what the recolor theme maps.
    #[must_use]
    pub fn textured(quad: Quad, src: Rect, dims: (u32, u32), tint: Color) -> Self {
        let (width, height) = (f64::from(dims.0.max(1)), f64::from(dims.1.max(1)));
        Self {
            p: quad.p.map(|point| [point.x, point.y]),
            src: [
                (f64::from(src.min_x()) / width) as f32,
                (f64::from(src.min_y()) / height) as f32,
                (f64::from(src.max_x()) / width) as f32,
                (f64::from(src.max_y()) / height) as f32,
            ],
            tint: tint.to_f32(),
            picture: PICTURE,
        }
    }

    /// The seven attributes, with their offsets written out.
    ///
    /// The offsets are explicit because the shader reads them by location and
    /// the CPU writes them by field. The test below pins them to the real
    /// struct offsets, so a field reorder cannot silently shift a value.
    const ATTRIBS: [wgpu::VertexAttribute; 7] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 8,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 16,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32,
            offset: 64,
            shader_location: 6,
        },
    ];

    /// The instance buffer layout.
    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// The four bands of a rectangle's outline, tiled so that no two overlap.
///
/// The two horizontals run the whole width and the two verticals span only the
/// gap between them, so the ring closes at every corner with no notch and no
/// second coat. A double coat of one opaque color is invisible, and a double
/// coat of a translucent one is not: it darkens every corner of the ring.
fn ring(rect: Rect, thickness: f32) -> [Quad; 4] {
    let (width, height) = (rect.width(), rect.height());
    // A ring never grows past the middle of the rect it outlines, so a thin
    // cell draws a thin ring instead of four overlapping bands.
    let thickness = thickness.min(width / 2.0).min(height / 2.0);
    let (left, top) = (rect.min_x(), rect.min_y());
    let span = height - 2.0 * thickness;
    [
        Quad::rect(dim::rect(left, top, width, thickness)),
        Quad::rect(dim::rect(left, top + height - thickness, width, thickness)),
        Quad::rect(dim::rect(left, top + thickness, thickness, span)),
        Quad::rect(dim::rect(
            left + width - thickness,
            top + thickness,
            thickness,
            span,
        )),
    ]
}

/// One run of instances that share a bind group.
struct DrawCall {
    group: Arc<wgpu::BindGroup>,
    start: u32,
    len: u32,
}

/// The pipeline, its viewport and theme uniforms, the shared textures and one
/// frame's batch.
pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    /// The two colors a recolored picture maps onto, and the flags beside them.
    theme_uniform: wgpu::Buffer,
    /// The theme the buffer holds, so a frame that changes nothing writes
    /// nothing.
    theme: Option<Theme>,
    globals_group: wgpu::BindGroup,
    uploader: Uploader,
    /// The one-by-one white texture behind a solid fill.
    white: Texture,
    instances: wgpu::Buffer,
    capacity: u32,
    insts: Vec<QuadInstance>,
    calls: Vec<DrawCall>,
    size: (u32, u32),
    /// The color the frame clears to, which the view sets every frame.
    clear: Color,
}

impl Renderer {
    /// Build the pipeline layout, the pipeline, the shared textures and the
    /// buffers.
    ///
    /// `adapter_side` is the adapter's largest 2D texture, which caps every
    /// upload.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        adapter_side: u32,
    ) -> Self {
        let texture_layout = texture_layout(device);
        let uploader = Uploader::new(device, queue, adapter_side, texture_layout.clone());
        let white = uploader.white();
        let (globals, theme_uniform, globals_layout, globals_group) = globals(device);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vv shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = pipeline_layout(device, &globals_layout, &texture_layout);
        Self {
            pipeline: pipeline(device, format, &shader, &layout),
            globals,
            theme_uniform,
            theme: None,
            globals_group,
            uploader,
            white,
            instances: instance_buffer(device, START_INSTANCES),
            capacity: START_INSTANCES,
            insts: Vec::new(),
            calls: Vec::new(),
            size: (1, 1),
            clear: Color::BLACK,
        }
    }

    /// The display-list pass, on this renderer's device, queue and textures.
    ///
    /// The frame loop asks a worker for this instead (see `vv_view`'s
    /// `draw_list`), so the door is for a host that draws no frames of its own.
    ///
    /// # Errors
    ///
    /// Returns [`crate::display::SceneError`] when vello refuses the device.
    pub fn display_pass(
        &self,
        device: &wgpu::Device,
    ) -> Result<crate::display::SceneView, crate::display::SceneError> {
        crate::display::SceneView::new(device, self.uploader.clone())
    }

    /// The handle a decode worker uses to upload its own pixels.
    #[must_use]
    pub fn uploader(&self) -> Uploader {
        self.uploader.clone()
    }

    /// The theme the frame recolors pictures through, if one is on.
    ///
    /// The grid reads it to plate its cells: a recolored page's paper is the
    /// window background, so the cell needs a shade of its own to end against
    /// (see [`vv_core::theme::PLATE`]).
    #[must_use]
    pub fn theme(&self) -> Option<Theme> {
        self.theme
    }

    /// Upload a decoded picture on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`TextureError`] when the buffer does not match its size.
    pub fn upload(&self, image: &crate::DecodedImage) -> Result<Texture, TextureError> {
        self.uploader.image(image)
    }

    /// Upload raw pixels on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`TextureError`] when the buffer does not hold exactly
    /// `width * height * 4` bytes.
    pub fn upload_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Texture, TextureError> {
        self.uploader.rgba(rgba, width, height, "vv picture")
    }

    /// Start a frame: set the viewport and empty the batch.
    pub fn begin(&mut self, queue: &wgpu::Queue, size: (u32, u32)) {
        self.insts.clear();
        self.calls.clear();
        if self.size != size {
            self.size = size;
            queue.write_buffer(
                &self.globals,
                0,
                bytemuck::cast_slice(&[size.0 as f32, size.1 as f32, 0.0, 0.0]),
            );
        }
    }

    /// Draw a solid quad.
    ///
    /// The tint multiplies a one-by-one white texture, so a rectangle, a veil
    /// band and a selection border are the same draw as a picture.
    pub fn fill(&mut self, quad: Quad, color: Color) {
        self.push(
            self.white.group(Filter::Nearest).clone(),
            QuadInstance::solid(quad, color),
        );
    }

    /// The color the next frame clears to.
    ///
    /// The view sets it once per frame, so the window background and the grid
    /// gaps never disagree. The letterbox bars around a picture come from this
    /// same color, and a source that states a paper fills that paper into its
    /// own pixels, so no clear color ever follows a picture.
    pub fn set_clear(&mut self, color: Color) {
        self.clear = color;
    }

    /// Recolor every picture the next frames draw, or stop recoloring them.
    ///
    /// The map runs in the fragment stage on the pixels a quad samples, so no
    /// texture, no decode and no cache entry carries a recolored byte: turning
    /// this on is one uniform write and the next frame shows it, and turning it
    /// off is the same write again.
    /// A fill is not a picture, so every coat of color the views draw keeps the
    /// color it asked for: a veil band, a selection border and a failed cell's
    /// plate.
    /// A grid cell whose thumbnail is a recolored page needs a plate of its own,
    /// because a paper that is the window background would otherwise run into
    /// the gap beside it (see [`vv_core::theme::PLATE`]).
    pub fn set_theme(&mut self, queue: &wgpu::Queue, theme: Option<Theme>) {
        if self.theme == theme {
            return;
        }
        self.theme = theme;
        let uniform = match theme {
            Some(theme) => theme_uniform(theme),
            None => NO_THEME,
        };
        queue.write_buffer(&self.theme_uniform, 0, bytemuck::cast_slice(&uniform));
    }

    /// Draw a solid axis-aligned rectangle.
    pub fn fill_rect(&mut self, rect: Rect, color: Color) {
        self.fill(Quad::rect(rect), color);
    }

    /// Draw a line of `thickness` between two window points.
    pub fn line(&mut self, a: Vec2, b: Vec2, thickness: f32, color: Color) {
        self.fill(Quad::line(a, b, thickness), color);
    }

    /// Draw a hairline between two window points.
    pub fn line_v(&mut self, a: Vec2, b: Vec2, color: Color) {
        self.line(a, b, 1.0, color);
    }

    /// Draw the outline of a rectangle, `thickness` pixels wide, inside it.
    ///
    /// The ring covers the outer band of the rect, so a cell ring never spills
    /// into the gap between two cells.
    /// The four bands of `ring` tile the outline, so the corners close with
    /// no notch and take one coat.
    pub fn stroke_rect(&mut self, rect: Rect, thickness: f32, color: Color) {
        for quad in ring(rect, thickness) {
            self.fill(quad, color);
        }
    }

    /// Draw a filled triangle.
    ///
    /// The triangle rides the quad pipeline as a quad whose last corner repeats
    /// the first, so the second triangle has no area and the call needs no
    /// second primitive.
    pub fn triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, color: Color) {
        self.fill(Quad::triangle(a, b, c), color);
    }

    /// Draw a filled circle of `radius` around `center`, as a fan of sixteen
    /// triangles.
    ///
    /// The debug crosshair is the only caller, so sixteen sides read as round
    /// at a six-pixel radius.
    pub fn circle(&mut self, center: Vec2, radius: f32, color: Color) {
        const SIDES: usize = 16;
        for i in 0..SIDES {
            let a = std::f32::consts::TAU * i as f32 / SIDES as f32;
            let b = std::f32::consts::TAU * (i + 1) as f32 / SIDES as f32;
            self.triangle(
                center,
                center + Vec2::new(a.cos(), a.sin()) * radius,
                center + Vec2::new(b.cos(), b.sin()) * radius,
                color,
            );
        }
    }

    /// Draw a texture over a rect, turned by `angle` degrees around the point
    /// `origin` inside it.
    ///
    /// `dest` names the rect, `origin` names the pivot inside it, and a zero
    /// angle draws the plain rect.
    pub fn texture_pro(
        &mut self,
        texture: &Texture,
        src: Rect,
        dest: Rect,
        turn: Turn,
        tint: Color,
        filter: Filter,
    ) {
        self.texture(texture, src, Quad::pro(dest, turn), tint, filter);
    }

    /// Draw a texture over a quad with one filter.
    pub fn texture(
        &mut self,
        texture: &Texture,
        src: Rect,
        quad: Quad,
        tint: Color,
        filter: Filter,
    ) {
        let inst = QuadInstance::textured(quad, src, texture.dims(), tint);
        self.push(texture.group(filter).clone(), inst);
    }

    /// Append one instance, merging it into the previous call when the bind
    /// group is the same.
    fn push(&mut self, group: Arc<wgpu::BindGroup>, inst: QuadInstance) {
        if let Some(call) = self.calls.last_mut()
            && Arc::ptr_eq(&call.group, &group)
        {
            call.len += 1;
            self.insts.push(inst);
            return;
        }
        let start = self.insts.len() as u32;
        self.insts.push(inst);
        self.calls.push(DrawCall {
            group,
            start,
            len: 1,
        });
    }

    /// Draw the batch into the next swapchain image and present it.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError`] when no image came out of the swapchain, which the
    /// caller answers by skipping the frame.
    pub fn flush(&mut self, gpu: &Gpu) -> Result<(), FrameError> {
        let frame = gpu.acquire();
        match frame {
            Ok(frame) => {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                self.render_into(gpu.device(), gpu.queue(), &view);
                // wgpu 30 hands the present to the queue, so the frame value
                // travels here instead of presenting itself.
                gpu.queue().present(frame);
                Ok(())
            }
            Err(err) => {
                // A skipped frame must not leave its batch behind, or the next
                // frame would draw those quads a second time.
                self.insts.clear();
                self.calls.clear();
                Err(err)
            }
        }
    }

    /// Paint the batch into any texture view and submit it.
    ///
    /// This is the one place that encodes the frame: [`Self::flush`] passes the
    /// swapchain image of the window, and a host with no window passes a texture
    /// of its own, so a test can read the pixels back without a display.
    /// An empty batch still clears the target, so a blank frame and an occluded
    /// one look the same.
    pub fn render_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
    ) {
        self.upload_instances(device, queue);
        let clear = self.clear.to_unit();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vv encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vv frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear[0],
                            g: clear[1],
                            b: clear[2],
                            a: clear[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !self.calls.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.globals_group, &[]);
                pass.set_vertex_buffer(0, self.instances.slice(..));
                for call in &self.calls {
                    pass.set_bind_group(1, call.group.as_ref(), &[]);
                    pass.draw(0..6, call.start..call.start + call.len);
                }
            }
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Write this frame's instances, growing the buffer first when it is
    /// short.
    fn upload_instances(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let count = u32::try_from(self.insts.len()).unwrap_or(u32::MAX);
        if count > self.capacity {
            let capacity = count.next_power_of_two();
            self.instances = instance_buffer(device, capacity);
            self.capacity = capacity;
        }
        if !self.insts.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.insts));
        }
    }
}

/// The viewport and theme uniforms, their shared layout and their bind group.
fn globals(
    device: &wgpu::Device,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::BindGroupLayout,
    wgpu::BindGroup,
) {
    use wgpu::util::DeviceExt as _;
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vv viewport"),
        contents: bytemuck::cast_slice(&[0.0_f32, 0.0, 0.0, 0.0]),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let theme = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vv theme"),
        contents: bytemuck::cast_slice(&NO_THEME),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("vv globals"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                // The one `vec4f` of the shader's `Globals`, so a wider struct
                // fails the pipeline instead of reading past the buffer.
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                // The three `vec4f` of the shader's `Theme`.
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        4 * THEME_FLOATS as wgpu::BufferAddress,
                    ),
                },
                count: None,
            },
        ],
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vv globals"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: theme.as_entire_binding(),
            },
        ],
    });
    (buffer, theme, layout, group)
}

/// The theme as the shader takes it: the ink, the paper, then the flags.
///
/// The lightness of each color rides its fourth channel, and the flags say the
/// map is on and whether it bends the lightness curve (see
/// [`Theme::adjust_lightness`]).
fn theme_uniform(theme: Theme) -> [f32; THEME_FLOATS] {
    let ink = theme.ink_uniform();
    let paper = theme.paper_uniform();
    let adjust = if theme.adjust_lightness { 1.0 } else { 0.0 };
    [
        ink[0], ink[1], ink[2], ink[3], paper[0], paper[1], paper[2], paper[3], 1.0, adjust, 0.0,
        0.0,
    ]
}

/// The texture layout: one sampler, one texture view.
fn texture_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("vv texture"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// The pipeline layout: the viewport uniform, then the texture.
fn pipeline_layout(
    device: &wgpu::Device,
    globals_layout: &wgpu::BindGroupLayout,
    texture_layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("vv layout"),
        bind_group_layouts: &[Some(globals_layout), Some(texture_layout)],
        immediate_size: 0,
    })
}

/// Straight alpha.
///
/// The decoder writes non-premultiplied bytes, so the color source factor stays
/// `SRC_ALPHA` and the alpha channel keeps one source of one, which is what a
/// non-premultiplied target expects.
fn blend() -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
    }
}

/// Compile the one pipeline.
fn pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vv pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vmain"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(QuadInstance::layout())],
        },
        primitive: wgpu::PrimitiveState {
            // No culling, so a quad draws in either winding and a veil band
            // never has to reverse its corners.
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fmain"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend()),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The instance buffer, sized for `capacity` quads.
fn instance_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vv instances"),
        size: u64::from(capacity) * std::mem::size_of::<QuadInstance>() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // the asserted values are exact window arithmetic
mod tests {
    use super::*;
    use crate::dim;

    /// The instance stride keeps every attribute inside its alignment.
    #[test]
    fn the_instance_stride_is_sixty_eight_bytes() {
        assert_eq!(std::mem::size_of::<QuadInstance>(), 68);
    }

    /// Every attribute offset names the field it claims to.
    ///
    /// This test exists because a reorder of the fields once moved the tint
    /// while the attribute table still named the old offset, and the picture
    /// then drew fully transparent with no error anywhere.
    #[test]
    fn the_attribute_offsets_match_the_fields() {
        let offsets = QuadInstance::ATTRIBS.map(|attribute| attribute.offset);
        let fields = [
            std::mem::offset_of!(QuadInstance, p) as u64,
            std::mem::offset_of!(QuadInstance, p) as u64 + 8,
            std::mem::offset_of!(QuadInstance, p) as u64 + 16,
            std::mem::offset_of!(QuadInstance, p) as u64 + 24,
            std::mem::offset_of!(QuadInstance, src) as u64,
            std::mem::offset_of!(QuadInstance, tint) as u64,
            std::mem::offset_of!(QuadInstance, picture) as u64,
        ];
        assert_eq!(offsets, fields);
    }

    /// A picture is what the theme maps, and a fill is not.
    #[test]
    fn the_picture_flag_tells_a_photo_from_a_veil() {
        let quad = Quad::rect(dim::rect(0.0, 0.0, 10.0, 20.0));
        let picture =
            QuadInstance::textured(quad, dim::rect(0.0, 0.0, 1.0, 1.0), (1, 1), Color::WHITE);
        assert_eq!(picture.picture, PICTURE);
        let veil = QuadInstance::solid(quad, Color::BLACK);
        assert_eq!(veil.picture, PLAIN);
    }

    /// The theme uniform carries the two lightnesses and the flags.
    #[test]
    fn the_theme_uniform_carries_the_lightnesses() {
        let uniform = theme_uniform(vv_core::theme::THEME);
        let paper = vv_core::theme::THEME.paper_uniform();
        let ink = vv_core::theme::THEME.ink_uniform();
        assert_eq!(uniform[..4], ink);
        assert_eq!(uniform[4..8], paper);
        assert_eq!(uniform[8], 1.0);
        assert_eq!(
            uniform[9],
            if vv_core::theme::ADJUST_LIGHTNESS {
                1.0
            } else {
                0.0
            }
        );
    }

    /// A textured instance normalizes its source rect to the texture.
    #[test]
    fn a_textured_instance_normalizes_its_source() {
        let quad = Quad::rect(dim::rect(0.0, 0.0, 10.0, 20.0));
        let inst = QuadInstance::textured(
            quad,
            dim::rect(5.0, 10.0, 20.0, 40.0),
            (40, 80),
            Color::WHITE,
        );
        assert_eq!(inst.src, [0.125, 0.125, 0.625, 0.625]);
        assert_eq!(inst.p[0], [0.0, 0.0]);
        assert_eq!(inst.p[2], [10.0, 20.0]);
        assert_eq!(inst.tint, [1.0, 1.0, 1.0, 1.0]);
    }

    /// A ring covers every point of its outline once and the rest none.
    ///
    /// A double coat of one opaque color is invisible, and a double coat of a
    /// translucent one darkens every corner of the ring. The grid's two-tone
    /// ring relies on the tiling for the same reason: a band drawn twice would
    /// pour one tone over the other at each corner.
    #[test]
    fn a_ring_covers_its_outline_once() {
        /// The corners of an axis-aligned quad as `min_x, min_y, max_x, max_y`.
        fn bounds(quad: &Quad) -> (f32, f32, f32, f32) {
            (quad.p[0].x, quad.p[0].y, quad.p[2].x, quad.p[2].y)
        }
        fn covers(quad: &Quad, x: f32, y: f32) -> bool {
            let (x0, y0, x1, y1) = bounds(quad);
            x0 <= x && x <= x1 && y0 <= y && y <= y1
        }
        let rect = dim::rect(8.0, 8.0, 32.0, 32.0);
        let bands = ring(rect, 8.0);
        for x in 0..49 {
            for y in 0..49 {
                let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                let hits = bands.iter().filter(|band| covers(band, x, y)).count();
                // The same closed bounds as `covers`, so a sample that landed
                // on an edge would still agree with it.
                let inside = (8.0..=40.0).contains(&x)
                    && (8.0..=40.0).contains(&y)
                    && !((16.0..=32.0).contains(&x) && (16.0..=32.0).contains(&y));
                assert_eq!(hits, usize::from(inside), "the point at {x}, {y}");
            }
        }
        // A ring thicker than the rect it outlines never draws past it.
        for band in ring(rect, 64.0) {
            let (x0, y0, x1, y1) = bounds(&band);
            assert!(x0 >= 8.0 && y0 >= 8.0 && x1 <= 40.0 && y1 <= 40.0, "inside");
        }
    }

    /// A solid instance covers the quad and keeps the tint as straight alpha.
    #[test]
    fn a_solid_instance_carries_the_tint() {
        let inst = QuadInstance::solid(
            Quad::rect(dim::rect(1.0, 2.0, 3.0, 4.0)),
            Color::new(0, 51, 255, 128),
        );
        assert_eq!(inst.src, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(inst.p[1], [4.0, 2.0]);
        assert!((inst.tint[2] - 1.0).abs() < 1e-6);
        assert!((inst.tint[3] - 128.0 / 255.0).abs() < 1e-6);
    }
}
