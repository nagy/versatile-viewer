//! The window's GPU stack: instance, adapter, device, queue and swapchain.
//!
//! The module owns every `wgpu` object that outlives one frame, so no view code
//! ever names an `Instance`, an `Adapter` or a `SurfaceConfiguration`.
//!
//! The swapchain takes a non-sRGB format when the adapter offers one, so the
//! bytes a decoder writes reach the screen unchanged.

use std::sync::{Arc, OnceLock};

use derive_more::{Display, Error, From};
use winit::window::Window;

/// How the swapchain hands a frame to the compositor.
///
/// The default is `Mailbox` when the surface offers it: frames still reach the
/// screen on refresh, but a newer frame replaces a waiting one, so pointer
/// tracking never trails by a queued frame. `Fifo` is the fallback every Vulkan
/// surface offers. `VV_PRESENT` picks another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Present {
    /// One image per refresh, from a queue. Classic vsync, never tears.
    Fifo,
    /// Adaptive vsync: a late frame does not force a repeat.
    FifoRelaxed,
    /// The newest image replaces a waiting one.
    #[default]
    Mailbox,
    /// No wait at all. Always tears.
    Immediate,
}

impl Present {
    /// Read `VV_PRESENT`, where an unset or unknown value answers the default.
    #[must_use]
    pub fn from_env() -> Self {
        let Ok(value) = std::env::var("VV_PRESENT") else {
            return Self::default();
        };
        match value.as_str() {
            "fifo" | "vsync" => Self::Fifo,
            "relaxed" => Self::FifoRelaxed,
            "mailbox" => Self::Mailbox,
            "immediate" => Self::Immediate,
            _ => Self::default(),
        }
    }

    #[must_use]
    fn mode(self) -> wgpu::PresentMode {
        match self {
            Self::Fifo => wgpu::PresentMode::Fifo,
            Self::FifoRelaxed => wgpu::PresentMode::FifoRelaxed,
            Self::Mailbox => wgpu::PresentMode::Mailbox,
            Self::Immediate => wgpu::PresentMode::Immediate,
        }
    }
}

/// The frames the swapchain may queue, on top of the one on screen.
///
/// One keeps the classic double buffer: the picture trails the pointer by about
/// one frame.
pub const DEFAULT_LATENCY: u32 = 1;

/// What the boundary decides about the GPU stack.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuSettings {
    pub present: Present,
    /// The swapchain image count minus one.
    pub latency: u32,
}

/// Why the GPU stack did not come up.
#[derive(Debug, Display, Error, From)]
pub enum GpuError {
    #[display("cannot create a surface: {_0}")]
    Surface(#[from] wgpu::CreateSurfaceError),
    #[display("no adapter answered: {_0}")]
    Adapter(#[from] wgpu::RequestAdapterError),
    #[display("no device: {_0}")]
    Device(#[from] wgpu::RequestDeviceError),
    /// The adapter offers no swapchain for this surface.
    #[display("the adapter cannot draw to this window")]
    Swapchain,
}

/// Why no frame came out of the swapchain.
///
/// The caller skips the frame, and an `Outdated` or `Lost` asks it to configure
/// the swapchain again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, Error)]
pub enum FrameError {
    #[display("the surface timed out")]
    Timeout,
    #[display("the window is occluded")]
    Occluded,
    #[display("the swapchain is outdated")]
    Outdated,
    #[display("the surface was lost")]
    Lost,
    #[display("a validation error interrupted the acquire")]
    Validation,
}

impl FrameError {
    /// Does the swapchain need a new configuration before the next acquire?
    #[must_use]
    pub fn needs_reconfigure(self) -> bool {
        matches!(self, Self::Outdated | Self::Lost)
    }
}

/// The device, the queue and the configured swapchain.
pub struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    max_texture_side: u32,
    present: wgpu::PresentMode,
    /// Why the device died, when it did.
    ///
    /// A driver reset, an OOM reset or a validation failure takes the whole
    /// device down and every later submit fails, so the frame loop stops with
    /// this reason instead of drawing nothing forever. A `destroy` is not a
    /// loss: the process is on its way out.
    lost: Arc<OnceLock<String>>,
}

impl Gpu {
    /// Bring the whole GPU stack up from scratch.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] when the window carries no surface, no adapter
    /// answers, the adapter opens no device, or the adapter offers no
    /// swapchain for this surface.
    pub fn new(window: &Arc<Window>, settings: GpuSettings) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: wgpu::InstanceFlags::empty(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = instance.create_surface(Arc::clone(window))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let max_texture_side = adapter.limits().max_texture_dimension_2d;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vv"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                ..Default::default()
            }))?;
        let lost = Arc::new(OnceLock::new());
        let lost_flag = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            if reason == wgpu::DeviceLostReason::Destroyed {
                return;
            }
            let _ = lost_flag.set(message);
        });

        let caps = surface.get_capabilities(&adapter);
        let format = pick_format(&caps.formats);
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or(GpuError::Swapchain)?;
        config.format = format;
        // A mode the surface does not list cannot be configured, so an
        // unsupported `VV_PRESENT` falls back to the one every surface has.
        let wanted = settings.present.mode();
        config.present_mode = if caps.present_modes.contains(&wanted) {
            wanted
        } else {
            tracing::warn!(wanted = ?wanted, "present mode unsupported, using Fifo");
            wgpu::PresentMode::Fifo
        };
        config.desired_maximum_frame_latency = settings.latency.max(1);
        // A host that composites a picture of its own copies it in, so the image
        // accepts a copy as well as a render pass.
        config.usage |= wgpu::TextureUsages::COPY_DST;
        surface.configure(&device, &config);
        let present = config.present_mode;

        tracing::info!(
            backend = ?info.backend,
            adapter = %info.name,
            device_type = ?info.device_type,
            driver = %info.driver,
            driver_info = %info.driver_info,
            format = ?format,
            srgb = format.is_srgb(),
            present = ?config.present_mode,
            latency = config.desired_maximum_frame_latency,
            max_texture = max_texture_side,
            "gpu stack"
        );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            max_texture_side,
            present,
            lost,
        })
    }

    /// The logical device, for creating pipelines, buffers and textures.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue, which carries uploads and submits.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The swapchain size, in physical pixels.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// The swapchain format the pipeline must target.
    #[must_use]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// The present mode in use.
    #[must_use]
    pub fn present(&self) -> wgpu::PresentMode {
        self.present
    }

    /// The largest texture side this adapter takes.
    ///
    /// [`crate::MAX_TEXTURE_SIDE`] stays the decode policy, so a picture decodes
    /// to the same size on every host; the upload clamps to this limit.
    #[must_use]
    pub fn max_texture_side(&self) -> u32 {
        self.max_texture_side
    }

    /// The reason the device died, when it did.
    ///
    /// A lost device cannot draw again: every resource of it is gone.
    #[must_use]
    pub fn lost_reason(&self) -> Option<&str> {
        self.lost.get().map(String::as_str)
    }

    /// Resize the swapchain to the window's new pixel pair.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if (width, height) == (self.config.width, self.config.height) {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Configure the swapchain again after a surface error.
    pub fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    /// Take the next frame out of the swapchain.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError`] when the surface is occluded, outdated, lost or
    /// still busy, which the caller answers by skipping the frame.
    pub fn acquire(&self) -> Result<wgpu::SurfaceTexture, FrameError> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(frame),
            wgpu::CurrentSurfaceTexture::Timeout => Err(FrameError::Timeout),
            wgpu::CurrentSurfaceTexture::Occluded => Err(FrameError::Occluded),
            wgpu::CurrentSurfaceTexture::Outdated => Err(FrameError::Outdated),
            wgpu::CurrentSurfaceTexture::Lost => Err(FrameError::Lost),
            wgpu::CurrentSurfaceTexture::Validation => Err(FrameError::Validation),
        }
    }
}

/// Pick a non-sRGB swapchain format that the surface offers.
///
/// `Bgra8Unorm` is the byte order of the usual X11 surface, `Rgba8Unorm` its
/// portable fallback, and an sRGB-only surface keeps its first format.
fn pick_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    let wanted = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    for format in wanted {
        if formats.contains(&format) {
            return format;
        }
    }
    formats
        .first()
        .copied()
        .unwrap_or(wgpu::TextureFormat::Bgra8Unorm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_linear_format_wins() {
        let formats = [
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        assert_eq!(pick_format(&formats), wgpu::TextureFormat::Bgra8Unorm);
    }

    #[test]
    fn an_srgb_only_surface_keeps_its_format() {
        let formats = [wgpu::TextureFormat::Bgra8UnormSrgb];
        assert_eq!(pick_format(&formats), wgpu::TextureFormat::Bgra8UnormSrgb);
    }

    #[test]
    fn the_default_present_mode_is_mailbox() {
        assert_eq!(Present::default(), Present::Mailbox);
        assert_eq!(Present::default().mode(), wgpu::PresentMode::Mailbox);
    }

    #[test]
    fn only_a_stale_surface_needs_reconfiguring() {
        assert!(FrameError::Outdated.needs_reconfigure());
        assert!(FrameError::Lost.needs_reconfigure());
        assert!(!FrameError::Timeout.needs_reconfigure());
        assert!(!FrameError::Occluded.needs_reconfigure());
        assert!(!FrameError::Validation.needs_reconfigure());
    }

    #[test]
    fn the_latency_floor_is_one() {
        assert_eq!(DEFAULT_LATENCY, 1);
    }
}
