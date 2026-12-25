//! The content decode of a raster file.
//!
//! Dispatch reads the magic, never the file name: [`sign::detect`] names the
//! decoder, and this module runs it.
//! JPEG XL decodes with jxl-rs, JPEG with zune-jpeg, and every other common
//! format with the `image` crate.
//! [`measure_vector`] reads the declared size of a vector file without
//! painting it, so a cold grid cell knows the shape of a picture before its
//! decode lands.
//!
//! Every function here applies [`cap_texture_side`], so the buffer is
//! uploadable as it comes back, and it runs on a decode worker.

use std::path::Path;

use jxl::api::{
    AlphaMode, Event, JxlBitstreamInput, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer,
    JxlParallelRunner, JxlParallelRunnerFun, JxlPixelFormat, ProfileLevel,
};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use vv_core::dim::{ImgH, ImgW};
use vv_pixels::{DecodeError, DecodedImage, cap_texture_side};

use crate::{sign, svg};

/// The decoder options of a JPEG XL decode.
///
/// Level 5 rejects valid large images the viewer can still show, so the decoder
/// allows the Level 10 limits.
pub(crate) fn jxl_options() -> JxlDecoderOptions {
    let mut options = JxlDecoderOptions::default();
    options.max_profile_level = ProfileLevel::Main10;
    options.alpha_mode = AlphaMode::Unpremultiplied;
    options
}

/// The Rayon pool jxl-rs runs its parallel section decodes on.
struct RayonRunner;

impl JxlParallelRunner for RayonRunner {
    fn run(&mut self, num: usize, fun: &JxlParallelRunnerFun<'_>) -> jxl::error::Result<()> {
        (0..num).into_par_iter().try_for_each(fun)
    }

    fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

/// Convert a jxl-rs error into a decode error.
fn jxl_err(e: jxl::error::Error) -> DecodeError {
    DecodeError::Jxl(Box::new(e))
}

/// The error of a codestream that ends before its first frame completes.
fn jxl_truncated() -> DecodeError {
    DecodeError::Jxl(Box::new(std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "JPEG XL file ended before the frame was complete",
    )))
}

/// Decode a JPEG XL file with jxl-rs (pure Rust).
///
/// # Errors
///
/// The function errors when the file cannot be opened, when jxl-rs rejects the
/// codestream, and when the codestream ends before the first frame completes.
#[must_use = "a decode that nobody reads only costs time"]
pub fn decode_jxl(path: &Path) -> Result<DecodedImage, DecodeError> {
    let file = std::fs::File::open(path)?;
    // SAFETY: the decode only reads the map, and the file stays open while the
    // map is alive.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    decode_jxl_input(&map[..])
}

/// Decode a JPEG XL codestream that lives in memory.
///
/// # Errors
///
/// The function errors when jxl-rs rejects the codestream or when it ends
/// before the first frame completes.
#[must_use = "a decode that nobody reads only costs time"]
pub fn decode_jxl_bytes(data: &[u8]) -> Result<DecodedImage, DecodeError> {
    decode_jxl_input(data)
}

/// Allocate an RGBA8 frame buffer for `width` x `height`, or fail cleanly.
fn jxl_pixels(width: usize, height: usize) -> Result<Vec<u8>, DecodeError> {
    let len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or(DecodeError::TooLarge)?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(len)
        .map_err(|_| DecodeError::TooLarge)?;
    pixels.resize(len, 0);
    Ok(pixels)
}

/// Decode the first frame of a JPEG XL stream into RGBA8.
fn decode_jxl_input(mut input: impl JxlBitstreamInput) -> Result<DecodedImage, DecodeError> {
    let mut decoder = JxlDecoder::new(jxl_options());
    let (width, height, extra_channels) = loop {
        match decoder.process(&mut input, None, None).map_err(jxl_err)? {
            Event::BasicInfo => {
                let info = decoder.basic_info().expect("BasicInfo sets basic_info");
                break (info.size.0, info.size.1, info.extra_channels.len());
            }
            Event::NeedMoreInput { .. } => {
                let remaining = input
                    .available_bytes()
                    .map_err(|e| DecodeError::Jxl(Box::new(e)))?;
                if remaining == 0 {
                    return Err(jxl_truncated());
                }
            }
            Event::FrameHeader | Event::FrameComplete { .. } | Event::Complete => {}
        }
    };

    decoder
        .set_pixel_format(JxlPixelFormat::rgba8(extra_channels))
        .map_err(jxl_err)?;
    let mut pixels = jxl_pixels(width, height)?;
    let mut runner = RayonRunner;
    let mut frame_complete = false;
    loop {
        let mut bufs = [JxlOutputBuffer::new(&mut pixels, height, width * 4)];
        match decoder
            .process(&mut input, Some(&mut bufs), Some(&mut runner))
            .map_err(jxl_err)?
        {
            Event::FrameComplete { .. } => {
                frame_complete = true;
                break;
            }
            Event::Complete => break,
            Event::NeedMoreInput { .. } => {
                let remaining = input
                    .available_bytes()
                    .map_err(|e| DecodeError::Jxl(Box::new(e)))?;
                if remaining == 0 {
                    return Err(jxl_truncated());
                }
            }
            Event::BasicInfo | Event::FrameHeader => {}
        }
    }
    if !frame_complete {
        return Err(jxl_truncated());
    }

    Ok(cap_texture_side(DecodedImage::from_exact(
        ImgW::new(width as u32),
        ImgH::new(height as u32),
        pixels,
    )))
}

/// Decode non-JPEG common formats (PNG, WebP, ...) with the `image` crate.
///
/// # Errors
///
/// The function errors when the file cannot be opened and when the `image`
/// decoder rejects the bytes.
pub fn decode_common(path: &Path) -> Result<DecodedImage, DecodeError> {
    let rgba = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?
        .into_rgba8();
    Ok(capped_rgba(rgba))
}

/// Decode a common format that lives in memory.
///
/// # Errors
///
/// The function errors when the `image` decoder rejects the bytes.
#[must_use = "a decode that nobody reads only costs time"]
pub fn decode_common_bytes(data: &[u8]) -> Result<DecodedImage, DecodeError> {
    Ok(capped_rgba(image::load_from_memory(data)?.into_rgba8()))
}

/// Wrap a decoded RGBA buffer, capped to the uploadable side.
fn capped_rgba(rgba: image::RgbaImage) -> DecodedImage {
    let (width, height) = rgba.dimensions();
    cap_texture_side(DecodedImage::from_exact(
        ImgW::new(width),
        ImgH::new(height),
        rgba.into_raw(),
    ))
}

/// Decode a non-vector file with the decoder that [`sign::detect`] named.
///
/// # Errors
///
/// The function errors when the decoder of the named format rejects the file.
pub fn decode_raster(path: &Path, format: sign::Format) -> Result<DecodedImage, DecodeError> {
    decode_raster_at(path, format, None)
}

/// Decode a raster file, asking a JPEG for reduced-IDCT output that still
/// covers `target`.
///
/// The target is the pixel size the caller will show; every other decoder
/// ignores it and decodes in full.
///
/// # Errors
///
/// The function errors when the decoder of the named format rejects the file.
pub(crate) fn decode_raster_at(
    path: &Path,
    format: sign::Format,
    target: Option<(ImgW, ImgH)>,
) -> Result<DecodedImage, DecodeError> {
    match format {
        sign::Format::Jxl => decode_jxl(path),
        sign::Format::Jpeg => crate::jpeg::decode_file(path, target),
        sign::Format::Common => decode_common(path),
    }
}

/// Decode raster bytes with the decoder that [`sign::detect_bytes`] named.
///
/// # Errors
///
/// The function errors when the decoder of the named format rejects the bytes.
pub fn decode_raster_bytes(data: &[u8], format: sign::Format) -> Result<DecodedImage, DecodeError> {
    match format {
        sign::Format::Jxl => decode_jxl_bytes(data),
        sign::Format::Jpeg => crate::jpeg::decode_bytes(data),
        sign::Format::Common => decode_common_bytes(data),
    }
}

/// The source size of a vector file, measured without painting it.
///
/// The placeholder pass runs this on a cache miss, so a cold grid cell knows
/// the shape of the picture before its decode lands.
/// A raster format answers None, because its decode reports the size with the
/// pixels.
#[must_use]
pub fn measure_vector(path: &Path) -> Option<(ImgW, ImgH)> {
    if !svg::sniff(path) {
        return None;
    }
    svg::measure(path).ok()
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::test_jxl::{GRAY_ALPHA_JXL, RGB_ALPHA_JXL, RGB_JXL};

    const RGB_PIXELS: [[u8; 4]; 48] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
        [128, 64, 32, 255],
        [10, 20, 30, 255],
        [200, 100, 50, 255],
        [50, 100, 200, 255],
        [1, 2, 3, 255],
        [250, 250, 250, 255],
        [100, 150, 200, 255],
        [30, 60, 90, 255],
        [255, 128, 0, 255],
        [0, 128, 255, 255],
        [128, 128, 128, 255],
        [64, 32, 16, 255],
        [16, 32, 64, 255],
        [240, 10, 120, 255],
        [120, 240, 10, 255],
        [10, 120, 240, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [127, 127, 127, 255],
        [63, 191, 255, 255],
        [191, 63, 255, 255],
        [255, 191, 63, 255],
        [200, 30, 30, 255],
        [30, 200, 30, 255],
        [30, 30, 200, 255],
        [220, 220, 30, 255],
        [220, 30, 220, 255],
        [30, 220, 220, 255],
        [90, 90, 90, 255],
        [180, 180, 180, 255],
        [45, 135, 225, 255],
        [225, 45, 135, 255],
        [135, 225, 45, 255],
        [75, 25, 125, 255],
        [12, 34, 56, 255],
        [78, 90, 123, 255],
        [200, 150, 100, 255],
        [100, 150, 200, 255],
        [255, 254, 253, 255],
        [2, 1, 0, 255],
    ];

    #[test]
    fn decode_jxl_bytes_reads_lossless_rgb() {
        let img = decode_jxl_bytes(RGB_JXL).unwrap();
        assert_eq!((img.width(), img.height()), (ImgW::new(8), ImgH::new(6)));
        assert_eq!(img.as_rgba(), &RGB_PIXELS.concat()[..]);
    }

    #[test]
    fn decode_jxl_keeps_rgb_alpha() {
        let img = decode_jxl_bytes(RGB_ALPHA_JXL).unwrap();
        assert_eq!((img.width(), img.height()), (ImgW::new(4), ImgH::new(2)));
        let expected: [[u8; 4]; 8] = [
            [200, 10, 20, 128],
            [10, 200, 30, 64],
            [20, 30, 200, 255],
            [255, 255, 0, 0],
            [0, 0, 0, 1],
            [128, 128, 128, 200],
            [50, 100, 150, 100],
            [250, 5, 250, 250],
        ];
        assert_eq!(img.as_rgba(), &expected.concat()[..]);
    }

    #[test]
    fn decode_jxl_replicates_gray_and_takes_alpha() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("gray_alpha.jxl");
        std::fs::write(&path, GRAY_ALPHA_JXL).unwrap();
        let img = decode_jxl(&path).unwrap();
        assert_eq!((img.width(), img.height()), (ImgW::new(8), ImgH::new(6)));
        for (i, pixel) in img.as_rgba().as_chunks::<4>().0.iter().enumerate() {
            let gray = (i * 8 % 256) as u8;
            let alpha = (i * 53 + 17) as u8;
            assert_eq!(pixel, &[gray, gray, gray, alpha], "pixel {i}");
        }
    }

    #[test]
    fn decode_jxl_rejects_garbage_and_truncated_bytes() {
        assert!(decode_jxl_bytes(b"not really jxl").is_err());
        assert!(decode_jxl_bytes(&[0xff, 0x0a, 0x01, 0x02]).is_err());
        assert!(decode_jxl_bytes(&RGB_JXL[..RGB_JXL.len() / 2]).is_err());
        assert!(decode_jxl_bytes(&RGB_JXL[..RGB_JXL.len() - 8]).is_err());
    }

    #[test]
    fn decode_jxl_options_unpremultiply_alpha() {
        assert_eq!(jxl_options().alpha_mode, AlphaMode::Unpremultiplied);
    }

    #[test]
    fn jxl_pixels_rejects_an_overflow() {
        assert!(matches!(
            jxl_pixels(usize::MAX, 2),
            Err(DecodeError::TooLarge)
        ));
    }

    #[test]
    fn decode_raster_reads_a_png() {
        let dir = TempDir::new().unwrap();
        let dir = dir.path();
        let path = dir.join("img.png");
        image::DynamicImage::new_rgb8(3, 2).save(&path).unwrap();
        let decoded = decode_raster(&path, sign::Format::Common).unwrap();
        assert_eq!(decoded.width(), ImgW::new(3));
        assert_eq!(decoded.height(), ImgH::new(2));
        assert_eq!(decoded.as_rgba().len(), 3 * 2 * 4);
    }

    #[test]
    fn decode_raster_reads_a_jpeg() {
        let dir = TempDir::new().unwrap();
        let dir = dir.path();
        let path = dir.join("img.jpg");
        image::DynamicImage::new_rgb8(5, 4).save(&path).unwrap();
        let format = sign::detect(&path).unwrap().raster().unwrap();
        assert_eq!(format, sign::Format::Jpeg);
        let decoded = decode_raster(&path, format).unwrap();
        assert_eq!(decoded.width(), ImgW::new(5));
        assert_eq!(decoded.height(), ImgH::new(4));
        assert_eq!(decoded.as_rgba().len(), 5 * 4 * 4);
        assert_eq!(decoded.as_rgba()[3], 255, "JPEG pixels are opaque");
    }

    #[test]
    fn decode_raster_bytes_reads_a_jpeg() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("img.jpg");
        image::DynamicImage::new_rgb8(3, 2).save(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let format = sign::detect_bytes(&bytes).unwrap().raster().unwrap();
        assert_eq!(format, sign::Format::Jpeg);
        let decoded = decode_raster_bytes(&bytes, format).unwrap();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (ImgW::new(3), ImgH::new(2))
        );
        assert_eq!(decoded.as_rgba().len(), 3 * 2 * 4);
    }

    #[test]
    fn decode_raster_reads_webp() {
        let dir = TempDir::new().unwrap();
        let dir = dir.path();
        let path = dir.join("img.webp");
        image::DynamicImage::new_rgb8(5, 4)
            .save_with_format(&path, image::ImageFormat::WebP)
            .unwrap();
        let format = sign::detect(&path).unwrap().raster().unwrap();
        let decoded = decode_raster(&path, format).unwrap();
        assert_eq!(decoded.width(), ImgW::new(5));
        assert_eq!(decoded.height(), ImgH::new(4));
        assert_eq!(decoded.as_rgba().len(), 5 * 4 * 4);
    }

    #[test]
    fn decode_raster_reads_grid_filter_formats() {
        // Every format `grid.rs::is_image_path` accepts must decode: the
        // filter and the image-crate features stay in sync.
        let dir = TempDir::new().unwrap();
        let dir = dir.path();
        for (ext, format) in [
            ("bmp", image::ImageFormat::Bmp),
            ("gif", image::ImageFormat::Gif),
            ("tga", image::ImageFormat::Tga),
            ("tif", image::ImageFormat::Tiff),
        ] {
            let path = dir.join(format!("img.{ext}"));
            image::DynamicImage::new_rgb8(4, 2)
                .save_with_format(&path, format)
                .unwrap_or_else(|e| panic!("encode {ext}: {e}"));
            let decoded = decode_raster(&path, sign::Format::Common)
                .unwrap_or_else(|e| panic!("decode {ext}: {e}"));
            assert_eq!(
                (decoded.width(), decoded.height()),
                (ImgW::new(4), ImgH::new(2)),
                "{ext}"
            );
            assert_eq!(decoded.as_rgba().len(), 4 * 2 * 4, "{ext}");
        }
    }

    #[test]
    fn decode_raster_fails_cleanly_on_garbage() {
        let dir = TempDir::new().unwrap();
        let dir = dir.path();
        let path = dir.join("x.png");
        std::fs::write(&path, b"garbage").unwrap();
        assert!(decode_raster(&path, sign::Format::Common).is_err());
    }
}
