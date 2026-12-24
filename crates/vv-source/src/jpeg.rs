//! JPEG decode with `zune-jpeg`, including reduced-IDCT output.
//!
//! `image`'s JPEG decoder reads the whole encoded file into a `Vec` for the
//! header sniff and again for the decode, then converts every JPEG to RGB8
//! before the caller turns it into RGBA8.
//! This module maps the file for a zero-copy slice reader, reads the header
//! with the decoder that knows the format, and decodes straight to RGBA8 into
//! a buffer sized from the decoder.
//! A render that will downscale picks the smallest reduced-IDCT ratio whose
//! output still covers the requested pixels, so a grid thumbnail never
//! reconstructs the full frame it drops immediately.

use std::{fs::File, path::Path};

use vv_core::dim::{ImgH, ImgW};
use vv_pixels::{DecodeError, DecodedImage, cap_texture_side};
use zune_jpeg::{
    JpegDecoder, JpegScale,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

/// The natural size of a JPEG file, read from its header only.
///
/// # Errors
///
/// The function errors when the file cannot be read or mapped, and when the
/// header carries no usable dimensions.
pub(crate) fn dimensions(path: &Path) -> Result<(ImgW, ImgH), DecodeError> {
    let map = map(path)?;
    dimensions_slice(&map)
}

/// The natural size of JPEG bytes already in memory, read from the header.
///
/// # Errors
///
/// The function errors when the header carries no usable dimensions.
pub(crate) fn dimensions_bytes(data: &[u8]) -> Result<(ImgW, ImgH), DecodeError> {
    dimensions_slice(data)
}

fn dimensions_slice(data: &[u8]) -> Result<(ImgW, ImgH), DecodeError> {
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options(ColorSpace::RGB));
    decoder.decode_headers().map_err(jpeg_error)?;
    let (width, height) = decoder.dimensions().ok_or_else(missing_geometry)?;
    Ok((ImgW::new(width as u32), ImgH::new(height as u32)))
}

/// Decode a JPEG file to RGBA8.
///
/// When `target` is set, a reduced-IDCT ratio that still covers the target is
/// used; otherwise the full frame decodes.
///
/// # Errors
///
/// The function errors when the file cannot be read or mapped, and when the
/// decoder rejects the bytes.
pub(crate) fn decode_file(
    path: &Path,
    target: Option<(ImgW, ImgH)>,
) -> Result<DecodedImage, DecodeError> {
    let map = map(path)?;
    decode_slice(&map, target)
}

/// Decode JPEG bytes already in memory to RGBA8 at full size.
///
/// # Errors
///
/// The function errors when the decoder rejects the bytes.
pub(crate) fn decode_bytes(data: &[u8]) -> Result<DecodedImage, DecodeError> {
    decode_slice(data, None)
}

fn decode_slice(data: &[u8], target: Option<(ImgW, ImgH)>) -> Result<DecodedImage, DecodeError> {
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options(ColorSpace::RGBA));
    decoder.decode_headers().map_err(jpeg_error)?;
    let (coded_w, coded_h) = decoder.dimensions().ok_or_else(missing_geometry)?;
    // RGB input has no RGB -> RGBA conversion in zune-jpeg, so decode those
    // to RGB and add the opaque alpha here; every other input converts
    // straight to RGBA.
    let output = if decoder.input_colorspace() == Some(ColorSpace::RGB) {
        decoder.set_options(options(ColorSpace::RGB));
        ColorSpace::RGB
    } else {
        ColorSpace::RGBA
    };
    // Lossless and DNL frames have no reduced geometry, so they fall back to
    // the full decode.
    let reduced = target.and_then(|(tw, th)| {
        let scale = scale_for(coded_w, coded_h, (tw.raw() as usize, th.raw() as usize))?;
        let (width, height) = decoder.scaled_dimensions(scale)?;
        Some((scale, width, height))
    });
    let (width, height, size, scale) = if let Some((scale, width, height)) = reduced {
        let size = decoder
            .scaled_output_buffer_size(scale)
            .ok_or_else(missing_geometry)?;
        (width, height, size, Some(scale))
    } else {
        let size = decoder.output_buffer_size().ok_or_else(missing_geometry)?;
        (coded_w, coded_h, size, None)
    };
    check_budget(width, height)?;
    let mut pixels = allocate(size)?;
    match scale {
        Some(scale) => decoder.decode_scaled_into(scale, &mut pixels),
        None => decoder.decode_into(&mut pixels),
    }
    .map_err(jpeg_error)?;
    let pixels = if output == ColorSpace::RGB {
        rgb_to_rgba(&pixels, width, height)
    } else {
        pixels
    };
    let image = DecodedImage::from_exact(ImgW::new(width as u32), ImgH::new(height as u32), pixels);
    Ok(cap_texture_side(image))
}

/// The smallest reduced-IDCT ratio whose output still covers `target`.
///
/// `None` means no reduced ratio covers the target, so the frame decodes at
/// full size.
fn scale_for(width: usize, height: usize, target: (usize, usize)) -> Option<JpegScale> {
    const SCALES: [(usize, JpegScale); 7] = [
        (1, JpegScale::Eighth),
        (2, JpegScale::Quarter),
        (3, JpegScale::ThreeEighths),
        (4, JpegScale::Half),
        (5, JpegScale::FiveEighths),
        (6, JpegScale::ThreeQuarters),
        (7, JpegScale::SevenEighths),
    ];
    if target.0 >= width && target.1 >= height {
        return None;
    }
    SCALES.into_iter().find_map(|(n, scale)| {
        let w = (width * n).div_ceil(8);
        let h = (height * n).div_ceil(8);
        (w >= target.0 && h >= target.1).then_some(scale)
    })
}

fn options(out: ColorSpace) -> DecoderOptions {
    DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX)
        .jpeg_set_out_colorspace(out)
}

/// The pixel budget of one decoded JPEG.
///
/// `image`'s default JPEG decode limit was 512 MiB of RGB samples; this keeps
/// that limit for the RGBA frame, so a corrupt or hostile header cannot turn
/// into a multi-gigabyte allocation.
const MAX_DECODE_PIXELS: usize = (512 * 1024 * 1024) / 3;

fn check_budget(width: usize, height: usize) -> Result<(), DecodeError> {
    let pixels = width.checked_mul(height).ok_or_else(too_large)?;
    if pixels > MAX_DECODE_PIXELS {
        return Err(too_large());
    }
    Ok(())
}

fn allocate(size: usize) -> Result<Vec<u8>, DecodeError> {
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(size)
        .map_err(|err| DecodeError::Jpeg(Box::new(err)))?;
    pixels.resize(size, 0);
    Ok(pixels)
}

fn rgb_to_rgba(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    let (dst, _) = rgba.as_chunks_mut::<4>();
    let (src, _) = rgb.as_chunks::<3>();
    for (pixel, rgb) in dst.iter_mut().zip(src) {
        pixel[..3].copy_from_slice(rgb);
        pixel[3] = 255;
    }
    rgba
}

fn map(path: &Path) -> Result<memmap2::Mmap, DecodeError> {
    let file = File::open(path)?;
    // SAFETY: the decoder only reads the map, and the file behind it stays
    // open for the length of the call. A file rewritten under the map faults,
    // the same contract the streaming JXL loader keeps.
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}

fn jpeg_error(err: zune_jpeg::errors::DecodeErrors) -> DecodeError {
    DecodeError::Jpeg(Box::new(err))
}

fn missing_geometry() -> DecodeError {
    DecodeError::Jpeg(Box::new(zune_jpeg::errors::DecodeErrors::FormatStatic(
        "JPEG header carries no usable dimensions",
    )))
}

fn too_large() -> DecodeError {
    DecodeError::Jpeg(Box::new(zune_jpeg::errors::DecodeErrors::FormatStatic(
        "JPEG frame exceeds the decode pixel budget",
    )))
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    /// A 400 x 200 JPEG whose left half is red and right half is blue.
    fn halves(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("halves.jpg");
        let img = image::RgbImage::from_fn(400, 200, |x, _| {
            if x < 200 {
                image::Rgb([220, 20, 20])
            } else {
                image::Rgb([20, 20, 220])
            }
        });
        image::DynamicImage::ImageRgb8(img).save(&path).unwrap();
        path
    }

    /// The same JPEG with its JFIF marker stripped and its component ids named
    /// `R`, `G` and `B`, so zune-jpeg resolves the input as RGB.
    fn rgb_halves(dir: &Path) -> std::path::PathBuf {
        let source = halves(dir);
        let data = std::fs::read(&source).unwrap();
        let rgb = dir.join("rgb.jpg");
        std::fs::write(&rgb, as_rgb_colorspace(&data)).unwrap();
        rgb
    }

    fn as_rgb_colorspace(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len());
        out.extend_from_slice(&data[..2]);
        let mut i = 2;
        while i < data.len() {
            assert_eq!(data[i], 0xff);
            let mut j = i;
            while data[j] == 0xff {
                j += 1;
            }
            let marker = data[j];
            if marker == 0xd9 {
                out.extend_from_slice(&data[i..=j]);
                break;
            }
            let length = usize::from(u16::from_be_bytes([data[j + 1], data[j + 2]]));
            if marker == 0xe0 {
                i = j + 1 + length;
                continue;
            }
            let end = j + 1 + length;
            let mut segment = data[i..end].to_vec();
            let marker_start = j - i + 1;
            let rename = |id: u8| match id {
                1 => b'R',
                2 => b'G',
                3 => b'B',
                other => other,
            };
            if marker == 0xda {
                let count = usize::from(segment[marker_start + 2]);
                for k in 0..count {
                    let at = marker_start + 3 + k * 2;
                    segment[at] = rename(segment[at]);
                }
                out.extend_from_slice(&segment);
                out.extend_from_slice(&data[end..]);
                break;
            }
            if matches!(marker, 0xc0..=0xc2) {
                let count = usize::from(segment[marker_start + 7]);
                for k in 0..count {
                    let at = marker_start + 8 + k * 3;
                    segment[at] = rename(segment[at]);
                }
            }
            out.extend_from_slice(&segment);
            i = end;
        }
        out
    }

    #[test]
    fn decode_file_reads_rgb_colorspace_jpeg() {
        let dir = TempDir::new().unwrap();
        let path = rgb_halves(dir.path());
        let full = decode_file(&path, None).unwrap();
        let old = image::ImageReader::open(&path)
            .unwrap()
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap()
            .into_rgba8();
        assert_eq!(full.as_rgba(), old.as_raw().as_slice());
        let thumb = decode_file(&path, Some((ImgW::new(100), ImgH::new(50)))).unwrap();
        assert_eq!(
            (thumb.width(), thumb.height()),
            (ImgW::new(100), ImgH::new(50))
        );
        let reference = crate::resample_rgba(full.as_rgba(), 400, 200, 100, 50);
        let pixel = &thumb.as_rgba()[..4];
        let expected = &reference[..4];
        assert!(
            pixel
                .iter()
                .zip(expected)
                .all(|(got, want)| got.abs_diff(*want) <= 40),
            "reduced RGB pixel {pixel:?} stays near {expected:?}"
        );
    }

    #[test]
    fn decode_budget_keeps_the_image_limit() {
        assert!(check_budget(8000, 6000).is_ok());
        assert!(check_budget(65_535, 65_535).is_err());
    }

    #[test]
    fn decode_file_reduces_to_the_target_scale() {
        let dir = TempDir::new().unwrap();
        let path = halves(dir.path());
        let full = decode_file(&path, None).unwrap();
        assert_eq!(
            (full.width(), full.height()),
            (ImgW::new(400), ImgH::new(200))
        );
        let thumb = decode_file(&path, Some((ImgW::new(100), ImgH::new(50)))).unwrap();
        assert_eq!(
            (thumb.width(), thumb.height()),
            (ImgW::new(100), ImgH::new(50))
        );
        let left = &thumb.as_rgba()[..4];
        let right = &thumb.as_rgba()[thumb.as_rgba().len() - 4..];
        assert!(left[0] > 160 && left[2] < 80, "left pixel is red: {left:?}");
        assert!(
            right[2] > 160 && right[0] < 80,
            "right pixel is blue: {right:?}"
        );
        assert_eq!(left[3], 255);
    }

    #[test]
    fn reduced_scale_covers_the_thumbnail_target() {
        assert_eq!(scale_for(4000, 3000, (256, 192)), Some(JpegScale::Eighth));
        assert_eq!(
            scale_for(1000, 800, (256, 205)),
            Some(JpegScale::ThreeEighths)
        );
        assert_eq!(
            scale_for(320, 240, (256, 192)),
            Some(JpegScale::SevenEighths)
        );
        assert_eq!(scale_for(1000, 800, (900, 720)), None);
        assert_eq!(scale_for(400, 200, (400, 200)), None);
        assert_eq!(scale_for(8, 8, (1, 1)), Some(JpegScale::Eighth));
    }
}
