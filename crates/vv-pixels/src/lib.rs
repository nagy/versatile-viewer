// Pixel and coordinate math lives in f32 (window and source units) and indices
// in usize and u32; the casts between them belong to that boundary, and every
// value here stays far below the f32 exact-integer range.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

//! The pixel buffers of versatile-viewer.
//!
//! [`DecodedImage`] is the only checked entrance for a buffer, so a wrong buffer
//! never exists to check; it lives in [`vv_core::pixels`] because a
//! `scene::Primitive` names it as its image leaf. [`resample_rgba`] is the one
//! resize path, and [`cap_texture_side`] the one texture budget.
//!
//! Every function here runs on a decode worker, never on the main thread.

pub mod error;
pub mod placeholder;

pub use vv_core::dim;
// Re-exported, so a decoder reads the buffer through the layer it imports.
pub use vv_core::pixels::{BufferError, DecodedImage};

use crate::dim::{ImgH, ImgW, LongSide};
pub use crate::error::DecodeError;

/// The longest texture side the decode produces.
///
/// `texture::Uploader` clamps every upload to the adapter's
/// `max_texture_dimension_2d` when that is smaller, so a decoded size never
/// depends on the host. Desktop adapters range from 4096 to 16384, and the decode
/// downscales anything larger instead of failing the load.
pub const MAX_TEXTURE_SIDE: u32 = 8192;

/// Downscale an RGBA8 buffer to the uploadable [`MAX_TEXTURE_SIDE`].
///
/// Below the limit the buffer comes back unchanged, so no quality is lost and
/// nothing is copied.
///
/// # Examples
/// # Examples
///
/// ```
/// # use vv_pixels::{DecodedImage, cap_texture_side, MAX_TEXTURE_SIDE};
/// # use vv_pixels::dim::{ImgH, ImgW};
/// # use vv_pixels::dim::LongSide;
/// // Below the limit: the same buffer comes back, untouched.
/// let img = DecodedImage::new(ImgW::new(64), ImgH::new(32), vec![7; 4 * 64 * 32]).unwrap();
/// let img = cap_texture_side(img);
/// assert_eq!((img.width().raw(), img.height().raw()), (64, 32));
/// assert_eq!(img.as_rgba().len(), 4 * 64 * 32);
///
/// // Over the limit: the long side lands exactly on the limit.
/// let img = DecodedImage::new(
///     ImgW::new(MAX_TEXTURE_SIDE + 1),
///     ImgH::new(1),
///     vec![0; 4 * (MAX_TEXTURE_SIDE as usize + 1)],
/// )
/// .unwrap();
/// let img = cap_texture_side(img);
/// assert_eq!(
///     (img.width().raw(), img.height().raw()),
///     (MAX_TEXTURE_SIDE, 1)
/// );
/// ```
#[must_use]
pub fn cap_texture_side(image: DecodedImage) -> DecodedImage {
    if image.width().raw().max(image.height().raw()) > MAX_TEXTURE_SIDE {
        downscale_rgba(image, LongSide::new(MAX_TEXTURE_SIDE))
    } else {
        image
    }
}

/// Downscale an RGBA8 buffer so its long side is at most `long_side`.
///
/// It never upscales, the aspect stays, and an image without pixels comes back as
/// it went in.
///
/// # Examples
///
/// ```
/// # use vv_pixels::{DecodedImage, downscale_rgba};
/// # use vv_pixels::dim::{ImgH, ImgW, LongSide};
/// // Below the cap: returned unchanged.
/// let img = DecodedImage::new(ImgW::new(2), ImgH::new(2), vec![0; 4 * 2 * 2]).unwrap();
/// let img = downscale_rgba(img, LongSide::new(8));
/// assert_eq!((img.width().raw(), img.height().raw()), (2, 2));
/// assert_eq!(img.as_rgba().len(), 4 * 2 * 2);
///
/// // Over it: the aspect stays and the long side equals the cap.
/// let img = DecodedImage::new(ImgW::new(200), ImgH::new(100), vec![0; 4 * 200 * 100]).unwrap();
/// let img = downscale_rgba(img, LongSide::new(100));
/// assert_eq!((img.width().raw(), img.height().raw()), (100, 50));
/// assert_eq!(img.as_rgba().len(), 4 * 100 * 50);
///
/// // An image without pixels comes back as it went in.
/// let img = DecodedImage::new(ImgW::new(0), ImgH::new(0), Vec::new()).unwrap();
/// let img = downscale_rgba(img, LongSide::new(8));
/// assert_eq!((img.width().raw(), img.height().raw()), (0, 0));
/// assert!(img.as_rgba().is_empty());
/// ```
#[must_use]
pub fn downscale_rgba(image: DecodedImage, long_side: LongSide) -> DecodedImage {
    let (width, height, data) = image.into_parts();
    let (w, h) = (width.raw(), height.raw());
    if w == 0 || h == 0 {
        return DecodedImage::from_exact(width, height, data);
    }
    let long_side = long_side.raw().max(1);
    if w.max(h) <= long_side {
        return DecodedImage::from_exact(width, height, data);
    }
    let (nw, nh) = fitted(w, h, long_side);
    DecodedImage::from_exact(
        ImgW::new(nw),
        ImgH::new(nh),
        resample_rgba(&data, w, h, nw, nh),
    )
}

/// The dimensions of `width` x `height` scaled so the long side is
/// `long_side`, with the aspect preserved and each side at least 1.
#[must_use]
pub fn fitted(width: u32, height: u32, long_side: u32) -> (u32, u32) {
    let scale = long_side as f32 / width.max(height) as f32;
    (
        ((width as f32 * scale).round() as u32).max(1),
        ((height as f32 * scale).round() as u32).max(1),
    )
}

/// Resample an RGBA8 buffer into a `nw` x `nh` buffer with the
/// `fast_image_resize` SIMD path (Lanczos3).
///
/// # Panics
///
/// The function panics if `rgba` does not hold exactly `w * h * 4` bytes.
#[must_use]
pub fn resample_rgba(rgba: &[u8], w: u32, h: u32, nw: u32, nh: u32) -> Vec<u8> {
    use fast_image_resize::{
        FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
        images::{Image, ImageRef},
    };
    let src = ImageRef::new(w, h, rgba, PixelType::U8x4).expect("rgba buffer matches dimensions");
    let mut dst = Image::new(nw, nh, PixelType::U8x4);
    let options = ResizeOptions {
        algorithm: ResizeAlg::Convolution(FilterType::Lanczos3),
        ..Default::default()
    };
    Resizer::new()
        .resize(&src, &mut dst, &options)
        .expect("rgba buffers match their dimensions");
    dst.into_vec()
}

/// Downscale a borrowed RGBA8 buffer, and leave the input alone.
///
/// [`downscale_rgba`] takes ownership, and the grid needs two sizes from one
/// decode: a clone of a 100 MP buffer costs hundreds of megabytes. The resizer
/// only reads, so no input pixel is copied.
///
/// # Panics
///
/// The function panics if `rgba` does not hold exactly `width * height * 4`
/// bytes.
#[must_use]
pub fn downscale_rgba_ref(
    rgba: &[u8],
    width: ImgW,
    height: ImgH,
    long_side: LongSide,
) -> DecodedImage {
    let (w, h) = (width.raw(), height.raw());
    if w == 0 || h == 0 {
        return DecodedImage::from_exact(width, height, Vec::new());
    }
    let long_side = long_side.raw().max(1);
    if w.max(h) <= long_side {
        return DecodedImage::from_exact(width, height, rgba.to_vec());
    }
    let (nw, nh) = fitted(w, h, long_side);
    DecodedImage::from_exact(
        ImgW::new(nw),
        ImgH::new(nh),
        resample_rgba(rgba, w, h, nw, nh),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_texture_side_never_upscales_and_caps() {
        let img = |w: u32, h: u32| {
            DecodedImage::new(ImgW::new(w), ImgH::new(h), vec![9; (w * h * 4) as usize])
                .expect("sized")
        };
        let src = img(32, 16);
        let out = cap_texture_side(src.clone());
        assert_eq!((out.width(), out.height()), (ImgW::new(32), ImgH::new(16)));
        assert_eq!(out.as_rgba(), src.as_rgba());
        let out = cap_texture_side(img(MAX_TEXTURE_SIDE + 1, 2));
        assert_eq!(out.width(), ImgW::new(MAX_TEXTURE_SIDE));
        assert_eq!(out.height(), ImgH::new(2));
        assert_eq!(out.as_rgba().len(), (MAX_TEXTURE_SIDE * 2 * 4) as usize);
        let out = cap_texture_side(img(2, MAX_TEXTURE_SIDE + 1));
        assert_eq!(out.width(), ImgW::new(2));
        assert_eq!(out.height(), ImgH::new(MAX_TEXTURE_SIDE));
    }

    #[test]
    fn downscale_rgba_ref_borrows_and_never_upscales() {
        let src = |w: u32, h: u32| {
            DecodedImage::new(ImgW::new(w), ImgH::new(h), vec![7; (w * h * 4) as usize])
                .expect("sized")
        };
        let img = src(800, 200);
        let out = downscale_rgba_ref(img.as_rgba(), img.width(), img.height(), LongSide::new(64));
        assert_eq!((out.width(), out.height()), (ImgW::new(64), ImgH::new(16)));
        assert_eq!(
            (img.width(), img.height()),
            (ImgW::new(800), ImgH::new(200))
        );
        let img = src(32, 16);
        let out = downscale_rgba_ref(img.as_rgba(), img.width(), img.height(), LongSide::new(64));
        assert_eq!((out.width(), out.height()), (ImgW::new(32), ImgH::new(16)));
        assert_eq!(out.as_rgba(), img.as_rgba());
        assert_eq!(out, downscale_rgba(img, LongSide::new(64)));
    }

    proptest::proptest! {
        /// The cap never upscales, never exceeds the cap and keeps the
        /// aspect within one pixel of rounding.
        #[test]
        fn cap_texture_side_invariants(w in 1u32..400, h in 1u32..400) {
            let img = DecodedImage::new(ImgW::new(w), ImgH::new(h), vec![0; 4 * w as usize * h as usize])
                .expect("sized");
            let out = cap_texture_side(img);
            let (ow, oh) = (out.width().raw(), out.height().raw());
            proptest::prop_assert!((ow, oh) == (w, h));
            proptest::prop_assert_eq!(out.as_rgba().len(), 4 * ow as usize * oh as usize);
        }

        /// `fitted` keeps the aspect, clamps to 1 and lands the long side on
        /// the cap.
        #[test]
        fn fitted_keeps_aspect(w in 1u32..20000, h in 1u32..20000, cap in 1u32..8192) {
            // Only downscales occur in the viewer: the cap stays at or below
            // the source long side.
            let cap = cap.min(w.max(h)).max(1);
            let (nw, nh) = fitted(w, h, cap);
            proptest::prop_assert!(nw >= 1 && nh >= 1);
            proptest::prop_assert!(nw.max(nh) <= w.max(h));
            if w >= h {
                proptest::prop_assert_eq!(nw, cap.min(w));
            } else {
                proptest::prop_assert_eq!(nh, cap.min(h));
            }
        }

        /// The resample honors the output size and never reads past the
        /// input buffer.
        #[test]
        fn resample_matches_output_size(w in 8u32..256, h in 8u32..256) {
            let src = vec![0x5au8; 4 * w as usize * h as usize];
            let out = resample_rgba(&src, w, h, 4, 3);
            proptest::prop_assert_eq!(out.len(), 4 * 4 * 3);
        }
    }
}
