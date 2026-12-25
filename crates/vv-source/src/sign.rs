//! Content sniffing: decide the decoder by the bytes, not the file name.
//!
//! [`detect`] reads the magic once and answers a [`Kind`]: a raster file with
//! its [`Format`], or an SVG document.
//! The caller therefore routes on one decision and never re-sniffs the same
//! file.
//! [`dimensions`] reads the natural size of a raster file without decoding the
//! pixels.

use std::path::Path;

use derive_more::{Display, Error, From};

use crate::dim::{ImgH, ImgW};

/// Why a file is not a decodable image.
#[derive(Debug, Display, Error, From)]
pub enum SignError {
    #[display("failed to open file")]
    Open(#[from] std::io::Error),
    #[display("unknown image format")]
    Unknown,
    #[display("image header rejected")]
    Image(#[from] image::ImageError),
    #[display("jxl-rs: {_0}")]
    Jxl(
        #[from]
        #[error(source)]
        Box<dyn std::error::Error + Send + Sync + 'static>,
    ),
    #[display("{_0}")]
    Jpeg(
        #[from]
        #[error(source)]
        crate::DecodeError,
    ),
}

/// What the content of a file calls for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Raster(Format),
    /// An SVG or SVGZ document, which the vector backend parses and paints.
    Vector,
}

impl Kind {
    /// The raster decoder, or `None` for a vector document.
    #[must_use]
    pub const fn raster(self) -> Option<Format> {
        match self {
            Self::Raster(format) => Some(format),
            Self::Vector => None,
        }
    }
}

/// The decoder that reads a raster file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// A JPEG XL codestream, which jxl-rs decodes.
    Jxl,
    /// A JPEG file, which zune-jpeg reads for a header sniff and decodes.
    Jpeg,
    /// Any other format of the `image` crate (PNG, WebP, ...).
    Common,
}

/// The two-byte magic of a raw JPEG XL codestream.
const JXL_MAGIC: [u8; 2] = [0xff, 0x0a];

/// The two-byte magic of a JPEG codestream.
const JPEG_MAGIC: [u8; 2] = [0xff, 0xd8];

/// The twelve-byte signature that opens a JPEG XL container.
///
/// A container starts with a box header, not the codestream magic, so a memory
/// source reads the box name instead of an extension.
const JXL_CONTAINER: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a,
];

/// The two-byte magic of `path`.
///
/// A file shorter than two bytes matches no format, so it answers
/// [`SignError::Unknown`] instead of a read error.
fn head_magic(path: &Path) -> Result<[u8; 2], SignError> {
    use std::io::Read;
    let mut magic = [0u8; 2];
    match std::fs::File::open(path)?.read_exact(&mut magic) {
        Ok(()) => Ok(magic),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => Err(SignError::Unknown),
        Err(err) => Err(SignError::Open(err)),
    }
}

/// Sniff `path` once and name what its content calls for.
///
/// A vector document goes to the SVG sniff before any raster rule, because it
/// paints from its own tree.
/// A JPEG XL codestream passes on its magic, and the `.jxl` extension acts as
/// the tiebreaker for an unknown magic (a container starts with a box header,
/// not the codestream magic).
///
/// # Errors
///
/// The function errors when the file cannot be read, or when the content
/// matches no decoder.
pub fn detect(path: &Path) -> Result<Kind, SignError> {
    Ok(detect_with_dimensions(path)?.0)
}

/// Sniff `path` once, keeping the dimensions a common raster header already
/// carries so [`crate::surface::ImageSurface::bounds`] does not read it again.
pub(crate) fn detect_with_dimensions(
    path: &Path,
) -> Result<(Kind, Option<(ImgW, ImgH)>), SignError> {
    let magic = head_magic(path)?;
    let common = is_common_magic(magic);
    let jxl_magic = magic == JXL_MAGIC;
    // A known raster magic can never open an SVG, so the SVG sniffer's second
    // look at the file is skipped for it.
    if !common && !jxl_magic && crate::svg::sniff(path) {
        return Ok((Kind::Vector, None));
    }
    if jxl_magic || (!common && has_jxl_extension(path)) {
        return Ok((Kind::Raster(Format::Jxl), None));
    }
    if magic == JPEG_MAGIC {
        let (width, height) = crate::jpeg::dimensions(path).map_err(|_| SignError::Unknown)?;
        return Ok((Kind::Raster(Format::Jpeg), Some((width, height))));
    }
    let (width, height) = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_dimensions()
        .map_err(|_| SignError::Unknown)?;
    Ok((
        Kind::Raster(Format::Common),
        Some((ImgW::new(width), ImgH::new(height))),
    ))
}

/// Sniff a byte slice once and name what its content calls for.
///
/// The function is the in-memory twin of [`detect`], so a picture that never
/// reaches a file routes through the same one decision.
/// A JPEG XL codestream passes on its magic or on the container box that names
/// `JXL `, because a memory source carries no extension to break the tie.
///
/// # Errors
///
/// The function errors when the content matches no decoder.
pub fn detect_bytes(data: &[u8]) -> Result<Kind, SignError> {
    if crate::svg::sniff_bytes(data) {
        return Ok(Kind::Vector);
    }
    let Some(magic) = head_bytes(data) else {
        return Err(SignError::Unknown);
    };
    if magic == JXL_MAGIC || data.starts_with(&JXL_CONTAINER) {
        return Ok(Kind::Raster(Format::Jxl));
    }
    if magic == JPEG_MAGIC {
        crate::jpeg::dimensions_bytes(data).map_err(|_| SignError::Unknown)?;
        return Ok(Kind::Raster(Format::Jpeg));
    }
    image::ImageReader::new(std::io::Cursor::new(data))
        .with_guessed_format()?
        .into_dimensions()
        .map_err(|_| SignError::Unknown)?;
    Ok(Kind::Raster(Format::Common))
}

/// The first two bytes of a byte slice, or `None` when it holds fewer.
fn head_bytes(data: &[u8]) -> Option<[u8; 2]> {
    data.get(..2).and_then(|head| head.try_into().ok())
}

fn has_jxl_extension(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jxl"))
}

/// The first two bytes of the file, or `None` for a missing or short file.
/// Only the SVG sniffer asks for two bytes: every other reader takes the longer
/// magic of [`file_magic_at_least`].
pub(crate) fn file_magic(path: &Path) -> Option<[u8; 2]> {
    use std::io::Read;
    let mut magic = [0u8; 2];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .ok()
        .map(|()| magic)
}

/// The magics of the common raster decoders (JPEG and the `image` crate).
/// `with_guessed_format` sniffs the full header for the `image` crate, so this
/// function only steers files away from the SVG and JXL decoders.
// The magic table stays flat and grouped by format on purpose.
// The clippy nested suggestion reorders it into a byte soup.
#[allow(clippy::unnested_or_patterns)]
pub(crate) const fn is_common_magic(m: [u8; 2]) -> bool {
    let [a, b] = m;
    matches!(
        (a, b),
        (0x89, b'P') // PNG
            | (0xff, 0xd8) // JPEG
            | (b'R', b'I') // RIFF (WebP)
            | (b'G', b'I') // GIF
            | (b'B', b'M') // BMP
            | (b'I', b'I')
            | (b'I', b'M') // TIFF, both byte orders
            | (b'M', b'I')
            | (b'M', b'M')
    )
}

/// The natural dimensions of `path`, without decoding the pixels.
///
/// # Errors
///
/// The function errors when the file cannot be read or the header is
/// invalid.
pub fn dimensions(path: &Path, format: Format) -> Result<(ImgW, ImgH), SignError> {
    match format {
        Format::Jxl => {
            use jxl::api::{Event, JxlDecoder};

            let file = std::fs::File::open(path)?;
            // SAFETY: the probe only reads the map, and the file stays open
            // while the map is alive.
            let map = unsafe { memmap2::Mmap::map(&file)? };
            let mut input: &[u8] = &map[..];
            let mut decoder = JxlDecoder::new(crate::decode::jxl_options());
            loop {
                match decoder
                    .process(&mut input, None, None)
                    .map_err(|e| SignError::Jxl(Box::new(e)))?
                {
                    Event::BasicInfo => break,
                    Event::NeedMoreInput { .. } => {
                        if input.is_empty() {
                            return Err(SignError::Jxl(Box::new(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "JPEG XL header ended before it was complete",
                            ))));
                        }
                    }
                    Event::FrameHeader | Event::FrameComplete { .. } | Event::Complete => {}
                }
            }
            let Some(info) = decoder.basic_info() else {
                return Err(SignError::Jxl(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "JPEG XL header is incomplete",
                ))));
            };
            Ok((ImgW::new(info.size.0 as u32), ImgH::new(info.size.1 as u32)))
        }
        Format::Jpeg => Ok(crate::jpeg::dimensions(path)?),
        Format::Common => {
            let (width, height) = image::ImageReader::open(path)?
                .with_guessed_format()?
                .into_dimensions()?;
            Ok((ImgW::new(width), ImgH::new(height)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_names_the_jxl_codestream() {
        let tmp = tempfile::TempDir::new().unwrap();
        let bare = tmp.path().join("bare");
        std::fs::write(&bare, [0xffu8, 0x0a, 0x01, 0x02]).unwrap();
        assert_eq!(detect(&bare).unwrap(), Kind::Raster(Format::Jxl));
        let png = tmp.path().join("bare-png");
        image::DynamicImage::new_rgb8(2, 2)
            .save_with_format(&png, image::ImageFormat::Png)
            .unwrap();
        assert!(png.extension().is_none());
        assert_eq!(detect(&png).unwrap(), Kind::Raster(Format::Common));
    }

    #[test]
    fn jxl_extension_wins_for_unknown_magic() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("container.jxl");
        std::fs::write(&path, [0x00u8, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ']).unwrap();
        assert_eq!(detect(&path).unwrap(), Kind::Raster(Format::Jxl));
    }

    #[test]
    fn dimensions_reads_jxl_header() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("img.jxl");
        std::fs::write(&path, crate::test_jxl::RGB_JXL).unwrap();
        assert_eq!(
            dimensions(&path, Format::Jxl).unwrap(),
            (ImgW::new(8), ImgH::new(6))
        );
    }

    #[test]
    fn dimensions_reads_png_header() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("img.png");
        image::DynamicImage::new_rgb8(7, 5).save(&path).unwrap();
        assert_eq!(
            dimensions(&path, Format::Common).unwrap(),
            (ImgW::new(7), ImgH::new(5))
        );
    }

    #[test]
    fn detect_names_a_jpeg_and_reads_its_dimensions() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("photo.jpg");
        image::DynamicImage::new_rgb8(7, 5).save(&path).unwrap();
        let (kind, dims) = detect_with_dimensions(&path).unwrap();
        assert_eq!(kind, Kind::Raster(Format::Jpeg));
        assert_eq!(dims, Some((ImgW::new(7), ImgH::new(5))));
        assert_eq!(
            dimensions(&path, Format::Jpeg).unwrap(),
            (ImgW::new(7), ImgH::new(5))
        );
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(detect_bytes(&bytes).unwrap(), Kind::Raster(Format::Jpeg));
    }

    #[test]
    fn detect_rejects_garbage() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("x.png");
        std::fs::write(&path, b"garbage").unwrap();
        assert!(detect(&path).is_err());
    }

    #[test]
    fn detect_bytes_names_the_raster_content() {
        let png = {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("img.png");
            image::DynamicImage::new_rgb8(2, 2)
                .save_with_format(&path, image::ImageFormat::Png)
                .unwrap();
            std::fs::read(&path).unwrap()
        };
        assert_eq!(detect_bytes(&png).unwrap(), Kind::Raster(Format::Common));
        assert_eq!(
            detect_bytes(&[0xff, 0x0a, 0x01, 0x02]).unwrap(),
            Kind::Raster(Format::Jxl)
        );
        let mut container = vec![0x00, 0x00, 0x00, 0x0c];
        container.extend_from_slice(b"JXL ");
        container.extend_from_slice(&[0x0d, 0x0a, 0x87, 0x0a]);
        assert_eq!(detect_bytes(&container).unwrap(), Kind::Raster(Format::Jxl));
    }

    #[test]
    fn detect_bytes_reads_a_document() {
        let svg = br#"<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>"#;
        assert_eq!(detect_bytes(svg).unwrap(), Kind::Vector);
    }

    #[test]
    fn detect_bytes_rejects_garbage() {
        assert!(detect_bytes(b"garbage").is_err());
        assert!(matches!(detect_bytes(&[]), Err(SignError::Unknown)));
    }

    #[test]
    fn detect_rejects_a_file_shorter_than_the_magic() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("empty.png");
        std::fs::write(&path, []).unwrap();
        assert!(matches!(detect(&path), Err(SignError::Unknown)));
    }
}
