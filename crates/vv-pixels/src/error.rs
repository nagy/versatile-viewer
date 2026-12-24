//! Errors for image decoding.
//!
//! [`DecodeError`] covers opening, sniffing and decoding a file; the buffer check
//! of a decoded image belongs to the container and answers
//! [`vv_core::pixels::BufferError`].

use derive_more::{Display, Error, From};

/// A failed image decode.
#[derive(Debug, Display, Error, From)]
pub enum DecodeError {
    /// The file could not be opened.
    #[display("failed to open file")]
    Open(std::io::Error),
    /// The JPEG XL decoder rejected the bytes.
    #[display("jxl-oxide: {_0}")]
    Jxl(
        #[from]
        #[error(source)]
        Box<dyn std::error::Error + Send + Sync + 'static>,
    ),
    /// The JPEG decoder rejected the bytes.
    #[display("jpeg: {_0}")]
    #[from(skip)]
    Jpeg(#[error(source)] Box<dyn std::error::Error + Send + Sync + 'static>),
    /// The `image` crate could not decode the bytes.
    #[display("image decode failed")]
    Image(image::ImageError),
    /// The decoded framebuffer had an unexpected channel count.
    #[display("unexpected channel count from jxl-oxide: {_0}")]
    Channels(#[error(ignore)] u32),
    /// The SVG parser or painter rejected the file.
    ///
    /// The variant is built by hand: a `From` impl would collide with [`Self::Jxl`].
    #[display("svg: {_0}")]
    #[from(skip)]
    Svg(Box<dyn std::error::Error + Send + Sync + 'static>),
    /// The raster pixmap of a vector file could not allocate.
    #[display("svg raster allocation failed")]
    Raster,
    /// A vector file passed the input cap.
    #[display("svg input too large")]
    Input,
}
