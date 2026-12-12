//! The Model Context Protocol server of versatile-viewer.
//!
//! It speaks the stream transport over stdin and stdout, so the binary starts it
//! beside the window. [`mcp::Sink`] is the wall between the protocol and the
//! picture: this crate names no texture, no device and no window.

pub mod mcp;
