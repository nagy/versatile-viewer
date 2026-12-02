//! The Model Context Protocol server of versatile-viewer.
//!
//! It speaks the stream transport over stdin and stdout, so the binary starts
//! it beside the window and never in place of it.
//! [`mcp::Sink`] is the wall between the protocol and the picture: this crate
//! names no texture, no device and no window, and the binary implements the
//! sink over a channel its frame loop drains once per frame.

pub mod mcp;
