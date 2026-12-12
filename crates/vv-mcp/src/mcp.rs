//! The MCP (Model Context Protocol) server.
//!
//! The binary starts it with `--mcp`: the server owns stdin and stdout on a
//! background thread, and the window runs as usual on the main thread.
//!
//! One protocol revision: `2026-07-28`. It is stateless, so there is no
//! `initialize` handshake and no session state: each request carries its version
//! and capabilities in `_meta`, `server/discover` replaces the handshake, and an
//! older client fails fast on `UnsupportedProtocolVersion`.
//!
//! ## The tools
//!
//! Every tool reaches the picture through the [`Sink`] the binary installs, so
//! `vv --mcp` with no path runs entirely on pushed content.
//!
//! - `vv_show_image_bytes(data_base64)` decodes a picture from memory, routing
//!   on the content, and answers the plane count and the size of plane 0.
//! - `vv_show_image(path)` opens a local file the same way; a document opens as a
//!   book.
//! - `vv_show_scene(document)` installs a plane and a display list a caller wrote,
//!   so the picture is the shapes and no raster lands behind it.
//! - `vv_clear()` returns to the blank view.
//! - `vv_get_status()` reports the mode, the plane count, the source label, the
//!   plane size, the two scale factors and the box the window shows.
//!
//! ## Adding a tool
//!
//! Add one entry to [`tools`] and one arm in `call_tool`.
//!
//! Name it `vv_<action>` in snake case: an agent session often runs several
//! servers side by side, and a bare `show_image` collides. Renaming a tool later
//! breaks the agent configs that name it.
//!
//! State the four hints: `read_only_hint` only for a getter,
//! `destructive_hint` only for a removal, `idempotent_hint` when the same
//! arguments repeat the same state, `open_world_hint` only when the tool reaches
//! outside the process.
//!
//! Return a decode or I/O failure as a tool result and reserve the protocol error
//! for a request this server cannot route, because the caller reads a tool result.
//!
//! Every diagnostic rides `tracing`, which the binary sends to stderr, because
//! stdout carries protocol frames. The server runs a tokio current-thread runtime,
//! and a failure to start or run it never stops the viewer.
//!
//! Client configuration (stdio transport):
//!
//! ```json
//! {
//!   "command": "vv",
//!   "args": ["--mcp", "/path/to/images"]
//! }
//! ```

use std::{borrow::Cow, sync::Arc};

use base64::Engine as _;
use derive_more::{Display, Error, From};
use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler, ServiceExt as _,
    model::{Implementation, ProtocolVersion, ServerCapabilities, ServerConfig},
    service::RequestContext,
    transport::stdio,
};
// The reply vocabulary is shared with the view layer.
pub use vv_core::push::{Shown, Status};

/// The only protocol revision this server implements.
///
/// It dropped the `initialize` handshake (SEP-2567) and deprecated `logging`
/// (SEP-2577).
const PROTOCOL: ProtocolVersion = ProtocolVersion::V_2026_07_28;

const INSTRUCTIONS: &str = "Shows images. Push a picture from memory with `vv_show_image_bytes`, \
                            open a file with `vv_show_image`, hand over a display list with \
                            `vv_show_scene`, read what shows with `vv_get_status`, and return to \
                            the blank view with `vv_clear`.";

/// The largest payload one `vv_show_image_bytes` call accepts.
///
/// It matches `convert::max_output`, so one push fits a photo-grade PNG, and a
/// runaway client stops before it fills the pipe.
pub const MAX_PUSH_BYTES: usize = 64 * 1024 * 1024;

/// Why the MCP server thread could not start.
#[derive(Debug, Display, Error, From)]
pub enum SpawnError {
    /// The operating system refused the thread.
    #[display("failed to spawn the MCP server thread")]
    Thread(std::io::Error),
}

/// What the server asks of the viewer.
///
/// The binary implements it over the view's push seam, so this crate names no GPU
/// type, no texture and no window, and a test drives the tools with a sink of its
/// own.
pub trait Sink: Send + Sync + 'static {
    /// Show a picture that exists only in memory.
    ///
    /// # Errors
    ///
    /// The function answers the decoder's reason when the bytes hold no picture this
    /// viewer reads.
    fn show_bytes(&self, data: Vec<u8>) -> Result<Shown, String>;

    /// Show the file at `path` as one picture, or as a book when it holds pages.
    ///
    /// # Errors
    ///
    /// The function answers the open reason when the file cannot be read or decoded.
    fn show_path(&self, path: std::path::PathBuf) -> Result<Shown, String>;

    /// Show a plane and a display list that a caller built outside the process.
    ///
    /// The document arrives as the fields it states: this crate names no geometry and
    /// no version of its own, so the fields travel whole to the reader `vv --scene
    /// <file>` drives.
    ///
    /// # Errors
    ///
    /// The function answers why the document is not one this viewer reads: an unknown
    /// version, a plane or a box it cannot frame, a field the shape does not have, or
    /// a picture leaf in the list.
    fn show_scene(&self, document: serde_json::Value) -> Result<Shown, String>;

    /// Return to the blank view.
    fn clear(&self) -> Status;

    /// Report what the view holds now.
    fn status(&self) -> Status;
}

/// The schema of one tool: a JSON object with the named properties.
fn schema(properties: serde_json::Value, required: &[&str]) -> rmcp::model::JsonObject {
    let mut schema = rmcp::model::JsonObject::new();
    schema.insert("type".to_owned(), serde_json::Value::from("object"));
    schema.insert("properties".to_owned(), properties);
    schema.insert("required".to_owned(), serde_json::json!(required));
    schema
}

/// The four hints a read-write tool states.
fn writes() -> rmcp::model::ToolAnnotations {
    rmcp::model::ToolAnnotations::new()
        .read_only(false)
        .destructive(false)
        .idempotent(true)
        .open_world(false)
}

/// The four hints a getter states.
fn reads() -> rmcp::model::ToolAnnotations {
    rmcp::model::ToolAnnotations::new()
        .read_only(true)
        .destructive(false)
        .idempotent(true)
        .open_world(false)
}

/// The tool surface the server advertises. The list and the arms of `call_tool`
/// move together.
fn tools() -> Vec<rmcp::model::Tool> {
    vec![
        rmcp::model::Tool::new(
            "vv_show_image_bytes",
            "Decode a picture from base64 bytes and show it. The content decides the format, so \
             the call carries no extension or file name. The window shows the picture as soon as \
             the decode finishes.",
            schema(
                serde_json::json!({
                    "data_base64": {
                        "type": "string",
                        "description": "The picture bytes, base64 encoded."
                    }
                }),
                &["data_base64"],
            ),
        )
        .with_annotations(writes()),
        rmcp::model::Tool::new(
            "vv_show_image",
            "Show the file at a local path. A multi-page document opens as a book.",
            schema(
                serde_json::json!({
                    "path": {
                        "type": "string",
                        "description": "The image, document or directory to show."
                    }
                }),
                &["path"],
            ),
        )
        .with_annotations(writes()),
        scene_tool(),
        rmcp::model::Tool::new(
            "vv_clear",
            "Return to the blank view and forget the open picture.",
            schema(serde_json::json!({}), &[]),
        )
        .with_annotations(writes()),
        rmcp::model::Tool::new(
            "vv_get_status",
            "Report the open view: the mode, the plane count, the source label, the plane size \
             and the scale on each axis.",
            schema(serde_json::json!({}), &[]),
        )
        .with_annotations(reads()),
    ]
}

/// The `vv_show_scene` tool.
///
/// The document schema is stated field by field, because those fields are what a
/// producer reads. A primitive is an object and not this tree's variant table, so
/// a variant the reader gains is one the schema describes no less.
fn scene_tool() -> rmcp::model::Tool {
    rmcp::model::Tool::new(
        "vv_show_scene",
        "Show a display list a program outside this viewer wrote, with no picture behind it. The \
         document states its version, the extent of the plane in the producer's own units, the \
         box of that plane the window shows, and the primitives to draw in paint order. The \
         window shows the list at every zoom, so a pan or a zoom costs no walk of the geometry.",
        schema(
            serde_json::json!({
                "document": {
                    "type": "object",
                    "description": "The display list: its version (1 or 2), its plane extent in \
                                    the producer's own units, an optional viewport box of that \
                                    plane, and the primitives in paint order.",
                    "properties": {
                        "version": {
                            "type": "integer",
                            "description": "The document version this shape is written for."
                        },
                        "plane": {
                            "type": "object",
                            "description": "The extent the list was written for, in the \
                                            producer's own units.",
                            "properties": {
                                "width": { "type": "number" },
                                "height": { "type": "number" }
                            },
                            "required": ["width", "height"]
                        },
                        "viewport": {
                            "type": "object",
                            "description": "The box of the plane the window shows. Each axis \
                                            takes its own ratio of the window to the box, and a \
                                            document that leaves it out frames the whole plane.",
                            "properties": {
                                "x0": { "type": "number" },
                                "y0": { "type": "number" },
                                "x1": { "type": "number" },
                                "y1": { "type": "number" }
                            },
                            "required": ["x0", "y0", "x1", "y1"]
                        },
                        "primitives": {
                            "type": "array",
                            "description": "The primitives, in paint order. Each one is a \
                                            variant of the display list, such as a rect, a path \
                                            with a fill or a stroke, a glyph run, or a clip or \
                                            layer marker.",
                            "items": { "type": "object" }
                        }
                    },
                    "required": ["version", "plane", "primitives"]
                }
            }),
            &["document"],
        ),
    )
    .with_annotations(writes())
}

/// The server keeps the sink the binary installed.
struct ViewerMcpServer<S: Sink> {
    sink: Arc<S>,
}

// The rmcp trait declares these methods as async fns, and a tool call answers
// without awaiting here: the sink blocks on its own reply.
// The lint fires on the trait shape, not on the code.
#[allow(clippy::unused_async_trait_impl)]
impl<S: Sink> ServerHandler for ViewerMcpServer<S> {
    /// Advertise the five tools at the sole revision, with no resources and no prompts.
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                Implementation::new("vv", env!("CARGO_PKG_VERSION")).with_title("versatile-viewer"),
            )
            .with_instructions(INSTRUCTIONS)
            .with_protocol_version(PROTOCOL)
    }

    /// Only `2026-07-28` is implemented, so an older client fails fast.
    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Borrowed(std::slice::from_ref(&PROTOCOL))
    }

    /// Return the tool list, with the cache hints the revision marks as required.
    async fn list_tools(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<rmcp::model::ListToolsResult, McpError> {
        let cache_hints = context.protocol_version().is_some_and(|v| v >= PROTOCOL);
        Ok(rmcp::model::ListToolsResult {
            result_type: Some(rmcp::model::ResultType::COMPLETE),
            tools: tools(),
            next_cursor: None,
            ttl_ms: cache_hints.then_some(0),
            cache_scope: cache_hints.then_some(rmcp::model::CacheScope::Public),
            meta: None,
        })
    }

    /// Route one tool call to the sink.
    ///
    /// A tool this server does not advertise is a protocol error; a decode, an open or
    /// a bad argument is a tool result, because the caller reads it.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, McpError> {
        let arguments = request.arguments.unwrap_or_default();
        let tool = request.name.as_ref();
        // The one fact a report asks of a call beyond its name: which file a
        // client believed it opened, which no tool result a reader sees names.
        let target = arguments.get("path").and_then(serde_json::Value::as_str);
        let result = match tool {
            "vv_show_image_bytes" => show_bytes(&*self.sink, &arguments),
            "vv_show_image" => show_path(&*self.sink, &arguments),
            "vv_show_scene" => show_scene(&*self.sink, &arguments),
            "vv_clear" => Ok(shown_status(&self.sink.clear())),
            "vv_get_status" => Ok(shown_status(&self.sink.status())),
            other => {
                // A name this server does not advertise is the caller's
                // mistake and the socket answers it: one line names the tool a
                // client believed in.
                tracing::warn!(tool = other, "unknown tool");
                return Err(McpError::invalid_params(
                    format!("unknown tool: {other}"),
                    None,
                ));
            }
        };
        // The one trace an agent session leaves: a tool answered, or a tool a
        // reader has to look at. The answer itself carries the planes, so the
        // event names the call and not the picture.
        match &result {
            Ok(_) => tracing::debug!(tool, target = ?target, "tool call"),
            Err(reason) => tracing::warn!(
                tool,
                target = ?target,
                reason = %reason,
                "tool call failed"
            ),
        }
        Ok(match result {
            Ok(value) => rmcp::model::CallToolResult::structured(value).into(),
            Err(reason) => rmcp::model::CallToolResult::structured_error(serde_json::json!({
                "error": reason
            }))
            .into(),
        })
    }
}

/// Decode the `data_base64` argument and push its bytes.
///
/// # Errors
///
/// The function answers a missing argument, a payload past [`MAX_PUSH_BYTES`],
/// bytes that are not base64, or the decode failure the sink reports.
fn show_bytes(
    sink: &dyn Sink,
    arguments: &serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let text = string_argument(arguments, "data_base64")?;
    let encoded = text.trim();
    // The cap reads on the encoded text first, so a flood stops before the
    // decode allocates: base64 spends 4 bytes on every 3.
    if encoded.len() / 4 * 3 > MAX_PUSH_BYTES {
        // A client that mistook the cap pushed megabytes a viewer never reads,
        // and the tool result alone leaves no sign of what it sent.
        tracing::warn!(
            encoded_bytes = encoded.len(),
            cap = MAX_PUSH_BYTES,
            "payload refused"
        );
        return Err(format!("the payload passes the {MAX_PUSH_BYTES} byte cap"));
    }
    let data = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|err| format!("data_base64 holds no base64: {err}"))?;
    if data.len() > MAX_PUSH_BYTES {
        tracing::warn!(bytes = data.len(), cap = MAX_PUSH_BYTES, "payload refused");
        return Err(format!("the payload passes the {MAX_PUSH_BYTES} byte cap"));
    }
    let shown = sink.show_bytes(data)?;
    Ok(serde_json::json!({
        "planes": shown.planes,
        "width": shown.width,
        "height": shown.height,
    }))
}

/// Read the `path` argument and push that file.
///
/// # Errors
///
/// The function answers a missing argument or the open failure the sink reports.
fn show_path(
    sink: &dyn Sink,
    arguments: &serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let path = string_argument(arguments, "path")?;
    let shown = sink.show_path(std::path::PathBuf::from(path))?;
    Ok(serde_json::json!({
        "planes": shown.planes,
        "width": shown.width,
        "height": shown.height,
    }))
}

/// Read the `document` argument and install that list.
///
/// # Errors
///
/// The function answers a missing argument, one that is not an object, or the
/// reason the sink reports.
fn show_scene(
    sink: &dyn Sink,
    arguments: &serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let document = arguments
        .get("document")
        .cloned()
        .ok_or_else(|| "the document argument holds an object".to_owned())?;
    let shown = sink.show_scene(document)?;
    Ok(serde_json::json!({
        "planes": shown.planes,
        "width": shown.width,
        "height": shown.height,
    }))
}

/// Read one string argument.
///
/// # Errors
///
/// The function answers a missing or non-string value, naming the key.
fn string_argument(
    arguments: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<String, String> {
    arguments
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("the {key} argument holds a string"))
}

/// The JSON answer of a status report.
fn shown_status(status: &Status) -> serde_json::Value {
    serde_json::json!({
        "mode": if status.grid { "grid" } else { "image" },
        "planes": status.planes,
        "source": status.source,
        "width": status.width,
        "height": status.height,
        // The two axes carry their own factor, because a view that states the
        // box its window shows fills it on each axis: one number here would
        // name neither the picture nor the box.
        "scale": status.scale.map(|scale| serde_json::json!({
            "x": scale.x,
            "y": scale.y,
        })),
        // The box the window shows, in the plane's own units and in the same
        // field names a document states its viewport with, so a caller reads
        // back where the two factors landed without knowing the window size.
        "visible": status.visible.map(|shown| serde_json::json!({
            "x0": shown.min_x(),
            "y0": shown.min_y(),
            "x1": shown.max_x(),
            "y1": shown.max_y(),
        })),
    })
}

/// Start the MCP stdio server on a background thread and return at once.
///
/// `sink` is the route to the picture, which the binary implements over the view's
/// push seam.
///
/// # Errors
///
/// The function fails when the operating system refuses the thread.
pub fn spawn<S: Sink>(sink: S) -> Result<(), SpawnError> {
    let server = ViewerMcpServer {
        sink: Arc::new(sink),
    };
    std::thread::Builder::new()
        .name("mcp".to_owned())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    tracing::error!(err = %e, "mcp runtime");
                    return;
                }
            };
            rt.block_on(async move {
                match server.serve(stdio()).await {
                    Ok(running) => {
                        tracing::info!(revision = PROTOCOL.as_str(), "mcp serving");
                        if let Err(e) = running.waiting().await {
                            tracing::warn!(err = %e, "mcp stopped");
                        }
                    }
                    Err(e) => tracing::error!(err = %e, "mcp start"),
                }
            });
        })
        .map(|_| ())
        .map_err(SpawnError::from)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader, DuplexStream};

    use super::*;

    /// A sink that records what the tools asked for, so a test reads the route
    /// without a device or a window.
    #[derive(Default)]
    struct Fake {
        calls: Mutex<Vec<String>>,
        bytes: Mutex<Vec<u8>>,
        document: Mutex<serde_json::Value>,
        failure: Option<String>,
    }

    impl Fake {
        fn failing(reason: &str) -> Self {
            Self {
                failure: Some(reason.to_owned()),
                ..Self::default()
            }
        }
    }

    impl Sink for Fake {
        fn show_bytes(&self, data: Vec<u8>) -> Result<Shown, String> {
            self.calls.lock().unwrap().push("bytes".to_owned());
            *self.bytes.lock().unwrap() = data;
            match &self.failure {
                Some(reason) => Err(reason.clone()),
                None => Ok(Shown {
                    planes: 1,
                    width: 3.0,
                    height: 2.0,
                }),
            }
        }

        fn show_path(&self, path: std::path::PathBuf) -> Result<Shown, String> {
            self.calls.lock().unwrap().push(path.display().to_string());
            match &self.failure {
                Some(reason) => Err(reason.clone()),
                None => Ok(Shown {
                    planes: 2,
                    width: 595.0,
                    height: 842.0,
                }),
            }
        }

        fn show_scene(&self, document: serde_json::Value) -> Result<Shown, String> {
            self.calls.lock().unwrap().push("scene".to_owned());
            *self.document.lock().unwrap() = document;
            match &self.failure {
                Some(reason) => Err(reason.clone()),
                None => Ok(Shown {
                    planes: 1,
                    width: 100.0,
                    height: 50.0,
                }),
            }
        }

        fn clear(&self) -> Status {
            self.calls.lock().unwrap().push("clear".to_owned());
            Status {
                grid: true,
                planes: 0,
                source: "mcp".to_owned(),
                width: 0.0,
                height: 0.0,
                scale: None,
                visible: None,
            }
        }

        fn status(&self) -> Status {
            self.calls.lock().unwrap().push("status".to_owned());
            Status {
                grid: false,
                planes: 1,
                source: "mcp".to_owned(),
                width: 3.0,
                height: 2.0,
                scale: Some(vv_core::region::Scale::uniform(2.0)),
                visible: Some(vv_core::region::crop(1.0, 0.5, 1.5, 1.0)),
            }
        }
    }

    fn server() -> ViewerMcpServer<Fake> {
        ViewerMcpServer {
            sink: Arc::new(Fake::default()),
        }
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
    }

    /// The protocol version and capabilities a stateless client sends in the
    /// `_meta` fields of every request.
    fn client_meta() -> serde_json::Value {
        serde_json::json!({
            "io.modelcontextprotocol/protocolVersion": PROTOCOL.as_str(),
            "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "0" },
            "io.modelcontextprotocol/clientCapabilities": {},
        })
    }

    /// Send one request line and read the response line.
    ///
    /// The reader skips notifications, which have no `id`.
    async fn round_trip(
        stream: &mut DuplexStream,
        request: serde_json::Value,
    ) -> serde_json::Value {
        let mut line = serde_json::to_vec(&request).expect("encode request");
        line.push(b'\n');
        stream.write_all(&line).await.expect("write request");
        let mut reader = BufReader::new(&mut *stream);
        loop {
            let mut buf = String::new();
            let n = reader.read_line(&mut buf).await.expect("read response");
            assert!(n > 0, "server closed the connection");
            let value: serde_json::Value =
                serde_json::from_str(buf.trim()).expect("response is JSON");
            if value.get("id").is_some_and(|id| !id.is_null()) {
                return value;
            }
        }
    }

    /// Start the server on one end of a duplex pipe.
    ///
    /// The sink comes back with the stream, so a test reads what the tools
    /// asked the viewer for.
    fn serve(rt: &tokio::runtime::Runtime) -> (DuplexStream, Arc<Fake>) {
        let (server_side, client_side) = tokio::io::duplex(8192);
        let sink = Arc::new(Fake::default());
        let srv = ViewerMcpServer {
            sink: Arc::clone(&sink),
        };
        rt.block_on(async move {
            tokio::spawn(async move {
                if let Ok(running) = srv.serve(server_side).await {
                    let _ = running.waiting().await;
                }
            });
        });
        (client_side, sink)
    }

    fn call(
        rt: &tokio::runtime::Runtime,
        name: &str,
        arguments: &serde_json::Value,
    ) -> serde_json::Value {
        let (mut stream, _) = serve(rt);
        rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments, "_meta": client_meta() },
            }),
        ))
    }

    #[test]
    fn discover_names_the_sole_revision() {
        let rt = runtime();
        let (mut stream, _) = serve(&rt);
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": { "_meta": client_meta() },
            }),
        ));
        let result = &response["result"];
        assert_eq!(result["resultType"], "complete");
        assert_eq!(
            result["supportedVersions"],
            serde_json::json!([PROTOCOL.as_str()])
        );
        assert!(result["capabilities"]["tools"].is_object());
        assert!(result["capabilities"].get("resources").is_none());
        assert!(result["capabilities"].get("prompts").is_none());
        assert!(result["capabilities"].get("logging").is_none());
        assert_eq!(
            result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
            "vv"
        );
    }

    #[test]
    fn tools_list_names_the_five_tools() {
        let rt = runtime();
        let (mut stream, _) = serve(&rt);
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": { "_meta": client_meta() },
            }),
        ));
        assert_eq!(response["result"]["resultType"], "complete");
        let tools = response["result"]["tools"].as_array().expect("a list");
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert_eq!(
            names,
            [
                "vv_show_image_bytes",
                "vv_show_image",
                "vv_show_scene",
                "vv_clear",
                "vv_get_status"
            ]
        );
        for tool in tools {
            let hints = &tool["annotations"];
            assert!(hints["readOnlyHint"].is_boolean(), "{tool}");
            assert!(hints["destructiveHint"].is_boolean(), "{tool}");
            assert!(hints["idempotentHint"].is_boolean(), "{tool}");
            assert!(hints["openWorldHint"].is_boolean(), "{tool}");
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
        assert_eq!(tools[4]["annotations"]["readOnlyHint"], true);
        assert_eq!(tools[0]["annotations"]["readOnlyHint"], false);
    }

    #[test]
    fn show_scene_passes_the_document_whole() {
        let rt = runtime();
        let (mut stream, sink) = serve(&rt);
        let document = serde_json::json!({
            "version": 2,
            "plane": { "width": 100.0, "height": 50.0 },
            "viewport": { "x0": 10.0, "y0": 5.0, "x1": 60.0, "y1": 30.0 },
            "primitives": [],
        });
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vv_show_scene",
                    "arguments": { "document": document.clone() },
                    "_meta": client_meta(),
                },
            }),
        ));
        assert_eq!(response["result"]["isError"], false, "{response}");
        assert_eq!(response["result"]["structuredContent"]["planes"], 1);
        assert_eq!(response["result"]["structuredContent"]["width"], 100.0);
        assert_eq!(*sink.document.lock().unwrap(), document);
    }

    #[test]
    fn a_scene_call_without_a_document_is_a_tool_error() {
        let rt = runtime();
        let response = call(&rt, "vv_show_scene", &serde_json::json!({}));
        assert_eq!(response["result"]["isError"], true, "{response}");
    }

    #[test]
    fn a_refused_document_is_a_tool_result() {
        let rt = runtime();
        let (server_side, client_side) = tokio::io::duplex(8192);
        let srv = ViewerMcpServer {
            sink: Arc::new(Fake::failing(
                "scene document version 9, and this tree reads 1 to 2",
            )),
        };
        rt.block_on(async move {
            tokio::spawn(async move {
                if let Ok(running) = srv.serve(server_side).await {
                    let _ = running.waiting().await;
                }
            });
        });
        let mut stream = client_side;
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vv_show_scene",
                    "arguments": {
                        "document": { "version": 9, "plane": {}, "primitives": [] }
                    },
                    "_meta": client_meta(),
                },
            }),
        ));
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["error"],
            "scene document version 9, and this tree reads 1 to 2"
        );
    }

    #[test]
    fn show_image_bytes_pushes_the_bytes() {
        let rt = runtime();
        let (mut stream, sink) = serve(&rt);
        let payload = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vv_show_image_bytes",
                    "arguments": { "data_base64": payload },
                    "_meta": client_meta(),
                },
            }),
        ));
        assert_eq!(response["result"]["isError"], false, "{response}");
        assert_eq!(response["result"]["structuredContent"]["planes"], 1);
        assert_eq!(sink.bytes.lock().unwrap().as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn a_decode_failure_is_a_tool_result() {
        let rt = runtime();
        let (server_side, client_side) = tokio::io::duplex(8192);
        let srv = ViewerMcpServer {
            sink: Arc::new(Fake::failing("unknown image format")),
        };
        rt.block_on(async move {
            tokio::spawn(async move {
                if let Ok(running) = srv.serve(server_side).await {
                    let _ = running.waiting().await;
                }
            });
        });
        let mut stream = client_side;
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vv_show_image",
                    "arguments": { "path": "/nowhere.png" },
                    "_meta": client_meta(),
                },
            }),
        ));
        assert!(response.get("error").is_none(), "{response}");
        assert_eq!(response["result"]["isError"], true);
        assert_eq!(
            response["result"]["structuredContent"]["error"],
            "unknown image format"
        );
    }

    #[test]
    fn a_bad_payload_is_a_tool_error() {
        let rt = runtime();
        let response = call(
            &rt,
            "vv_show_image_bytes",
            &serde_json::json!({ "data_base64": "not base64!" }),
        );
        assert_eq!(response["result"]["isError"], true, "{response}");
    }

    #[test]
    fn status_reports_the_view() {
        let rt = runtime();
        let response = call(&rt, "vv_get_status", &serde_json::json!({}));
        let status = &response["result"]["structuredContent"];
        assert_eq!(status["mode"], "image");
        assert_eq!(status["planes"], 1);
        assert_eq!(status["source"], "mcp");
        assert_eq!(status["scale"]["x"], 2.0);
        assert_eq!(status["scale"]["y"], 2.0);
        assert_eq!(status["visible"]["x0"], 1.0);
        assert_eq!(status["visible"]["y0"], 0.5);
        assert_eq!(status["visible"]["x1"], 2.5);
        assert_eq!(status["visible"]["y1"], 1.5);
    }

    #[test]
    fn unknown_tool_is_a_client_error() {
        let rt = runtime();
        let (mut stream, _) = serve(&rt);
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "nope",
                    "arguments": {},
                    "_meta": client_meta(),
                },
            }),
        ));
        assert_eq!(response["error"]["code"], -32602);
        assert!(
            response["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("nope")),
            "the error names the tool"
        );
    }

    #[test]
    fn a_foreign_revision_is_refused() {
        let rt = runtime();
        let (mut stream, _) = serve(&rt);
        let mut meta = client_meta();
        meta["io.modelcontextprotocol/protocolVersion"] = serde_json::json!("2025-06-18");
        let response = rt.block_on(round_trip(
            &mut stream,
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": { "_meta": meta },
            }),
        ));
        assert_eq!(response["error"]["code"], -32022);
        assert_eq!(response["error"]["data"]["requested"], "2025-06-18");
        assert_eq!(
            response["error"]["data"]["supported"],
            serde_json::json!([PROTOCOL.as_str()])
        );
    }

    #[test]
    fn info_pins_the_revision() {
        let info = server().get_info();
        assert_eq!(info.protocol_version, PROTOCOL);
        assert_eq!(info.server_info.name, "vv");
        assert_eq!(info.server_info.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(info.server_info.title.as_deref(), Some("versatile-viewer"));
        assert!(info.capabilities.tools.is_some());
        assert!(info.capabilities.resources.is_none());
        assert!(info.capabilities.prompts.is_none());
        assert!(info.capabilities.logging.is_none());
    }

    #[test]
    fn one_revision_only() {
        assert_eq!(server().supported_protocol_versions().as_ref(), &[PROTOCOL]);
        assert_eq!(PROTOCOL.as_str(), "2026-07-28");
        assert!(
            !PROTOCOL.has_initialize(),
            "the revision has no initialize handshake"
        );
    }
}
