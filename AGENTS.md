# AGENTS.md — versatile-viewer

## Purpose

A fast image viewer for X11, after nsxiv and mpv: one picture or a directory grid,
a PDF or a converted document as a book, and a display list a producer in another
process wrote.
The tree is a Rust workspace of seven libraries and one binary named `vv`, on the
Rust 1.99 toolchain the flake builds with.
Every decoder is pure Rust, so the build compiles no C.
License: AGPL-3.0-or-later.

## Layout

- `crates/vv-core/` — the vocabulary every layer shares: dimensions, rectangles, colors, `scene`, `theme`, the motion ramps, the push answer.
- `crates/vv-pixels/` — decoded buffers, the one resample path, the placeholder.
- `crates/vv-cache/` — grid thumbnails and converted answers on disk.
- `crates/vv-gpu/` — the device, the quad pipeline and the display-list pass.
- `crates/vv-source/` — every backend behind `Surface`: raster, SVG, PDF, book, converter, treemap, scene document; and the local PMTiles map reader, MVT decoder and style subset.
- `crates/vv-view/` — the grid, the image view, the map view and the `Viewer` a host drives.
- `crates/vv-mcp/` — the protocol server, and the sink that reaches the picture.
- `crates/vv-cli/` — `main.rs` (bin `vv`), integration tests, examples. It carries no library target.
- `docs/adr/` — one record per decision. `docs/measurements/` — the numbers behind a budget.
- `flake.nix` — the inputs, the runtime libraries, the environment and the member list. The derivations come from the house Rust part (`nagy.rust`), the formatter settings from the house treefmt part.
- `nix/vv-module.nix` — the NixOS module: installs `vv`, adds `pkgs.noto-fonts` for map labels, and writes configured converter rules to `/etc/xdg/vv/converters.toml`.

A crate under `crates/` needs a line in `nagy.rust.members`, because the part derives one package and one rustdoc tree per member. The checks run once over the workspace (`checks.tests`, `checks.clippy`, `checks.doctests`), so the per-member list still keys the packages, and `checks.workspace-members` compares it against the workspace cargo reports and fails the gate when the two differ.

The edges run one way: `vv-core` <- `vv-pixels` <- {`vv-gpu`, `vv-cache`, `vv-source`} <- `vv-view` <- `vv-cli`, and `vv-mcp` names `vv-core` alone.
ADR 0004 records the layer split and ADR 0005 the cache split.

## Build and test

- Run both gates before you call a change done. `nix flake check` covers the tree, and `nix build .#default` proves the shipped binary.
- The flake carries one workspace test check, one clippy check and one doctest check: `checks.tests`, `checks.clippy`, `checks.doctests`. Run `nix build .#checks.tests` for a fast loop over the workspace tests, the headless GPU paints included.
- Run `nix fmt` to format the tree.
- The devshell exports the driver and `VV_GPU_REQUIRED=1` that the `#[ignore]`d paints need, so one command runs them and a host without an adapter fails instead of skipping:
  ```sh
  cargo test -p vv-cli --test gpu_offscreen -- --ignored
  ```
- Every member ships its own rustdoc: `nix build .#vv-cli-doc`, or `.#<member>-doc` for a layer.
- `flake.nix` carries a why-comment for every knob it sets. Read that comment before you change a derivation.
- Keys, formats, converters, scene documents, MCP, embedding and every environment variable live in `README.org`. Read it before you change one, and do not copy it here.

## Architecture

A path becomes a `Surface`, a `Surface` renders a `View` (a plane, an optional box, a scale) into an RGBA buffer, a worker uploads that buffer as a texture, and the frame draws it as a quad.
A source that is resolution independent answers a `scene::Primitive` list instead, and the display-list pass draws it at the zoom the window shows.
A format this viewer does not parse arrives only as a converter's answer, which is an SVG document or a PDF.

### Sources

- Every backend answers one trait: `render_whole` for a plane painted whole, `render` for a backend with a region anchor (the vector tree, the PDF rasterizer). A region a backend cannot serve answers `SurfaceError::Unsupported` and never the whole plane.
- A source may answer a display list from `display`, or from `display_box` when its list is scoped to a box (a book lists the pages a spread reaches). The list is in surface units and carries no scale, so a zoom is a change of transform.
- A frame draws the list or the raster, never both. Drawing both doubles the alpha of an antialiased edge.
- A scene document is the list and nothing else: it is not a `Surface`, it carries no raster behind it, and installing one takes no worker.
- A document of two planes or more opens through `open_book_surface`, so the book is one tall plane and the loader, the fit, the pan, the turn and the region patch treat it as one picture. The grid keeps `open_surface` and shows page 0.
- A grid open never waits for the cell's decode: a file that may arrive as a book starts its own loader at the press.

### Render

- One instanced-quad pipeline draws pictures, veils, selection borders and solid fills. The display-list pass is the only `vello` code in the tree, and the quad pipeline composites its target as one draw.
- `vello` and `vello_encoding` 0.12.1 are patched in `flake.nix` through `nagy.rust.cargoVendorPatches`: `render_to_texture` reads the bump counters and retries with grown buffers up to the device binding limit, then returns an error instead of blanking. The patch keeps the vello public API unchanged, so a direct cargo build still compiles against the upstream crate; keep it that way. The patch files live in `nix/patches/`.
- The backend is Vulkan only (`Backends::VULKAN`, features `vulkan` and `wgsl`). Keep that set fixed.
- One color space and one alpha convention run from the decoder to the swapchain: a non-sRGB swapchain, every texture `Rgba8Unorm`, straight alpha. Do not mix them.
- The recolor theme is a map the fragment stage runs on a sampled picture, so no texture, no decode and no cache entry ever holds a recolored byte. With recolor off, the window and grid clear to white in a light desktop session and to the naysayer paper in a dark one (`theme::system_prefers_dark()`); recolor always keeps the naysayer paper.
- `MAX_TEXTURE_SIDE` is the decode policy, and `texture::Uploader` clamps every upload to the adapter, so a decoded size never depends on the host.
- `Renderer::render_into` paints the batch into any texture view, which is how a host without a window and the offscreen paints read pixels back.

### Views

- `viewer::Viewer` is the library seam. It holds no window, no surface and no clock: the host owns all three, maps its toolkit into `viewer::Event`, and presents the texture. `main.rs` and `examples/viewer_host.rs` are two hosts of that seam.
- The host renders on demand: input, MCP pushes and `vv_core::wake::Wake` worker completions request a frame; `Viewer::needs_continuous` and `Viewer::next_deadline` schedule running eases, ramps and timers; an idle window paints nothing. `vv_view::viewer::Schedule` is the host-neutral state machine both hosts call: it owns the idle latch, next deadline, acquire-retry pause and frame clock, while the host supplies present mode, visibility, monitor interval and the winit actions. Every async worker calls the shared `Wake` after sending its answer. The default present mode is `Mailbox` with `Fifo` fallback, and continuous animation under `Mailbox` is paced by the monitor refresh; `main.rs` keeps hidden-window polling.
- `Viewer::frame` is the whole of a frame. `main.rs` keeps the window, the surface, the acquire, the present and the CLI, so no view code reads a raw `winit` event.
- One frame runs four private stages under `crates/vv-view/src/viewer/`: `open` loads and moves modes, `gesture` maps input to captures and intents, `advance` moves the view without naming a GPU type, and `compose` draws. `Viewer::frame` only sequences them.
- One `Pane` carries the `--wid` policy, and no view code tests whether the pane is embedded.
- A captured drag grabs the pointer and reads raw device deltas. A free pointer reads the platform position. `Input::capture` owns that swap.
- A lost focus forgets every held key and button and drops the grab, because the releases never arrive.
- The grid decodes and keeps only the cells the window shows, one row above and below included, and a cell that leaves that span drops its thumbnail (`Grid::visible_range`). A cell the window draws small reads the 128 px sidecar and a bigger one the 256 px preview, both raw pixels, so the decode work and VRAM follow the window and not the directory. `Grid::dispatch` caps only the jobs that carry a whole plane, because a cap over every job turns the frame rate into a ceiling on how fast a directory loads.

### Map

- A `.pmtiles` path opens the local vector map, sniffed by its magic. The archive carries no style: `--style PATH` wins, then `<archive-stem>.style.json`, then `style.json` beside the archive, then the bundled OSM OpenMapTiles style, which the Nix build composes from a pinned `openmaptiles/openmaptiles` `fetchFromGitHub` source in `postFetch` (merge `style/style-header.json` with `layers/*/style.json` by `order`; strip upstream `center` and `zoom` so the archive home wins; keep the upstream `OPENMAPTILES-LICENSE.md` beside the styles), builds a dark naysayer variant through `nix/vv-dark-style.jq`, and bakes both in as the `VV_DEFAULT_STYLE` and `VV_DEFAULT_DARK_STYLE` store paths; a direct source build bakes each at compile time when set, or has no fallback. The bundled style has a dark variant; explicit and sidecar styles stay untouched. A PMTiles launch starts the bundled style dark when `GTK_THEME` ends in `:dark`; the detection is one function in `vv_core::theme` so a portal query can replace it. `vv-source::style` reads background, fill and line layers, and symbol text labels. Glyph PBFs, sprites and fill patterns stay skipped. Labels resolve the style's `text-font` stack through the host `fontdb`, fall back to the host sans-serif, and warn once through `tracing` when Noto Sans is missing; a host with no face paints no glyphs. Point and line labels carry halo and collision placement. Point labels stay screen-upright while the map turns; line labels follow their line and flip upright. Label runs lay out in target-zoom pixels and carry an inverse target scale in their transform, so vello resolves glyph outlines at readable font sizes at deep zoom. A fixed lower-left screen-space pass paints the OpenMapTiles and OpenStreetMap credit, and `VV_MAP_ATTRIBUTION=0` disables it for local browsing and tests.
- `vv-source::world` paints the low-zoom Natural Earth 1:110m backdrop: faint land, coastlines, country borders and a locator box around the archive bounds. It fades out between zoom 7.5 and 8.5 and is skipped when the archive spans the world. The Nix build fetches `nvkelso/natural-earth-vector` at tag `v5.1.2` with a sparse checkout of the three GeoJSON layers and packs them into one small blob baked as `VV_WORLD_DATA`; a direct source build bakes it when set. The whole backdrop, locator box and coarse country names turn off with `VV_MAP_WORLD=0` and stay on by default. Coarse country names stay off unless `VV_MAP_WORLD_LABELS=1`, with the default in one constant in `world.rs`.
- `vv-source::pmtiles` maps the local file and reads its v3 header, directories and tiles; `vv-source::mvt` decodes the protobuf geometry in pure Rust. Parsed leaf directories stay in a bounded in-memory cache with per-leaf single-flight parsing, so a lookup searches a block index over decompressed directory bytes instead of re-parsing it. No HTTP client, fetch worker, response cap, retry cooldown or disk tile cache exists. Tile decode and styling newly landed tiles run on Rayon, and the frame drains ready tiles.
- `vv-source::map` owns the projection, style, bounded tile cache and styled primitive list; `vv-source::map_label` lays out label runs and resolves host fonts. `vv-view::map_view` owns the `f64` camera, the local world-zero coordinate box, input and the display-list requests. The map builds primitives in window mapping without migrating the general `Surface` trait to `f64`. The scene list carries path coordinates relative to the local anchor origin, never world-zero coordinates under a translation transform, because `vello` casts path points to `f32` before applying the frame transform. The anchor keeps one fixed plane size across pans, zooms and tile loads so the display pass holds its last paint; its origin follows the camera only past a precision radius.
- Geometry and labels travel as two display lists: the geometry list stays cached across a turn and a scale-factor change, while the label list is keyed by the angle, the visible world box and the host window scale factor, filters fallback labels to the requested tile extents, drops labels whose screen box misses the visible box, and counter-rotates point glyphs while line labels take the road angle plus the map turn. The map paints the label pass after the geometry pass. Label pixel metrics multiply the style's logical pixels by the window scale factor at rest and scale with the frame during a zoom glide; constant screen size during the glide is deferred.
- The scene list holds the visible tile range plus a small lead, while the loaded range keeps one tile of margin for preloading, so off-window geometry does not spend the display-list line budget. A zoom ease styles and picks its tile level from the target zoom and freezes the world bounds it covers, so one glide builds one list and the frame transform moves it, while the anchored world point stays under the cursor. The map assembles its scene list on its own worker (`vv-map-scene`), coalescing queued requests to the newest one, so the frame thread only drains answers and never waits on tile decode or list work; the worker styles missing tiles in parallel on Rayon, merges adjacent same-style features into one path per layer and tile, caches styled primitives in anchor-local coordinates, and rebuilds the list when the tile range or a tile revision lands. A tile that has not decoded yet draws covering cached descendants when they cover its extent, else its nearest cached ancestor, or the cached descendants for the part they cover when no ancestor is cached; each source is clipped to its own or the requested tile extent. The low zoom levels within the preload budget are decoded at map open and pinned outside the LRU cap, and requests carry their ancestor chain down to the archive floor, so a zoom level change keeps the old level on screen until the new tiles land. Line strokes are expanded to flattened fill outlines at the current scale before they enter the scene, because the display pass counts every stroke vertex as curve work and a dense map otherwise spends the display-list buffer budget.
- Map zoom follows the MapLibre convention (a tile spans 512 screen pixels at its own level), so the `vv-core::camera` scale is `2^(zoom + 1)`. A tile level is chosen from that zoom and clamped to the archive range; vectors overzoom the deepest level. The window maps the local box through the existing `region::Frame`, with no per-tile textures. The frame's pan is rotated with the angle so the camera center stays under the window center. The camera pans freely past the archive bounds, as a picture does.
- Map pointer gestures share the picture's capture latches: left drag and holding `f` pan, tapping `f` fills the window at the cursor when the archive does not cover it and does nothing when it does, `Shift+f` or the right button free-zooms, and holding `r` turns the map around the view center with a quarter-turn snap on release while `Shift+r` holds the grabbed point. `q` quits, `g` returns to the archive home and clears the turn, arrows and `h j k l` pan, and the wheel, `+`/`-`, Space and Shift+Space zoom; those discrete zooms ease toward their target while the pointer hold moves directly. `ESC` stays inert. There is no tilt; the `r` turn is the only rotation.

### Protocol

- `mcp::Sink` is the whole wall between the protocol and the picture, so `vv-mcp` names no texture, no device and no window.
- `main.rs` implements that sink as a channel the frame loop drains once per frame, so the frame loop stays the only owner of the view and the main thread never decodes or uploads a pushed picture.
- stdout carries protocol frames only. Every diagnostic rides `tracing` to stderr.
- A scene document that arrives over the protocol is read by the same reader as the file, so the version is checked before the shape on both routes.

## Rules

- Every decoder stays pure Rust: jxl-rs (`jxl`) for JPEG XL, zune-jpeg for JPEG (header-only sniff, direct RGBA8 decode, reduced-IDCT thumbnails and previews), the `image` crate for the other common formats, resvg for SVG and SVGZ, hayro for PDF. The flake carries no CMake, no clang and no bindgen.
- Decode and every pixel resize stay off the main thread, and never move a pixel copy back to it. A main-thread resize freezes the window for seconds on a large image.
- All pixel resize goes through `resample_rgba`, the `fast_image_resize` SIMD path with Lanczos3. Do not call `image::imageops::resize` for a downscale, and keep the `rayon` feature of `fast_image_resize` off, so a resize never spawns nested workers inside a decode job.
- Dispatch decode on sniffed content, never on the file name. A path a converter rule claims and a `.treemap` path are the two exceptions: neither carries content this viewer reads.
  The DOT language has no magic either, so `crates/vv-source/src/dot.rs` ships the one rule this build holds: `oxidot` for a `.dot` or `.gv` file, and the Graphviz `dot` binary when the host holds no `oxidot`. A `[[convert]]` rule of the user reads first.
  A PMTiles archive is sniffed by the `PMTiles` magic before the surface decoders; its style path is `--style` or the sidecar `<stem>.style.json` / `style.json` beside the archive.
- `DecodedImage` fields stay private. `new` and `from_exact` are the entrances, and `width`, `height`, `as_rgba`, `shared_rgba`, `into_rgba` and `into_parts` the ways out, so a wrong buffer never exists to check. The pixel buffer is shared, so cloning an image leaf does not copy its pixels.
- Two motion styles, and a key picks one: auto-repeat steps a discrete move, and a velocity ramp eases a continuous one. Never step a continuous motion on the auto-repeat rate.
- A lost device stops the frame loop with the driver's reason. A recovery path is not written.
- A window that is off screen paints nothing. Read the X map state, never wait for it: no event reports a hide, and a Vulkan surface reports no occlusion either.
- The viewer carries no text layer.
- The thumbnail cache is not optional, because no feature guards the crate. A payload change of an entry bumps `FORMAT`, which rejects every old entry and needs no migration. The entry records its own `Codec`, so a reader never asks which one an entry carries. Both codecs are raw pixels, so no decoder sits between a warm cell and its texture.

## Conventions

- Wrap raw pixel and window primitives in the `crates/vv-core/src/dim.rs` newtypes, and name a span of time with `Duration`. `Rate` stays, because a repeat rate is a frequency and not a span.
  The accessor is `raw()` and never `get()`, `as_f32()` is the crossing into the window mapping, and a public boundary takes the newtype and not the bare primitive.
- A rectangle is `euclid`'s. `dim::Rect` carries `WindowSpace` and `region::Crop` carries `SurfaceSpace`, so a mix of the two fails to compile.
- A scale is `region::Scale`, one factor per axis, carried by `region::Frame` and never by two loose numbers a caller can swap. `Scale::coarsest` is the only way a raster path names a scale for both axes.
- Every `clone` names what it buys, and "the borrow checker complained" is not an answer. A value with more than one holder is an `Arc`.
- A function that only reads takes `&Path`, `&str` or `&[T]`, and takes ownership only when it stores the value. No code clones a pixel buffer.
- A process-wide table is a `LazyLock` or an `OnceLock`, and its docstring names why no owner can pass it down.
- Keep the value layer `const` where it costs nothing. The workspace leaves `clippy::missing_const_for_fn` off, because it would force `const` on accessors that read a runtime handle, and a `const` body refuses a later `debug!` or `Vec` call.
- Public error types derive `derive_more::{Display, Error, From}` (feature `from` on), and each module owns its own error enum. `main.rs` keeps `anyhow`.
- Emit a diagnostic through `tracing` only, and let the binary own the filter, the format and the destination. Nothing below it writes a line by hand.
- The level says who reads the event: `error!` for a failure the viewer absorbed, `warn!` for one the user sees, `info!` for a startup fact, `debug!` for the input geometry and the slow frames, `trace!` for a per-frame press. Values ride the fields and the message stays a short constant event name.
- A hot path reads `tracing::enabled!` once, and a synchronous worker enters a span with a named guard, because `.instrument()` serves an async future.
- Put a note where its reader looks for it. A crate's layer note goes in `crates/<crate>/src/lib.rs`, a module's internals in the module `//!` docstring, and a rule that spans layers here. A note one function needs goes on that function.
- A comment earns its line only when it names what the code cannot show: an external behavior, an invariant, a phase order, a failure the naive version has, or the one-line summary of a public item. A doc comment keeps its summary and its fenced examples; its body goes when the signature and the code already say it.
- Write about the subject, not the document. No changelog, no measured history, and no restating a fact the README or a doc comment already states.

## Testing

- Unit tests sit beside the module they cover, integration tests in `crates/vv-cli/tests/`, and the MCP server runs in two layers: an in-memory duplex against a fake sink, and a child process over real stdio.
- A behavior change ships a test beside the code it changes.
- A test that compares two painters asserts a tolerance and never a pixel budget. Where two painters must agree, compare against a raster of the same plane rather than a stored expectation.
- The sandbox resolves no system font, so a test asserts glyph pixels only where a face resolves, or commits a font into itself.
- `proptest` covers the pure helpers of `region`, the grid layout, the visual selection, the resize fit and the ramp. Failure persistence stays off, no `proptest-regressions/` entry exists, and a saved case becomes a plain `#[test]` with its shrunk values written out.
- A test builds its cache with `Cache::in_dir` over a temporary directory and never with `Cache::new()`, because that one fills the cache of the user.
- Neither a test nor an example inits a subscriber.

## Open work

- Track every open item in git-bug, one bug per feature (`git bug bug` lists them), and close it there. This file holds no item list.
- Add video playback (mpv inspiration). The backend stays open.
