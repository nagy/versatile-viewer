# AGENTS.md — versatile-viewer

## Purpose

`vv` is a fast image, document and local-map viewer for X11, after nsxiv and mpv, built as a Rust workspace of seven libraries and one binary (`vv`).
Runtime floor: X11 and Vulkan. Toolchain floor: Rust 1.99 (edition 2024).
Every decoder and the renderer are pure Rust, so the build compiles no C. License: AGPL-3.0-or-later.

## Layout

- `crates/` — the seven libraries (`vv-core`, `vv-pixels`, `vv-cache`, `vv-gpu`, `vv-source`, `vv-view`, `vv-mcp`) and `vv-cli`, which owns `main.rs` (bin `vv`), integration tests and examples and has no library target.
- `docs/` — `adr/` decision records and `measurements/` budget numbers.
- `flake.nix` — `nagy.rust` member packages and checks, dev shell, treefmt settings and bundled map-style and world-data derivations.
- `nix/` — `vv-module.nix` NixOS module, `vv-dark-style.jq` dark style transform and `patches/` vello vendor patches.
- `Cargo.toml` — virtual workspace manifest: member globs, shared package metadata, Rust floor, release profile and workspace clippy table.

## Build and test

- `nix flake check` — the gate. Run it before done, together with `nix build .#default` to prove the shipped binary.
- `nix build .#checks.tests` — narrow workspace test loop, headless GPU paints included.
- `nix fmt` — format the tree. Never run a formatter standalone.
- `nix develop -c cargo test -p vv-cli --test gpu_offscreen -- --ignored` — run the ignored headless GPU paints against the dev shell's lavapipe driver and `VV_GPU_REQUIRED=1`.
- `nix build .#<member>-doc` — build one member's rustdoc tree.

## Architecture

A path becomes a `Surface` rendering a `View` (plane, optional region, `Scale`) into RGBA pixels uploaded to a texture, or a `scene::Primitive` display list drawn at window zoom; a map is a third launch path driven by `map_view` rather than a `Surface`.

Dependencies run one way: `vv-core` <- `vv-pixels` <- {`vv-gpu`, `vv-cache`, `vv-source`} <- `vv-view` <- `vv-cli`, with `vv-mcp` naming `vv-core` alone ([ADR 0004](docs/adr/0004-split-one-crate-into-a-workspace.md), [ADR 0005](docs/adr/0005-split-the-cache-out-of-the-source-layer.md)).

### vv-core and vv-pixels

- `vv-core` owns `dim` newtypes, `region` (`Scale`, `Frame`, `Crop`, `region_sel`), colors, `scene`, `theme`, motion ramps, camera math and push/status types; it names no window or GPU type.
- `vv-pixels` owns `DecodedImage` (shared `Arc` RGBA storage, private fields), `resample_rgba`, `downscale_rgba` and ThumbHash placeholders.

### vv-source

- Every backend answers `Surface`: `render_whole` for a whole plane, `render` for a region-anchored backend (SVG tree, PDF rasterizer); a region a backend cannot serve returns `SurfaceError::Unsupported`, never the whole plane.
- `sign.rs` sniffs content once into a `Kind`; `routed_open` checks `.treemap` extension first, then `%PDF-`, then `sign::detect_with_dimensions`, falling back to a converter rule only when sniffing finds nothing known.
- JPEG uses `zune-jpeg` (`jpeg.rs`: header-only sniff on the mapping, direct RGBA8 decode, smallest reduced-IDCT ratio covering the target for thumbnails and previews, full decode for lossless/DNL). JPEG XL uses `jxl` progressive decode in `decode.rs`; other rasters use `image`.
- SVG/SVGZ parse with `usvg` and rasterize with `resvg`/`tiny-skia`: long side clamped to 1024–8192 px, grid cells painted directly at 256 px, cold cell shape read from a size-only parse, and the image view repainting only the visible region after motion rests (one region paint at a time).
- PDF uses `hayro` and previews coarsely before full pages. Documents of two or more planes open through `open_book_surface` as one tall spread-stacked plane (`book.rs`); the grid uses `open_surface` and shows page 0.
- `convert.rs` runs argv without a shell on stdin to SVG/PDF stdout, kills on timeout or output cap, and caches by argv plus source bytes; user and system rules read before `dot.rs`'s built-in rule (`oxidot -Tsvg` on `PATH`, else `dot -Tsvg`, chosen once at table build).
- A display list comes from `display` or box-scoped `display_box` in unscaled surface units; scene documents are list-only, not `Surface` values, with no raster behind them and no worker to install.

### vv-gpu and vello

- One instanced-quad pipeline draws pictures, veils, borders and fills. The display-list pass is the only `vello` code in the tree, and the quad pipeline composites its target once.
- `Renderer::render_into` paints into any host texture view (offscreen readback and library hosts). `MAX_TEXTURE_SIDE` governs decode policy while `texture::Uploader` clamps each upload to `min(adapter_limit, MAX_TEXTURE_SIDE)`.
- `vello` and `vello_encoding` 0.12.1 are patched in `flake.nix` through `nagy.rust.cargoVendorPatches` (`nix/patches/`): `render_to_texture` checks bump counters and retries grown buffers up to the device binding limit, then returns an error instead of blanking.
- Scene glyph runs are checked against their font bytes and face index before vello parses them; a bad run drops with `warn!` and the frame paints on.

### vv-cache

- Entries live under `$XDG_CACHE_HOME/vv/` (`thumbnails/`, `converted/`) under the hex SHA-256 of the canonical path.
- A thumbnail header holds source stamp (length and mtime), dimensions and a ThumbHash; the payload is raw RGB8 or RGBA8 pixels named by the entry's `Codec` (128 px compact sidecar and 256 px preview per source), so warm reads run no image decoder.
- `FORMAT` changes reject old payloads without migration, and per-run writes stop at a shared atomic byte budget; no cache home turns the cache off.

### vv-view

- `viewer::Viewer` is the host seam: it holds no window, surface or clock. `main.rs` and `examples/viewer_host.rs` are two hosts; `main.rs` keeps window, surface, acquire, present and CLI, so view code never reads a raw `winit` event.
- `Viewer::frame` only sequences four private stages in `crates/vv-view/src/viewer/`: `open` (loads and mode moves), `gesture` (captures and intents), `advance` (view motion without GPU types) and `compose` (drawing).
- Rendering is on demand ([ADR 0012](docs/adr/0012-render-on-demand-and-present-mailbox.md)): input, MCP pushes and `vv_core::wake::Wake` completions wake the loop; every async worker signals `Wake` after sending. `viewer::Schedule` owns the idle latch, next deadline, acquire-retry pause and frame clock; `needs_continuous` and `next_deadline` expose eases and timers. Present mode defaults to `Mailbox` with `Fifo` fallback, monitor-paced during continuous frames; `main.rs` polls hidden windows for map-state changes.
- One `Pane` carries the `--wid` policy so view code never branches on being embedded. Embedded panes poll container geometry about 20 times a second and never resize their own X11 window.
- Captured drags grab the pointer and read raw travel (`Input::capture`); free pointers read platform position. Lost focus clears held keys and buttons and releases the grab.
- The grid decodes and retains cells in `Grid::visible_range` (window rows plus one row above and below), dropping textures outside it to ThumbHash placeholders; small cells read the 128 px entry and larger ones the 256 px preview. `Grid::dispatch` caps only whole-plane jobs, never every job (which would tie load rate to frame rate).
- Region selection is purely visual (`st.selection` drives `draw_selection`); grid visual selection highlights cells and dims others without changing `Enter`'s cursor-cell open.
- Book spread steps glide via `spread_aims`, encoding display-list bands of nearby spreads while idle so glide frames draw sharp patches rather than the whole-book raster.

### Map

- Local data path only: `pmtiles.rs` mmaps a v3 archive and caches parsed leaf directories in a bounded single-flight cache over a block index on decompressed bytes; `mvt.rs` decodes protobuf geometry. No HTTP client, fetch worker, retry state or disk tile cache exists.
- `style.rs` handles background, fill, line and symbol text layers and skips glyph PBFs, sprites and fill patterns. `map_label.rs` resolves `text-font` through host `fontdb` with host sans-serif fallback and one `warn!` when Noto Sans is missing; halo and collision placement keep point labels screen-upright and line labels along the road angle plus map turn, flipped upright. Glyph runs carry inverse target scale in their transform so vello resolves outlines at readable sizes at deep zoom. The OpenMapTiles/OpenStreetMap credit paints in a fixed screen-space pass.
- `map.rs` owns projection, style and bounded tile cache; `map_view.rs` owns the `f64` camera and local anchor box without moving `Surface` to `f64`. MapLibre zoom convention: a tile spans 512 screen pixels at its own level, so `camera` scale is `2^(zoom + 1)` and levels clamp to the archive range while vectors overzoom the deepest level.
- Scene path coordinates stay relative to the local anchor origin because vello casts path points to `f32` before applying the frame transform. The anchor plane size stays fixed across pans, zooms and tile loads so the display pass keeps its last paint; the origin follows the camera only past a precision radius. Window mapping uses `region::Frame` with pan rotated by the map angle and no per-tile textures.
- Geometry and labels travel as two display lists, labels painted second: geometry stays cached across turns and scale-factor changes; the label list keys on angle, visible world box and host scale factor, culls fallback labels to requested extents and off-screen boxes, and counter-rotates point glyphs. Label metrics use window scale factor at rest and scale with the frame during a zoom glide.
- The `vv-map-scene` worker coalesces queued requests to the newest, styles missing tiles on Rayon, merges adjacent same-style features per layer and tile, caches anchor-local styled primitives, and rebuilds only when tile range or tile revision changes. The scene list holds the visible range plus a small lead while the loaded range keeps a one-tile preload margin. A zoom ease picks level and freezes world bounds from the target zoom so one glide moves one list by frame transform.
- Undecoded tiles draw covering cached descendants when they cover the whole extent, else the nearest cached ancestor, else covering cached descendants for the part covered; each source is clipped to its own or the requested extent. Low zoom levels within the preload budget decode at open and pin outside the LRU cap, and requests carry their ancestor chain to the archive floor.
- Line strokes are expanded to flattened fill outlines at the current scale before entering the scene, because the display pass counts stroke vertices as curve work and dense maps otherwise exhaust the display-list buffer budget.
- `world.rs` draws the Natural Earth 1:110m land/coastline/border backdrop and archive locator box, fading between zoom 7.5 and 8.5 and skipping world-spanning archives; `WORLD_DEFAULT` and `WORLD_LABELS_DEFAULT` hold the defaults beside the env parsing. `flake.nix` packs the three pinned GeoJSON layers into `VV_WORLD_DATA`.
- `flake.nix` merges pinned OpenMapTiles `style/style-header.json` and `layers/*/style.json` by `order`, strips `center` and `zoom` so archive home wins, keeps `OPENMAPTILES-LICENSE.md` beside the output, builds the dark variant with `nix/vv-dark-style.jq`, and bakes `VV_DEFAULT_STYLE` and `VV_DEFAULT_DARK_STYLE`. Source builds bake only when those variables are set at compile time. `set_dark` switches only the bundled style; `theme::system_prefers_dark()` (`GTK_THEME` ending in `:dark`) is the single dark-detection function so a portal query can replace it.

### vv-mcp

- `mcp::Sink` is the entire boundary between protocol and picture; `vv-mcp` names no texture, device or window.
- `main.rs` implements `Sink` as a channel the frame loop drains once per frame, keeping the frame loop the sole owner of the view while decode and upload stay off the main thread.
- File and protocol scene documents pass through the same reader, which checks `version` before shape on both routes.

## Rules

- Keep decoders and the renderer pure Rust (`jxl` for JPEG XL, `zune-jpeg` for JPEG, `image` for other rasters, `resvg` for SVG/SVGZ, `hayro` for PDF); do not introduce CMake, clang, bindgen or C-backed codec crates.
- Dispatch raster and PDF decode on sniffed content, never the file name; `.treemap` and converter fallback are the only extension routes (`open_surface_sniffs_content_over_extension` in `surface.rs`).
- Keep decode, pixel resize and pixel copies off the main thread.
- Route every pixel resize through `resample_rgba` (`fast_image_resize` SIMD Lanczos3); do not call `image::imageops::resize` for downscales, and keep `fast_image_resize`'s `rayon` feature off so resizes never nest workers inside decode jobs.
- Keep one color and alpha convention end to end: non-sRGB swapchain, `Rgba8Unorm` textures and straight alpha. Never store recolored bytes in a texture, decode or cache entry; recolor runs only as the fragment-stage map on plain pixels.
- A frame draws the display list or the raster for a plane, never both; drawing both doubles antialiased edge alpha.
- Keep `DecodedImage` fields private and construct only through `new` and `from_exact` so an ill-sized buffer cannot exist.
- Keep two motion styles distinct: auto-repeat steps discrete moves, velocity ramps ease continuous moves; never step a continuous motion at the auto-repeat rate.
- Start motions only from a key press this window saw go down: ignore X11 synthetic replay and its auto-repeat, and drop all held keys, buttons and grabs on focus loss (covered by input and gesture tests in `vv-view`).
- Stop the frame loop with the driver's reason on device loss; do not write a recovery path.
- Paint nothing in an off-screen window by reading the X map state, never by blocking; no event reports a hide and a Vulkan surface reports no occlusion.
- Do not add a UI text-widget layer: labels and map credits draw as scene `Glyphs` primitives.
- Keep the backend Vulkan-only (`Backends::VULKAN`, wgpu features `vulkan` and `wgsl`); keep the `vello` vendor patches' public API unchanged so direct cargo builds compile against upstream vello.
- Keep the thumbnail cache unconditional (no Cargo feature) and raw-pixel encoded, bumping `FORMAT` on every payload layout change.
- Write MCP frames to stdout and nothing else; all diagnostics go through `tracing` to stderr.

## Conventions

- Wrap pixel and window primitives in `crates/vv-core/src/dim.rs` newtypes at public boundaries; read them with `raw()` (never `get()`) and cross into window math with `as_f32()`.
- Use `Duration` for time spans and `Rate` for frequencies.
- Use `euclid` rectangles through `dim::Rect` (`WindowSpace`) and `region::Crop` (`SurfaceSpace`) so mixing spaces fails to compile.
- Carry scales as `region::Scale` inside `region::Frame`, never two loose axis factors; `Scale::coarsest` is the only raster shorthand for both axes.
- Name what every `clone` buys; share multi-holder values with `Arc` and never clone a pixel buffer.
- Take `&Path`, `&str` or `&[T]` when only reading; take ownership only when storing.
- Put process-wide tables in `LazyLock` or `OnceLock` with a docstring explaining why no owner can pass them down.
- Keep value functions `const` where their bodies allow, and leave `clippy::missing_const_for_fn` off.
- Match all variants on local enums; put wildcards only on foreign enums under `#[allow(clippy::wildcard_enum_match_arm, reason = "...")]`.
- Derive public errors with `derive_more::{Display, Error, From}` (feature `from` on) in one error enum per module; `main.rs` uses `anyhow`, and user-facing errors print `{e}` (`Display`), not `{e:?}`.
- Emit diagnostics only through `tracing` below the binary, which owns subscriber, filter, format and stderr; nothing below writes lines by hand.
- Pick levels by reader: `error!` absorbed failure, `warn!` user-visible failure, `info!` startup fact, `debug!` input geometry and slow frames, `trace!` per-frame events; put values in fields and keep the message a short constant event name.
- Read `tracing::enabled!` once on hot paths and enter spans on synchronous workers with a guard; reserve `.instrument()` for async futures.
- Put crate notes in `src/lib.rs`, module internals in `//!`, single-function notes on the function and cross-layer rules here; keep doc comments to summary and fenced examples when the signature says the rest.
- Comment only what code cannot show: external behavior, invariants, phase order or a naive version's failure. Write about the subject, with no changelogs, measured history or restated README prose.
- Read every why-comment on a `flake.nix` knob before changing it, and add one when adding a knob.
- Write commit messages as `<area>: <imperative summary>` (`view: ...`, `source: ...`, `docs: ...`), one semantic commit per task.

## Testing

- Put unit tests beside their module, integration tests in `crates/vv-cli/tests/`, and test MCP at two layers: in-memory duplex against a fake sink, and a child process over real stdio.
- Ship a test beside the code for every behavior change.
- Compare two painters against a raster of the same plane with an asserted tolerance, never a pixel budget or stored pixel expectation.
- Assert glyph pixels only where a font face resolves (Nix checks pin DejaVu via `FONTCONFIG_FILE`), or commit a font fixture for the test.
- Use `proptest` on pure helpers of `region`, grid layout, visual selection, resize fit and ramps; keep failure persistence off and record shrunk failures as plain `#[test]` cases with literal values, never `proptest-regressions/` files.
- Build test caches with `Cache::in_dir` over a temporary directory, never `Cache::new()` (which writes the user's cache).
- Never initialize a tracing subscriber in a test or an example.

## Dependencies

| Name | Required or optional | Why |
|---|---|---|
| Rust 1.99 | required | edition 2024, `as_chunks_mut` and `vv-core` `const` value layer |
| `wgpu` (`vulkan`, `wgsl` features) | required | Vulkan device, swapchain and quad pipeline |
| `vello`, `vello_encoding` 0.12.1 | required | display-list pass, patched via `cargoVendorPatches` |
| `jxl`, `zune-jpeg`, `image` | required | pure-Rust JPEG XL, JPEG and common raster decoding |
| `resvg` (`usvg`, `tiny-skia`), `hayro` | required | pure-Rust SVG and PDF rendering |
| `fast_image_resize` (no `rayon` feature), `rayon` | required | single-path SIMD resize and explicit worker pools |
| `oxidot` or Graphviz `dot` executable on `PATH` | optional at runtime | external argv for the built-in DOT rule; `vv` chooses once at table build, so restart after installing |
| `fontdb` and host fonts (Noto Sans recommended) | crate required; fonts optional at runtime | map and SVG text faces; NixOS module adds `pkgs.noto-fonts` |

## Workflow

- Track every open item in local git-bug (`git bug bug` lists them; storage lives in `refs/bugs/*`), one bug per feature or a labelled epic. `AGENTS.md` holds no item list.
- Never push or pull `refs/bugs/*` to any remote and never configure a git-bug bridge.
- Pass `--non-interactive` and redirect `</dev/null` on every `git bug` call, and use `-F <file>` for multi-paragraph bodies.
- Write imperative, one-clause titles under 70 characters and `**Problem.**` / `**Decision.**` / `**Check.**` body sections (epics omit `Check`, carry `epic` and `epic:<slug>` labels).
- Close and prune completed bugs (`git bug bug status close <id>` then `git bug bug rm <id>`); close rejected proposals and keep them with `status:rejected`. Never delete refs with `git update-ref -d` (it leaves the gob cache stale).
- Keep user-facing keys, formats, converters, scene documents, MCP, embedding and every environment variable in `README.org`: read it before changing one, update it in the same change, and never copy those tables here.
- Record architectural decisions as ADRs in `docs/adr/` and measured budgets in `docs/measurements/`; cross-layer invariants that must guide every edit belong in this file.
