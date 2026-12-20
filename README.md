# versatile-viewer (`vv`)

A fast, keyboard-driven image and document viewer for X11, inspired by nsxiv
and mpv. Open one file or a directory grid, pan and zoom with the keyboard or
mouse, and read PDF or converted documents as a continuous book. JPEG XL is a
first-class format. Video comes later.

**Choose your path**

- **Use the viewer:** [quick start](#quick-start),
  [everyday controls](#everyday-controls),
  [formats](#formats-and-viewing), and the [full key reference](#keys).
- **Integrate it:** [converters](#converters),
  [scene documents](#scene-documents), [MCP](#mcp), and
  [embedding](#embedding).
- **Contribute:** [development](#development) and
  [architecture](#architecture).

## Quick start

### Requirements

The viewer needs X11 and a Vulkan driver. The Nix build bakes in the loader and
the X11 libraries through rpath, and the driver comes from the host
(`/run/opengl-driver` on NixOS).

Outside Nix, `cargo build --release` and a `libvulkan.so.1` with the X11
libraries are enough. Every decoder and the renderer are pure Rust, so no C
toolchain is necessary.

### Run

From a checkout with Nix:

```sh
nix run . -- <image-path-or-directory>
```

A file opens in the image view. A directory opens a grid of its images, where
`Enter` opens the selection, and a directory that lists one image opens that
image directly: one cell is no grid, so there is no grid mode to return to.

Without Nix, build once and run the binary:

```sh
cargo build --release
./target/release/vv <image-path-or-directory>
```

`vv --help` lists every flag, and `vv --version` prints `vv 0.1.0`. The
[MCP](#mcp), [scene](#scene-documents), [map](#map), and [embedding](#embedding)
sections show the other launch modes.

### Everyday controls

| Key | Action |
| --- | --- |
|`Enter` / `Ctrl+M`|open the selected grid entry / return to the grid|
|`Esc`|return from the image view to the grid; never quits, and inert with one image|
|`h j k l` / arrows|move the grid selection / pan the image|
|`+` / `-` / mouse wheel|zoom|
|`n` / `p`|next / previous image|
|`g` / `G`|first / last image|
|`f`|open the cell under the cursor / fill-zoom at the cursor|
|`Shift+T`|toggle the dark recoloring theme and bundled dark map style|
|`q`|quit|

The [full key reference](#keys) covers fitting, books, visual selection, region
selection, rotation, mouse gestures, and the source's own zoom.

## Formats and viewing

`vv` decides the decoder from the file content, not the file name. A converter
rule and a `.treemap` path are the two exceptions.

| Input | What opens |
| --- | --- |
|JPEG XL|a progressively decoded image, with a full-size preview before all bytes arrive|
|PNG, JPEG, WebP, GIF, BMP, TIFF, TGA|a raster image|
|SVG, SVGZ|a vector picture that repaints sharply at the current zoom|
|PDF|a book whose spreads stack into one tall plane|
|DOT (`.dot`, `.gv`)|the graph `oxidot` lays out, painted as an SVG picture|
|a format claimed by a [converter rule](#converters)|the converter's SVG picture or PDF book|
|any `.treemap` path|the sample treemap; the file itself carries no data|
|PMTiles (`.pmtiles`)|a local vector map styled by its sidecar style JSON|

### JPEG XL and raster images

JPEG XL decodes through [jxl-oxide], which is pure Rust and needs no libjxl C
library. The decoder streams: a blurry preview at full size appears long before
all bytes arrive. The stream reads from a memory map, so a large file needs no
extra copy. Common formats (PNG, JPEG, WebP, GIF, BMP, TIFF, TGA) decode through
the [image] crate.

### SVG and SVGZ

SVG and SVGZ rasterize through [resvg], which is pure Rust and needs no cairo.
The viewer sniffs the file head, parses the document with usvg, and paints it
with tiny-skia. A vector file has no pixel size of its own, so the long side
bakes at the declared size clamped into 1024..=8192 px. An icon then zooms
without turning to mush, and a huge viewBox lands on the texture limit. Text
renders with the host fonts, an embedded PNG image renders, and SVGZ
decompresses under a size cap.

The grid paints a vector cell straight at 256 px, so a cell never paints a
full-size pixmap and then shrinks it. The image view keeps the parsed tree and
repaints the region its window shows, at the scale it shows it. A deep zoom then
never stretches the base raster, because the paint area follows the window and
not the document. One paint runs at a time, and a repaint runs once the view
holds still. A cold vector cell measures its shape from a parse of the size
alone. The grid and the image fit then never wait for the decode.

### PDF and Typst

PDF rasterizes through [hayro], also pure Rust with no C dependency. A document
shows as a book. The cover page sits alone in the first spread, and the pages
then pair up. Every spread stacks in one tall figure, so the whole document is
visible at once.

A page counts PostScript points. A region render rasterizes only the rect the
window shows. The image view repaints the visible region after a zoom rests, so
a deep zoom of a page never stretches a raster. A coarse preview lands first,
because rasterizing a page takes a moment. The grid thumbnail stays the cover
page, so a cell never holds a second page.

A Typst source converts through the [typst] CLI to a PDF when a
[converter rule](#converters) names it. It then renders through that same path,
so it shows as the same book and zooms sharply for the same reasons.

### Treemaps

A `.treemap` file shows a treemap. The file carries no data: any `.treemap` path
draws the sample tree of `crates/vv-source/src/treemap.rs`, so the extension
asks for a map rather than for a document to read. The layout is the squarified
one of Bruls, Huizing and van Wijk, so a weight reads as an area. The plane
takes the shape of the window, so the map covers every edge and no background
shows between two rectangles.

A label takes the largest size its own rectangle leaves room for, so a wide
group carries a big header and a small tile a small caption that a zoom makes
readable. `Ctrl++` and `Ctrl+-` (or `Ctrl` with the wheel) move the size the map
allows its labels, between half and four times what it allows at rest: a group's
band grows with its header, so the tiles below it lay themselves out again in
what is left, and a caption grows only where its own rectangle leaves the room.
A wheel notch names a level and the map glides to it, so a scroll reads as the
tiles rearranging and never as a jump of the whole map.

### Map

A `.pmtiles` file opens as a local vector map: one PMTiles v3 archive holds
every tile, and no server, network worker or on-disk tile cache sits behind it.
The archive carries no style, so `--style` wins when given; otherwise the viewer
reads `<archive-stem>.style.json`, then `style.json`, beside the archive, and
the packaged build falls back to the bundled OSM OpenMapTiles style when neither
exists: Nix builds it from the pinned upstream style snippets, merging them by
`order` and keeping the archive's own opening center and zoom, and a dark
naysayer variant from the same merged document through `nix/vv-dark-style.jq`.
A source build bakes `VV_DEFAULT_STYLE` and `VV_DEFAULT_DARK_STYLE` at compile
time when set, and otherwise has no bundled fallback. A `.pmtiles` launch starts
the bundled style in its dark variant when `GTK_THEME` ends in `:dark` (for
example `Adwaita:dark`); an explicit `--style` or sidecar style stays untouched.
`Shift+T` switches the bundled style between light and dark and recolors
pictures with the same palette; its first press on a dark-start map returns the
map to light. A fixed
lower-left label credits OpenMapTiles and OpenStreetMap contributors, taking the
naysayer tan and paper with the dark style; `VV_MAP_ATTRIBUTION=0` hides it for
local browsing and tests. A
style gives the opening center and zoom, background, fill and line layers, and
symbol text layers. Glyph PBFs, sprites and fill patterns are skipped; icons are
not drawn in this cut. Text
labels take the host font stack through the system font database, fall back to
the host sans-serif, and warn once on stderr when Noto Sans is missing. Point and
line labels get halo and collision placement. Point labels stay screen-upright
while the map rotates; line labels follow their line and flip upright to stay
readable. Label text has the style's logical pixel size multiplied by the host
window's scale factor, so a HiDPI display keeps that logical size, and scales
with the map during a zoom glide.

At low zoom a public-domain Natural Earth 1:110m backdrop paints faint land,
coastlines and country borders under the map, with a locator box around the
archive bounds. It fades out between zoom 7.5 and 8.5 and stays off for an
archive that already spans the world. `VV_MAP_WORLD=0` turns the whole
backdrop, locator box and coarse country names off; it stays on by default.
Nix fetches Natural Earth at tag `v5.1.2` with a sparse checkout of the three
GeoJSON layers and packs them into one small blob baked as `VV_WORLD_DATA`; a
source build bakes the same variable at compile time when set. Coarse country
names are off by default; `VV_MAP_WORLD_LABELS=1` enables them at low zoom, and
the default is one constant in `crates/vv-source/src/world.rs`.

Tile decoding, scene-list styling and assembly, and the display-list encode all
stay off the main thread, so the frame keeps moving the old list while newer
tiles decode. The geometry and the labels travel as two display lists, so the
label list can counter-rotate the glyphs while the map geometry turns. The map
paints through that pass, so zooming past the archive's deepest tile level stays
sharp and no texture is kept per tile. `h j k l` or the arrows pan, a left drag
or a held `f` pans with the captured pointer, an `f` tap fills the window at
the cursor when the archive does not cover it and does nothing when it does,
`Shift+f` and the right button free-zoom, `r` held turns the map around
the view center with a quarter-turn snap on release, `Shift+r` holds the point
under the pointer, the wheel, `+`, `-`, `Space` and `Shift+Space` zoom, `g`
returns to the archive home and clears the turn, and `q` quits. A discrete zoom
eases toward its target like the image wheel zoom, and a tile that has not
decoded yet draws covering cached descendants when they cover it whole, else its
cached ancestor, or the cached descendants for the part they cover when no
ancestor is cached, so the last map stays on screen while new tiles land. The map
preloads and pins its low zoom levels within a bounded tile budget, so zooming
out to them finds a decoded level already on screen. The map pans freely past its archive bounds like a picture. The
window title shows the zoom and the geographic center. There is no tilt; the
`r` turn is the only rotation.

## Directory grid and thumbnails

Thumbnails render in a directory grid that fills the window. They decode in
parallel on a background pool and sort in natural order (`img2` before
`img10`). Every downscale runs through [fast_image_resize] (SIMD, Lanczos3).
That covers the grid thumbnail, the texture cap, the progressive preview and
the blurred background.

The grid thumbnails cache in `$XDG_CACHE_HOME/vv/thumbnails/`, so a second
launch of a directory reads its thumbnails from the disk instead of decoding the
files.

A file keeps two entries, both plain pixels: the preview at 256 px, which the
image view draws as a full-frame placeholder while the real decode catches up,
and the sidecar at 128 px, the same thumbnail at a quarter of the bytes. An
entry carries RGB8 when no pixel is transparent and RGBA8 when one is, so a read
costs the file read and nothing else: no decoder runs, and a warm launch is
bounded by the bytes it reads and not by a codestream per cell. The pixels take
their size on disk, so the two sizes are what keeps a directory inside a 256 MB
write budget per run.

The grid decodes and keeps only the cells the window shows, one row above and
below included, and a cell that scrolls away drops its texture back to its
ThumbHash. A cell the window later draws past what the sidecar covers decodes
the preview once, so a zoomed-in grid keeps its detail.

Opening a cell shows the thumbnail that cell holds while the source decodes, so
a small cell starts a little soft until the decode lands and leaves the preview
in the cell.

An entry's header carries a [ThumbHash] of the thumbnail (at most 32 bytes), so a
warm launch paints every cell from a header read of about 200 bytes, before any
entry loads.

The cache keeps its entries after the viewer exits, so the next launch starts
warm. A stale entry re-decodes, and a deleted image leaves its thumbnail to the
user.

The cache always compiles. `VV_CACHE=0` turns it off for one run, so every
launch decodes every file.

## Keys

| Key | Grid view | Image view |
| --- | --- | --- |
|`q`|quit|quit|
|`Enter` / `Ctrl+M` / `Esc`|open selection / clear visual selection|return to grid / (inert alone, and inert while the grid holds one cell)|
|`h j k l` / arrows|move selection (auto-repeat)|pan (hold: eased speed ramp)|
|`Shift+h/l`|move selection, double step|pan and free zoom, double speed|
|`Shift+j` / `Shift+k`|move selection, double step|pan, double speed; in a book: one spread per press on the next / previous spread|
|`Page-down` / `Page-up`|—|in a book: one spread per press on the next / previous spread (same step as `Shift+j` / `Shift+k`)|
|`Space` / `Shift+Space`|—|next / previous image|
|`Backspace`|—|previous image|
|`n` / `p`|—|next / previous image|
|`g` / `G`|first / last entry|first / last image|
|`W` / `Shift+W`|—|fit-down / fit-all|
|`e` / `Shift+E`|—|fit width / fit height|
|`t`|—|toggle fit-all / fill|
|`Shift+T`|recolor every thumbnail|recolor the picture|
|`a`|—|toggle smooth / pixelated filter|
|`f`|open cell under cursor|fill-zoom at cursor / zoom out / back to grid (hold: pan)|
|`Shift+f` (hold)|—|free zoom by mouse travel: up zooms in, down zooms out (continuous)|
|`f` then `Shift`|—|while `f` is held, Shift switches the pan drag over to the free zoom, anchored at the view center|
|right-drag (hold)|—|free zoom by mouse travel, the same gesture as `Shift+f`; with the left button also down the picture pans while it scales|
|`r` (hold)|—|rotate by mouse travel: down turns clockwise, up turns counter-clockwise; the release snaps a near quarter turn|
|`Shift+r` (hold)|—|rotate around the mouse point instead of the image center|
|`v` / `V` / `Ctrl+v`|visual selection: charwise / linewise / blockwise (dims the other cells)|region selection (hold `v` and drag; hold inside it to move it)|
|`Shift+v` (hold)|—|region selection with equal sides (square)|
|`o`|swap visual anchor and cursor|—|
|`+` / `-`|zoom thumbnails|free zoom (hold: eased ramp)|
|`Ctrl++` / `Ctrl+-`|—|the source's own zoom (hold: eased ramp): a treemap's label scale, which lays its tiles out again; on a source without one, the picture's free zoom|
|`Ctrl+j` / `Ctrl+k`|move selection|free zoom in / out (hold: eased ramp)|
|mouse wheel|scroll (when zoomed in)|free zoom (25% steps, anchored)|
|`Ctrl`+wheel|—|the source's own zoom, eased over a notch (a treemap's label scale); on a source without one, the picture's free zoom|
|mouse side buttons|—|next / previous image|
|left-drag|blockwise visual selection (`Ctrl+v` style)|pan|
|click / click again|select / open|—|

`Esc` never quits the program.

A motion starts only at a key press this window saw go down. A window manager
that binds `l` for a workspace switch still holds that key when `vv` arrives,
and X replays it as a synthetic press. `vv` ignores that replay and the
auto-repeat after it, so a pan never starts from a key another window owns.

A right-drag zooms by vertical mouse travel, and a left-drag pans. Hold both
and the two run in one gesture: the picture follows the pointer and scales with
it as the drag travels. A zoom hold anchors the picture point under the pointer,
and that anchor drifts toward the window center as the scale runs, so a long
zoom recenters. Releasing one button leaves the other's motion going, and the
pointer comes back where the gesture grabbed it only once both let go.

### Region selection

`v` in the image view selects a region. Hold `v`, drag the rectangle, and
release. The rest of the picture dims by the same amount as the grid cells
outside a visual selection, and a bright border marks the region. The region
stays while the view pans, zooms and turns, because it belongs to the picture
and not to the screen.

`Shift+v` keeps both sides equal. Hold `v` inside a kept region and drag to move
it: the rect keeps its size and its edges stop at the picture border.

A `v` press and release without travel drops the region, unless the press
landed inside it, which commits nothing. `Esc` drops the region too, and stays
in the image view until the second press, which returns to the grid only when
that grid holds more than one cell.

### Recoloring theme

`Shift+T` recolors every picture: the grid thumbnails, the blurred background
and the image view alike. A page drawn on white paper with black ink becomes tan
ink on a dark blue-green page, and a color between the two keeps its hue as its
lightness travels, so a chart's red line and its legend stay readable. The same
key turns it back. Nothing decodes or uploads again either way: the map runs in
the fragment stage as each picture is composited, so the toggle is one uniform
write and the next frame, and the thumbnail cache keeps plain pixels. On a map
the same key also switches the bundled OpenMapTiles fallback to its dark
naysayer style; an explicit or sidecar style stays untouched.

When recolor is off, the window and grid background is white in a light desktop
session and the naysayer paper in a dark one, as `theme::system_prefers_dark()`
reports it. Recolor always keeps the naysayer paper so its pages have no seam.

The two colors are `THEME` in `crates/vv-core/src/theme.rs`: `paper` is what
white becomes and `ink` what black becomes, and the paper is the window
background itself, so a recolored page fills the window with no shade of another
color at its edge. In the grid each cell draws a plate a shade off the page
(`theme::PLATE`), because a page that ends in the background would otherwise
leave no cell boundary to see. The map is the reference one Zathura runs, so a
page reads the same in both.

### Books

A PDF opens as a book, and so does any source a converter answers with a PDF.
The cover page sits alone, the pages then pair up, and every spread stacks in
one figure. A zoom past a settled ease repaints the region the window shows, at
the scale it shows it. A page then stays sharp at any zoom.

`Shift+J` and `Shift+K` step one spread down or up on a book. The view glides
the next spread to the top of the window, and the frame keeps still between
presses: the display pass encodes the bands of the spreads beside the window
while nothing moves, so every frame of the glide, and the spread it lands on,
is drawn from a display list at the window's own sharpness. The step never
waits for a walk, and no frame shows the coarse whole-book picture. One press
moves one spread, and the step ends on the first and the last spread.
`Page-down` and `Page-up` do the same step. `VV_PAGE_GLIDE=0` lands a step in
the frame of the press instead of gliding.

## Converters

A file format this viewer does not parse becomes showable through a program.
The program reads the source bytes on stdin and writes an SVG document or a PDF
on stdout. No format engine then links into the binary. Rules merge from
`$XDG_CONFIG_HOME/vv/converters.toml` (falling back to
`$HOME/.config/vv/converters.toml`), from every directory in
`XDG_CONFIG_DIRS` (default `/etc/xdg`), and from the built-in DOT rule.
`VV_CONVERTERS` names one file and skips the user and system files. A missing
file is skipped. The first rule that claims an extension wins, so a user rule
overrides a system rule and a system rule overrides a built-in one. Each
file's `[defaults]` applies to its own rules, and `slots` comes from the first
file that sets it.
The viewer ships one rule of its own, for the DOT language; every other format
converts only after you name its program.

The built-in rule covers `.dot` and `.gv`. The graph lays out through
[oxidot], a dependency-free Rust implementation of the `dot` engine, and
through the Graphviz `dot` binary when the host holds no `oxidot`. Both read the
source on stdin and write the SVG document on stdout, so the picture caches like
any other conversion, under the default clock and the default output cap. The
rule claims its two suffixes whatever the host holds, and whatever the file is:
a Word template that carries `.dot` lists in the grid too, and fails to open with
the answer of the layout program. A `[[convert]]` rule that claims `dot` reads
first, so you can point the suffix at another tool or give a huge graph a longer
clock.

```toml
[defaults]
slots = 2                # conversions that run at one time
timeout_ms = 15000       # wall clock of one conversion
max_output = 67108864    # bytes a converter may write to stdout

[[convert]]
ext = ["mmd", "mermaid"]
command = ["merman-cli", "render", "-"]
background = "#ffffff"   # paper under the paints, `#rrggbb` or `#rrggbbaa`

[[convert]]
ext = ["typ"]
command = ["typst", "compile", "--format", "pdf", "-", "/dev/stdout"]
timeout_ms = 30000
```

The first rule shows a Mermaid diagram. It runs [merman-cli], a browserless
renderer: `merman-cli render -` reads the diagram on stdin and writes the SVG
document on stdout. The command starts no browser, so one conversion costs a
few milliseconds and the default limits are enough.

The second rule shows a Typst document. The [typst] CLI reads the source on
stdin and writes a PDF on stdout. A PDF answer keeps one plane per page, so the
document shows as the same book a PDF file shows. It names twice the clock of a
diagram, because a large document takes a while. The command runs in the
directory of the source, so a relative `#include`, `#image` or `#read` resolves
beside the file.

The [merman-cli] SVG leaves its canvas unset, like Mermaid core. Either name
`background` in the rule, as above, or pass `--background white` to the command.
Without either one the page stays transparent and the viewer background shows
through.

A format without a rule stays out of the grid, and no program runs. A rule adds
its extension to the list, so `diagram.mmd` appears beside the photos and opens
as a picture. `notes.typ` lists once a rule claims it.

A converter that starts a browser, such as `mmdc`, takes the same shape:
`command = ["mmdc", "-i", "-", "-o", "-", "-e", "svg"]`.

The command runs without a shell, so each array element stays one argument. A
PDF answer ignores `background`, because a page paints its own paper.

The converters hold two slots by default, because a browser-backed converter
costs a second and hundreds of megabytes. The rest of the conversions queue.
The viewer kills a converter that outlives its wall clock or its output cap, so
a stuck program never holds a decode worker.

### NixOS module

The flake exports `nixosModules.default`, which installs `vv`, adds
`pkgs.noto-fonts` to `fonts.packages` for map labels, and writes
`/etc/xdg/vv/converters.toml` from typed options:

```nix
{
  imports = [ inputs.versatile-viewer.nixosModules.default ];

  programs.vv = {
    enable = true;
    defaults.slots = 2;
    converters = [
      {
        ext = [ "mmd" "mermaid" ];
        command = [ "merman-cli", "render", "-" ];
        background = "#ffffff";
      }
      {
        ext = [ "typ" ];
        command = [ pkgs.typst, "compile", "--format", "pdf", "-", "/dev/stdout" ];
        timeout_ms = 30000;
      }
    ];
  };
}
```

`programs.vv.package` defaults to the flake's package. Each `command` element
may be a string or a package; a package resolves through `lib.getExe`. A rule
in `$XDG_CONFIG_HOME/vv/converters.toml` still overrides a system rule that
claims the same extension.

## Scene documents

`vv --scene <file>` shows a display list a program outside this process wrote,
and decodes nothing:

```sh
nix run . -- --scene <file>
```

The document names a plane, its own units, and the primitives in paint order:

```json
{
  "version": 2,
  "plane": { "width": 800.0, "height": 480.0 },
  "viewport": { "x0": 100.0, "y0": 40.0, "x1": 500.0, "y1": 280.0 },
  "primitives": [
    { "Rect": { "rect": { "x0": 0.0, "y0": 0.0, "x1": 400.0, "y1": 480.0 },
                "paint": { "Solid": { "r": 200, "g": 40, "b": 40, "a": 255 } } } }
  ]
}
```

The vocabulary is `vv_core::scene`, so every primitive this tree can draw is a
primitive a document may state. The one leaf it cannot is `Image`, because a
picture is bytes rather than a shape, so a document that names it is refused.
`version` guards the shape of the document and is checked before the rest of it
is read: an unknown field, a missing field, a picture leaf, a plane of no extent
or a version this tree does not read each fail the launch before a window opens.

A glyph run carries the font's own bytes, so the pass checks the face before
vello parses it: a run whose bytes or face index name no face is dropped with a
`warn!` and the rest of the frame paints. Coordinates are `f64` in the
vocabulary, and a plane far outside the range a frame can map paints nothing
rather than an error, so a producer that multiplies its units by a stray factor
sees a blank window and not a wrong picture.

The extent is in the units the list is written in, not in pixels, so the window
keeps its default size. There is no raster behind the list: a zoom re-places the
one encoded list, and a frame past the device buffer limit keeps the last paint
or shows the window background rather than inventing a fallback picture.

`viewport` names the box of the plane the window shows, and the window shows
exactly that box: each axis takes its own ratio of the window to the box, so a
producer whose two axes scale differently (a plot with a time axis and a price
axis) states the range of each and the picture is right rather than merely
whole. The box is in the plane's own units, so a resize re-derives both ratios
and never needs a new document. A document that leaves the field out frames the
whole plane on both axes, which is what a picture does. Only the scene layer
takes the viewport, so the pan, the wheel and the `+`/`-` keys still work and
move off the stated view.

`version` 2 added the viewport. A version 1 document still reads and means the
same thing, and a viewer older than the field refuses a version 2 document by
version instead of by an unknown field.
[ADR 0008](docs/adr/0008-a-scene-document-a-producer-writes.md) records the
document, and
[ADR 0009](docs/adr/0009-a-producer-states-the-box-its-window-shows.md) the
per-axis viewport.

The file is one entrance and the protocol is the other: the `vv_show_scene` MCP
tool hands over the same document as the JSON fields it states, and the running
viewer installs it, so a program that owns its layout needs no file on disk. A
document that arrives that way takes the window over from whatever it showed,
and a picture pushed later takes it back.

## MCP

`vv --mcp` also serves the [Model Context Protocol] on stdio, so an agent can
drive the viewer. The window stays interactive.

[Model Context Protocol]: https://modelcontextprotocol.io/specification/2026-07-28

```json
{ "command": "vv", "args": ["--mcp", "/path/to/images"] }
```

The path is optional for this run. `vv --mcp` alone opens a blank window that
shows only what a tool pushes, so the viewer reads no file at all.

```sh
nix run . -- --mcp                         # wait for a pushed picture
nix run . -- --mcp <image-path-or-directory>  # serve MCP beside a file or grid
```

The server pins spec revision `2026-07-28`, which is stateless. There is no
`initialize` handshake and no session. Each request carries its protocol
version and client capabilities in the `io.modelcontextprotocol/*` `_meta`
fields, and `server/discover` replaces the handshake.

| Tool | Arguments | Answer |
| --- | --- | --- |
|`vv_show_image_bytes`|`data_base64`|plane count and the size of plane 0|
|`vv_show_image`|`path`|plane count and the size of plane 0|
|`vv_show_scene`|`document`|plane count and the size of plane 0|
|`vv_clear`|none|the blank status|
|`vv_get_status`|none|mode, plane count, source label, plane size, scale on each axis, and the box the window shows|

`vv_show_scene` installs a [scene document](#scene-documents) as the fields it
states, so a producer hands over shapes instead of a picture: no file is
written, nothing decodes, and the list draws at every zoom.

`cargo run --example scene_client` is a working producer to copy: it builds a
document, spawns `vv --mcp`, calls `vv_show_scene` and leaves the window
interactive. Run `cargo build` first, because the example spawns the binary
beside itself and falls back to `vv` from `PATH`, which is the one a Nix install
put there. The example links nothing of this tree, because the document is JSON
and the call is one request line, which is the whole of what a program in
another language writes. `--out scene.json` writes the same document instead, so
`vv --scene scene.json` paints it.

`vv_show_image_bytes` decides the format from the bytes, so the call carries no
file name or extension. A JPEG XL image, a PNG, an SVG document and a PDF all
route on their own content, and the payload may hold up to 64 MiB. The call
answers once the plane decodes, and a decode failure comes back as a tool error
with the decoder's reason.

Every diagnostic goes to stderr, because stdout carries protocol frames only.

## Embedding

`vv --wid <id> <path>` shows the picture inside a window of a host application,
the way `mpv --wid=<XID>` shows a video. The id reads as decimal or as `0x`
hexadecimal, and it may come before or after the path. It composes with `--mcp`.

```sh
vv --wid 0x3a00007 ~/pictures          # a directory: opens its first entry
vv --wid 0x3a00007 --mcp ~/pictures    # and serves MCP at the same time
```

The viewer creates its child window with the id as the parent, so it never
becomes a top-level window. No window manager frames it, and the host decides
where it sits. An embedded pane shows the image view only, with no grid and no
window title. `ESC` and `Enter` stay in the picture, a directory launch opens
its first entry, `n` / `p` still step through it, and `q` exits. A failed open
exits with the decode error, because there is no grid to fall back to.

The host owes the pane two things.

The host sizes the pane. Create a container window as a child of your own
window, size the container, and hand its id over. The pane reads the container
geometry about twenty times a second and resizes itself, so never resize the
child window yourself.

The host focuses the pane. Call `XSetInputFocus` on the child of the container
(the pane's own window) when the user clicks the pane or selects the buffer that
holds it. Keys follow focus, and the pane never focuses itself. Without that
call it shows a picture and ignores every key. A lost focus already drops every
held key, the pointer grab and every drag.

The pane claims no XEmbed support. It sets no `_XEMBED_INFO` and sends no
XEMBED message, so a host that speaks the protocol must focus the pane itself.

### As a library

A host that already owns a `wgpu` device and a render target builds a `Viewer`
instead of a process, which is also the Wayland-shaped path:

```rust
let launch = viewer::Launch::open(path, false)?;         // lists, decodes, sizes
let window = host.create_window(launch.window_size());   // the host's own window
let mut viewer = Viewer::new(device, queue, format, max_texture_side, launch, size);
viewer.set_scale_factor(window.scale_factor());             // map labels follow HiDPI
viewer.handle_event(viewer::Event::Key { .. }, &mut host);
viewer.render(&mut host, &target_view, size, dt)?;       // paints the host's texture
```

The viewer owns the pipeline, the textures, the view state, the grid and the
loaders. The host owns the window, the surface, the event loop, the clock and
the present, and tells the viewer the window's scale factor so map labels keep
their logical size on a HiDPI display. Four window actions travel back through `viewer::Host`
(`set_title`, `grab_pointer`, `release_pointer`, `place_pointer`), so the viewer
never holds a window. `viewer::Event` is the input vocabulary. A host maps its
own toolkit into it, and the held keys, the capture rule and the focus drop stay
inside. The host owns the frame clock too: `viewer.set_wake` wakes its event loop
when a worker lands, `viewer.needs_continuous` and `viewer.next_deadline` tell
it when another frame is due, and an idle viewer paints no frame.

`cargo run --example viewer_host -- <path>` is a working host for the library
path. It owns the window, the surface and the swapchain, and it gives the viewer
a texture. It then copies that texture into the swapchain image each frame,
which is the shape a Wayland host takes.

`cargo run --example embed_host -- <path>` is a working host to try the `--wid`
path against. It creates a frame and a container under a bar and prints both
window ids. It resizes the container with the frame, and takes or gives the
keyboard on a click on the bar.
`cargo run --example embed_host -- --child-size 640x480 <path>` scripts a
resize. `xwininfo -tree -name "vv embed host"` shows the three levels (frame,
container, pane).

## Environment variables

| Variable | Effect |
| --- | --- | --- |
|`RUST_LOG=`|diagnostics filter, `error`..`trace`, per target (for example `vv=debug`)|
|`VV_DEBUG=1`|alias of `RUST_LOG=vv=trace`: key presses, input events, drag travel and the route of every file a grid cell opens|
|`VV_TIMING=1`|alias of `RUST_LOG=vv=debug`: the GPU stack, slow frames, a decode's cost, the cache's batch counts, an open route per gesture and the milliseconds of a region paint|
|`VV_SLOW_STREAM=1`|dribble 4 KB chunks with 1 s pauses until the first preview renders|
|`VV_BLUR_BG=1`|image-view background is a tiny blurred copy of the viewed image|
|`VV_BG_DIM=0..1`|brightness of the blurred background (default 0.6)|
|`VV_BLUR_PX=<n>`|long side of the blur texture, 8..=1024 (default 128; fewer = blurrier)|
|`VV_CACHE=0`|do not read or write the thumbnail cache under `$XDG_CACHE_HOME`|
|`VV_MAP_ATTRIBUTION=0`|hide the map's OpenMapTiles and OpenStreetMap credit label|
|`VV_MAP_LABEL_SCALE=`|multiplier on map label text and its pixel metrics on top of the window scale factor (default 1.0, range 0.25..=8)|
|`VV_MAP_WORLD=0`|turn off the low-zoom Natural Earth backdrop, locator box and coarse country names (default on)|
|`VV_MAP_WORLD_LABELS=1`|show coarse country names over the low-zoom world backdrop (default off; needs `VV_MAP_WORLD` on)|
|`VV_WORLD_DATA=`|compile-time path to the packed Natural Earth blob; the Nix build and devshell set it|
|`VV_CONVERTERS=`|path to one rule table; when set, skip the user and system files|
|`VV_PRESENT=`|swapchain present mode: `mailbox` (default), `fifo`, `relaxed`, `immediate`; unsupported modes fall back to `fifo`|
|`VV_PAN_DRAG_SPEED=`|picture pixels per unit of drag travel (default 1.0, range 0.05..=16)|
|`VV_PAGE_GLIDE=`|ease of a page step in milliseconds (default 50, range 0..=500; `0` lands the step at once)|

## Architecture

Every showable source is a `Surface` (`crates/vv-source/src/surface.rs`). An
image file is a one-plane surface, and a raster file and a vector file differ
only in the backend behind the trait. A surface renders a `View` (a plane index,
an optional region and a scale) into an RGBA buffer. It reports the natural size
of each plane.

A grid cell holds an `EntrySource`, which is a file to open lazily. A multi-page
source wraps in `crates/vv-source/src/book.rs`, which stacks every spread in one
plane. The image view then shows a whole document with no change to the loader
or the grid. The grid, the streaming loader and the image view speak surfaces,
plane indices and regions, and never a file format.

`crates/vv-source/src/sign.rs` decides the decoder from the file content, and
not from the file name. A PDF routes on its `%PDF-` magic to the hayro backend
in `crates/vv-source/src/pdf.rs`.

A path that a converter rule claims routes to
`crates/vv-source/src/convert.rs`, which runs the program of the rule and opens
its answer. The content decides first, so a converter rule never takes a file
this viewer can read. A format with no magic the viewer knows falls to its rule.
A `.typ` source is plain text with no magic, so it needs a rule of its own.

A `.treemap` path routes on its extension alone to
`crates/vv-source/src/treemap.rs`. The content decides nothing there, because
the file carries none: the backend draws the sample tree of the module.

The `%PDF-` head of the answer becomes the PDF backend. Any other answer parses
into the vector backend in `crates/vv-source/src/surface.rs`. The answer caches
under `$XDG_CACHE_HOME/vv/converted/`, keyed by the source bytes and the argv. A
grid decode and an image view open of one file then cost one conversion.

The grid holds one cell per file, and a document cell shows its cover page.

The image view shows a document as a book, and a book opens on its first spread.
The fit frames that spread, so the cover page shows whole, and the view scrolls
to the top of the document.

A converted document opens as the same book. See
[ADR 0001](docs/adr/0001-surface-one-region-based-render-trait.md) and
`crates/vv-source/src/book.rs`.

## Development

```sh
nix build                # package
nix build .#checks.tests # workspace tests, with the headless GPU paints
nix build .#checks.clippy # workspace lint gate
nix build .#vv-cli-doc    # one member's rustdoc
nix fmt                  # treefmt: rustfmt, taplo, nixfmt
nix develop              # shell with the lavapipe driver and LD_LIBRARY_PATH
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).

The bundled map style derives from [OpenMapTiles](https://github.com/openmaptiles/openmaptiles)
at commit `2926ede4962a867088218c10f7c00ad1537b259b`: its schema code is
BSD-3-Clause and its cartography and design are
[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Nix build merges
the upstream style header and layer snippets by `order` and strips `center` and
`zoom`; the upstream license text ships beside the generated style as
`vv-default-style/OPENMAPTILES-LICENSE.md`.

The low-zoom world backdrop derives from
[Natural Earth](https://github.com/nvkelso/natural-earth-vector) at tag
`v5.1.2` (`ne_110m_land`, `ne_110m_admin_0_boundary_lines_land` and
`ne_110m_admin_0_countries`). Natural Earth data is in the public domain. The
Nix build reads the three GeoJSON layers through a sparse checkout and packs
them into a small store blob; the runtime closure carries no source tree.

[jxl-oxide]: https://crates.io/crates/jxl-oxide
[image]: https://crates.io/crates/image
[resvg]: https://crates.io/crates/resvg
[hayro]: https://crates.io/crates/hayro
[typst]: https://typst.app
[merman-cli]: https://github.com/Latias94/merman
[oxidot]: https://github.com/balx/oxidot
[fast_image_resize]: https://crates.io/crates/fast_image_resize
[ThumbHash]: https://evanw.github.io/thumbhash/
