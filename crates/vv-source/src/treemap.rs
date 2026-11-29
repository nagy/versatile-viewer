//! Treemaps: a weighted tree drawn as nested rectangles.
//!
//! A `.treemap` path opens this backend, and the bytes of that file say
//! nothing: the module builds its own sample tree, so the extension asks for a
//! way to *show* a map rather than for a document to read.
//!
//! The plane takes the shape of the window (see [`Surface::frame_window`]), so
//! a fit covers the window edge to edge and the window color never shows
//! between two rectangles.
//! [`layout`] is the pure half: it turns a tree and a frame into [`Placed`]
//! rects with the squarified algorithm of Bruls, Huizing and van Wijk, so a
//! weight reads as an area and a rect stays as square as the grid allows.
//! [`laid_out`] is the shape the surface draws: it lays the tree out for
//! [`layout_frame`]'s grid and stretches the rects onto the plane, because a
//! squarified layout is discontinuous in the shape it fills and a window dragged
//! a pixel at a time would otherwise choose new rows on every pixel.
//! No gutter is laid out. The rects tile the frame edge to edge, and each level
//! paints its own outline over the lines it lands on: an outline straddles its
//! line, half on each side, so the outlines of two neighbours cover the same
//! pixels and the line shows the thicker of the two. A nesting level therefore
//! never adds to the room another one took, and the depth still reads, because
//! [`outline_for`] gives a containing group a heavier line than its children and
//! a tile the finest line of the map.
//! [`painted`] paints one layout: a tile is a fill, a rect's boundary is a
//! stroke, and a label is the outlines of the host's sans-serif face, so a
//! region paint pays only for the pixels the window shows.
//! No document stands between the layout and the pixels: an SVG text, its XML
//! parse and a rasterizer built for whole documents cost four megabytes and a
//! round trip to draw sixteen hundred rectangles.
//! A label takes the largest size its own rect leaves room for, under the caps
//! of [`cap_for`] and over the floor of `FONT_MIN`, so a wide sector carries a
//! header that a narrow group could not hold, and a small tile carries a word a
//! zoom makes readable.
//!
//! A future zoomable treemap keeps [`layout`] as it stands: the frame is an
//! argument, so a zoom re-lays-out the sub-frame under the viewport with the
//! same call and no change to [`TreemapSurface`].
//!
//! The map's *alternative zoom* ([`Surface::alt_zoom`]) is the scale of its
//! labels: it multiplies the largest size a rect may take (see [`cap_for`] and
//! [`leaf_label`]), and a group's band grows with the header it holds, so a step
//! of that zoom takes room from the group's children and the tiles below lay
//! themselves out around it. That is why the level is an argument of [`layout`]
//! rather than a paint setting: a label's size decides the shape of the map.
//! The scale is a ceiling and never a floor: [`FONT_MIN`] is the size a word
//! needs to read at all, so it stays where it is, and a scale that lifted it
//! would delete every caption a small tile could hold instead of leaving the
//! map's text to grow where its rects leave room.
//! A treemap opens at 1.0 and holds [`TEXT_MIN`] to [`TEXT_MAX`].

use std::{
    collections::HashMap,
    path::Path,
    sync::{Arc, LazyLock, Mutex},
};

use crate::{
    DecodedImage,
    dim::{ImgH, ImgW},
    draw::Color,
    region::{self, Crop},
    scene::{self, Paint, Primitive},
    surface::{AltZoom, ChunkSource, Size, Surface, SurfaceError, View},
};

/// The plane a treemap takes before a window names its own frame, in pixels.
///
/// A single-file launch renders its plane before the window exists, so the
/// window then opens at this size and the first frame measures the real one.
const DEFAULT_FRAME: Size = Size {
    w: 1280.0,
    h: 800.0,
};

/// The line a top-level group draws around itself, in frame pixels.
const OUTLINE_TOP: f32 = 5.0;
/// The line an inner group draws around itself, in frame pixels.
const OUTLINE_MID: f32 = 3.0;
/// The line a leaf draws around itself, in frame pixels.
const OUTLINE_LEAF: f32 = 1.4;

/// The largest label size of a top-level group, in frame pixels.
const FONT_TOP: f32 = 22.0;
/// The largest label size of an inner group, in frame pixels.
const FONT_MID: f32 = 15.0;
/// The largest label size inside one leaf.
const FONT_LEAF: f32 = 18.0;
/// The smallest label size a rect carries, in frame pixels.
///
/// A label under this size is a smear at the fit, and the list is stated in frame
/// units, so a rect that holds one at this size keeps it and a zoom makes the
/// word appear.
const FONT_MIN: f32 = 4.0;
/// The height of a group band per unit of label size.
const BAND: f32 = 1.35;
/// The most a group band takes of its rect, as a divisor of the rect's height.
const BAND_SHARE: f32 = 3.0;
/// The height of one line of a label, per unit of label size.
const LINE: f32 = 1.3;
/// The slack a band leaves around its label, in frame pixels.
const BAND_PAD: f32 = 5.0;
/// The slack a leaf label leaves on either side of its rect, in frame pixels.
const LEAF_PAD: f32 = 2.5;
/// The advance of an uppercase letter or a digit, per unit of label size.
///
/// The fit is an estimate: the size a rect takes is decided when the tree is laid
/// out, before any face is known, and `usvg` measures the real run only when it
/// parses the document. This is the mean advance of `A-Z` and `0-9` in the face
/// the devshell resolves (0.642, and 0.937 at its widest, the `W`), with a margin
/// that keeps all but a couple of a map's labels inside their rect.
const ADVANCE_UPPER: f32 = 0.68;
/// The advance of a lowercase letter, per unit of label size.
///
/// The same face's `a-z` averages 0.483, so a title of mixed case takes a larger
/// size than one advance would give it and a ticker of capitals a smaller one.
const ADVANCE_LOWER: f32 = 0.50;
/// The ink a run keeps beyond its advances, per unit of label size.
const TRACKING: f32 = 0.4;

/// The smallest ceiling the alternative zoom puts on a label, as a multiplier on
/// the caps of [`cap_for`] and [`leaf_label`].
///
/// At this scale a whole sector's header is eleven units and its band a
/// twenty-fifth of its rect, so a sector hands its children nearly all of itself
/// and 1,073 of the sample map's 1,622 tiles carry a caption where 758 do at 1.0.
const TEXT_MIN: f32 = 0.5;
/// The largest ceiling the alternative zoom puts on a label.
///
/// At this scale a sector's header reaches eighty-eight units and its band a
/// third of its rect, so the tiles below it lay themselves out again in what is
/// left: the map rearranges around its own words. A tile's caption is its own
/// rect's to grow into, so it thins as the bands take the room and never grows
/// past what that rect holds.
const TEXT_MAX: f32 = 4.0;
/// The levels the map's alternative zoom moves between.
///
/// The view clamps every step into this range, and so does
/// [`Surface::set_alt_zoom`], so a caller that measures its own level cannot
/// push a map past the text it can hold.
const TEXT_RANGE: AltZoom = AltZoom {
    min: TEXT_MIN,
    max: TEXT_MAX,
};

/// Whether `a` and `b` name the same label scale.
///
/// The scale is a key of the paint and of the list and never a measurement: the
/// view hands a level over and the map echoes it, so a thousandth of a step is
/// another level and lays the map out again.
#[allow(
    clippy::float_cmp,
    reason = "a label scale keys a paint, so two levels are equal or they are another layout"
)]
fn same_scale(a: f32, b: f32) -> bool {
    a == b
}

/// The background: the fill of the plane, and the color of every outline.
const PAPER: Color = Color::new(16, 16, 18, 255);
/// The label color, which reads against every fill.
const INK: Color = Color::new(240, 240, 240, 255);

/// The hues of the top-level groups, in degrees.
///
/// Six hues keep two neighbours apart, and a seventh wraps to a neighbour of
/// the first, which reads as one more family beside it.
const HUES: [f32; 6] = [122.0, 218.0, 330.0, 30.0, 265.0, 186.0];

/// The sectors of the sample tree, with the industries each one holds.
const SECTORS: [(&str, [&str; 5]); 6] = [
    (
        "Technology",
        [
            "Semiconductors",
            "Software",
            "Hardware",
            "Cloud",
            "Networks",
        ],
    ),
    (
        "Financials",
        [
            "Banks",
            "Insurance",
            "Capital Markets",
            "Payments",
            "Asset Management",
        ],
    ),
    (
        "Healthcare",
        [
            "Drug Makers",
            "Devices",
            "Biotechnology",
            "Health Plans",
            "Distribution",
        ],
    ),
    (
        "Energy",
        [
            "Oil & Gas",
            "Equipment",
            "Renewables",
            "Pipelines",
            "Chemicals",
        ],
    ),
    (
        "Consumer",
        ["Retail", "Food", "Apparel", "Travel", "Household"],
    ),
    (
        "Industrials",
        [
            "Machinery",
            "Aerospace",
            "Railroads",
            "Transport",
            "Building",
        ],
    ),
];

/// The fewest leaves one industry of the sample tree holds.
const LEAVES_MIN: usize = 45;
/// The most leaves one industry of the sample tree holds.
const LEAVES_MAX: usize = 70;

/// One node of a treemap: a group with children, or a leaf with a weight.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// The name the rect carries as its label.
    pub label: String,
    /// The area the node takes, in the units of the tree.
    ///
    /// A group carries the sum of its children, so one weight rules the whole
    /// map.
    pub weight: f32,
    /// The children of a group, empty for a leaf.
    pub children: Vec<Node>,
}

impl Node {
    /// A leaf of `weight`.
    pub fn leaf(label: impl Into<String>, weight: f32) -> Self {
        Node {
            label: label.into(),
            weight,
            children: Vec::new(),
        }
    }

    /// A group of `children`, whose weight is their sum.
    pub fn group(label: impl Into<String>, children: Vec<Node>) -> Self {
        let weight = children.iter().map(|child| child.weight).sum();
        Node {
            label: label.into(),
            weight,
            children,
        }
    }

    /// Whether the node holds no children.
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// Whether the extension of `path` asks for a treemap.
///
/// The format carries no magic, so the extension alone decides and the content
/// of the file never does: a `.treemap` file is a way to ask for the sample
/// tree.
#[must_use]
pub fn claims(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("treemap"))
}

/// The tree a `.treemap` file shows.
///
/// The generator is seeded, so every run and every test draws the same map, and
/// the weights come from a skewed draw: the cube of a uniform one clusters
/// them, so a few rects carry most of the area the way a real map does.
#[must_use]
pub fn sample_tree() -> Node {
    let mut rand = Rand::new(0x5EED_5EED_0000_0001);
    let sectors = SECTORS
        .into_iter()
        .map(|(sector, industries)| {
            let industries = industries
                .into_iter()
                .map(|industry| Node::group(industry, sample_leaves(&mut rand)))
                .collect();
            Node::group(sector, industries)
        })
        .collect();
    Node::group("versatile-viewer", sectors)
}

/// The leaves of one industry, each a ticker-shaped label and a skewed weight.
fn sample_leaves(rand: &mut Rand) -> Vec<Node> {
    let count = rand.between(LEAVES_MIN as f32, LEAVES_MAX as f32).round() as usize;
    (0..count.max(1))
        .map(|index| {
            let draw = rand.unit();
            let weight = 0.1 + 5.0 * draw * draw * draw;
            Node::leaf(format!("{}{index:02}", ticker(rand)), weight)
        })
        .collect()
}

/// Four uppercase letters, the shape a map like this labels its leaves with.
fn ticker(rand: &mut Rand) -> String {
    (0..4)
        .map(|_| char::from(b'A' + (rand.next() % 26) as u8))
        .collect()
}

/// What a placed rect puts on the paper.
#[derive(Debug, Clone, Copy)]
pub enum Ink {
    /// A leaf: the whole rect takes the fill.
    Leaf,
    /// A group: the band at the top of the rect carries the label, and the
    /// children fill the rest.
    Group {
        /// The strip at the top of the rect that carries the label.
        band: Crop,
        /// The size the band's label takes, in frame pixels.
        font: f32,
    },
    /// A group too small for a band: it draws nothing, because its children
    /// fill the rect.
    Bare,
}

/// One rect of a laid-out tree.
#[derive(Debug, Clone, Copy)]
pub struct Placed<'a> {
    /// The rect the node takes, in frame units, which is what its outline
    /// straddles.
    pub rect: Crop,
    /// The node the rect shows.
    pub node: &'a Node,
    /// The depth of the node: 0 for a top-level group.
    pub depth: u8,
    /// The fill of the rect, and the shade its band takes.
    pub fill: Color,
    /// What the rect puts on the paper.
    pub ink: Ink,
}

/// Lay the tree out over `frame`, on the grid a drag leaves it on.
///
/// `labels` is the label scale of the map (see the module docstring): a group's
/// band grows with the header it holds, so a step of the alternative zoom is a
/// new layout and not a new paint of the same one.
///
/// A squarified layout is discontinuous in the shape it fills: the rows are
/// chosen by comparing aspect ratios, and one pixel of aspect can put a row of
/// tiles somewhere else — a window 1280 wide beside one 1299 wide moves a
/// hundred leaves by up to three hundred units, while 1284 beside 1285 moves
/// none. A window dragged a pixel at a time therefore lays the tree out again on
/// every pixel it lands on, and the map reads as jumping.
///
/// So the layout is computed for [`layout_frame`]'s shape and stretched onto
/// `frame`: a drag of a few pixels rescales the same rectangles instead of
/// choosing new ones, and the tree is laid out again only when the window's
/// shape leaves that grid.
#[must_use]
pub fn laid_out(root: &Node, frame: Size, labels: f32) -> Vec<Placed<'_>> {
    let grid = layout_frame(frame);
    let placed = layout(root, grid.whole(), labels);
    if grid == frame {
        return placed;
    }
    let (sx, sy) = (frame.w / grid.w, frame.h / grid.h);
    placed
        .into_iter()
        .map(|placed| stretched(placed, sx, sy))
        .collect()
}

/// The frame [`laid_out`] computes a layout for.
///
/// Each side snaps to its own grid, whose step is a power of two near a
/// thirty-second of that side: a step of a thirty-second *of the side* would
/// follow every pixel of a drag and land on a new cell every time, and one step
/// for both sides would snap the short one by half a step of the long one, which
/// squashes a 1600 by 400 window by a twelfth.
/// A side's error is under a fortieth of itself, and the tree is laid out again
/// only when the window leaves the cell it is in — about every thirty pixels of
/// a drag.
fn layout_frame(frame: Size) -> Size {
    let snap = |side: f32| {
        if !(side.is_finite() && side > 0.0) {
            return 1.0;
        }
        let step = (side / 32.0).log2().round().exp2().max(1.0);
        // A cell is the floor and not a unit: a side shorter than half a step
        // would round to a one-unit frame, where a rectangle holds no label at
        // all and its neighbors' outlines are wider than it is.
        ((side / step).round() * step).max(step)
    };
    Size {
        w: snap(frame.w),
        h: snap(frame.h),
    }
}

/// `placed`, stretched onto a frame `sx` times as wide and `sy` times as tall.
fn stretched(mut placed: Placed<'_>, sx: f32, sy: f32) -> Placed<'_> {
    placed.rect = region::crop(
        placed.rect.min_x() * sx,
        placed.rect.min_y() * sy,
        placed.rect.width() * sx,
        placed.rect.height() * sy,
    );
    if let Ink::Group { band, font } = placed.ink {
        placed.ink = Ink::Group {
            band: region::crop(
                band.min_x() * sx,
                band.min_y() * sy,
                band.width() * sx,
                band.height() * sy,
            ),
            // The band is what places the label's baseline, and it grew by the
            // height's factor, so the size follows that axis.
            font: font * sy,
        };
    }
    placed
}

/// Lay `root` out over `frame`, label bands included, at the label scale
/// `labels`.
///
/// The rects tile the frame edge to edge: no level insets the rect it hands to
/// its children, so the space between two tiles is the outline painted on it
/// and never a gutter taken out of the layout (see the module docstring).
/// A group sorts its children by weight before they lay out, so the layout
/// never depends on the order of the tree.
#[must_use]
pub fn layout(root: &Node, frame: Crop, labels: f32) -> Vec<Placed<'_>> {
    let mut out = Vec::new();
    if root.is_leaf() {
        place(root, frame, 0, HUES[0], &mut out, labels);
        return out;
    }
    let mut kids: Vec<&Node> = root.children.iter().collect();
    kids.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    let rects = squarify(&weights(&kids), frame);
    for (index, (kid, rect)) in kids.iter().zip(rects).enumerate() {
        if rect.is_empty() {
            continue;
        }
        place(kid, rect, 0, HUES[index % HUES.len()], &mut out, labels);
    }
    out
}

/// Lay one node out inside `rect`, and everything below it.
///
/// `hue` is the hue of the top-level group the node belongs to, so a sector's
/// leaves stay in one family and the shade of a rect comes from its own label.
/// `labels` is the label scale of the map, which sizes the band this node keeps,
/// so
/// the room it hands its children is the rect minus that band.
fn place<'a>(
    node: &'a Node,
    rect: Crop,
    depth: u8,
    hue: f32,
    out: &mut Vec<Placed<'a>>,
    labels: f32,
) {
    let fill = shade(hue, &node.label);
    if node.is_leaf() {
        out.push(Placed {
            rect,
            node,
            depth,
            fill,
            ink: Ink::Leaf,
        });
        return;
    }
    let band = band_for(rect, depth, &node.label, labels);
    let inner = match band {
        Some((band, _)) => region::crop(
            rect.min_x(),
            band.max_y(),
            rect.width(),
            rect.max_y() - band.max_y(),
        ),
        None => rect,
    };
    out.push(Placed {
        rect,
        node,
        depth,
        fill,
        ink: band.map_or(Ink::Bare, |(band, font)| Ink::Group { band, font }),
    });
    let mut kids: Vec<&Node> = node.children.iter().collect();
    kids.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    let rects = squarify(&weights(&kids), inner);
    for (kid, rect) in kids.iter().zip(rects) {
        if rect.is_empty() {
            continue;
        }
        place(kid, rect, depth + 1, hue, out, labels);
    }
}

/// The weights of `nodes`, in their order.
fn weights(nodes: &[&Node]) -> Vec<f32> {
    nodes.iter().map(|node| node.weight).collect()
}

/// The squarified rects of `weights` inside `rect`.
///
/// The algorithm of Bruls, Huizing and van Wijk: a row grows one weight at a
/// time while its worst aspect ratio improves, and the row lands as a strip
/// along the short side of what is left.
/// A weight that is zero, negative or not a number takes no area, so the rect
/// it answers is empty.
#[must_use]
pub fn squarify(weights: &[f32], rect: Crop) -> Vec<Crop> {
    let mut out = vec![EMPTY; weights.len()];
    let live: Vec<(usize, f32)> = weights
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, weight)| weight.is_finite() && *weight > 0.0)
        .collect();
    let total: f32 = live.iter().map(|(_, weight)| weight).sum();
    if total <= 0.0 || rect.is_empty() {
        return out;
    }
    let area = rect.width() * rect.height();
    let areas: Vec<f32> = live
        .iter()
        .map(|(_, weight)| weight / total * area)
        .collect();
    let mut rest = rect;
    let mut start = 0;
    while start < areas.len() {
        let short = rest.width().min(rest.height());
        if short <= 0.0 {
            break;
        }
        // Grow the row while the worst aspect in it does not get worse.
        let mut sum = areas[start];
        let mut len = 1;
        let mut best = worst_aspect(&areas[start..=start], sum, short);
        while start + len < areas.len() {
            let grown = sum + areas[start + len];
            let worst = worst_aspect(&areas[start..=start + len], grown, short);
            if worst > best {
                break;
            }
            sum = grown;
            best = worst;
            len += 1;
        }
        // The row takes a strip of `sum / short` along the short side, and its
        // items share that strip by area.
        // The edges of the items come from one run of cumulative sums, so two
        // neighbours land on the same coordinate and never take a pixel from each
        // other, and the last edge clamps onto the strip.
        let strip = sum / short;
        let mut edges = Vec::with_capacity(len + 1);
        edges.push(0.0);
        let mut acc = 0.0;
        for k in 0..len {
            acc += areas[start + k] / strip;
            edges.push(acc.min(short));
        }
        if rest.width() >= rest.height() {
            let row = clip(
                region::crop(rest.min_x(), rest.min_y(), strip, rest.height()),
                rect,
            );
            for k in 0..len {
                let (from, to) = (edges[k], edges[k + 1]);
                out[live[start + k].0] = clip(
                    region::crop(row.min_x(), row.min_y() + from, row.width(), to - from),
                    row,
                );
            }
            rest = region::crop(
                (rest.min_x() + strip).max(rest.min_x()),
                rest.min_y(),
                (rest.width() - strip).max(0.0),
                rest.height(),
            );
        } else {
            let row = clip(
                region::crop(rest.min_x(), rest.min_y(), rest.width(), strip),
                rect,
            );
            for k in 0..len {
                let (from, to) = (edges[k], edges[k + 1]);
                out[live[start + k].0] = clip(
                    region::crop(row.min_x() + from, row.min_y(), to - from, row.height()),
                    row,
                );
            }
            rest = region::crop(
                rest.min_x(),
                (rest.min_y() + strip).max(rest.min_y()),
                rest.width(),
                (rest.height() - strip).max(0.0),
            );
        }
        start += len;
    }
    out
}

/// The worst aspect ratio of `areas` laid along a side of length `short`, when
/// the row's total area is `sum`.
fn worst_aspect(areas: &[f32], sum: f32, short: f32) -> f32 {
    if sum <= 0.0 || short <= 0.0 {
        return f32::INFINITY;
    }
    let thickness = sum / short;
    let mut worst = 0.0_f32;
    for area in areas {
        let side = area / thickness;
        if side <= 0.0 {
            continue;
        }
        worst = worst.max((thickness / side).max(side / thickness));
    }
    worst
}

/// An empty rect, which paints nothing and holds no child.
const EMPTY: Crop = region::crop(0.0, 0.0, 0.0, 0.0);

/// `rect` clipped to `limit`.
///
/// The last strip of a squarified row can overshoot its frame by a fraction of a
/// pixel, and a rect that leaves the plane would paint outside the map, so every
/// rect lands inside the frame it was laid out in.
fn clip(rect: Crop, limit: Crop) -> Crop {
    rect.intersection(&limit).unwrap_or(EMPTY)
}

/// The largest label size a rect at `depth` takes, at the label scale `labels`.
///
/// The size itself comes from the room a rect leaves (see [`band_for`] and
/// [`leaf_label`]); this is the ceiling that keeps one huge tile from shouting.
/// The alternative zoom scales the ceiling, so the same rect carries a larger
/// word at a higher level of it.
fn cap_for(depth: u8, labels: f32) -> f32 {
    labels
        * match depth {
            0 => FONT_TOP,
            1 => FONT_MID,
            _ => FONT_MID * 0.9,
        }
}

/// The line a placed node draws around its rect.
///
/// A group's line states how deep it is, so a sector reads heavier than an
/// industry, and a tile is the finest thing a map draws, so a leaf carries
/// [`OUTLINE_LEAF`] wherever it sits: a tree of one level holds its leaves
/// directly in a sector, and a leaf there is a tile and not a group of two.
///
/// The line is centered on the boundary, so a line of this level and one of a
/// deeper level that land on the same boundary cover the same pixels and the
/// heavier one is what reads: a group's border is never halved by the tiles
/// inside it, and two tiles of different groups are one line apart and not two
/// lines and a gutter.
fn outline_for(placed: &Placed) -> f32 {
    match placed.ink {
        Ink::Leaf => OUTLINE_LEAF,
        Ink::Group { .. } | Ink::Bare => match placed.depth {
            0 => OUTLINE_TOP,
            1 => OUTLINE_MID,
            _ => OUTLINE_LEAF,
        },
    }
}

/// The label band at the top of `rect`, with the size of the label it carries,
/// when the rect leaves the room for a readable one.
///
/// The label takes the largest size its width allows, up to the cap of `depth`,
/// and the band answers [`BAND`] times that size, so a header in a wide sector
/// reads from across the window and one in a narrow group still fits its strip.
/// A band takes a [`BAND_SHARE`]th of the rect at the most, so a small group
/// keeps its area for its children.
/// A rect too narrow for the run at [`FONT_MIN`] carries no band, and then its
/// group carries no label either: the band is what makes a header read against
/// the tiles below it.
/// `labels` is a ceiling on the size and never a floor, so a scale below 1.0
/// shrinks the header of a roomy sector and leaves the smallest ones where a
/// reader can still make them out.
fn band_for(rect: Crop, depth: u8, label: &str, labels: f32) -> Option<(Crop, f32)> {
    let by_width = fit_width(label, rect.width() - BAND_PAD * 2.0);
    if by_width.is_nan() || by_width < FONT_MIN {
        return None;
    }
    let font = by_width
        .min(rect.height() / (BAND_SHARE * BAND))
        .clamp(FONT_MIN, cap_for(depth, labels));
    let height = font * BAND;
    if height * BAND_SHARE > rect.height() {
        return None;
    }
    Some((
        region::crop(rect.min_x(), rect.min_y(), rect.width(), height),
        font,
    ))
}

/// The largest label size whose run of `text` fits `width` frame pixels.
///
/// The estimate is the inverse of [`width_units`], so the size a rect takes and
/// the fit test of that size never disagree. It is only ever an estimate: usvg
/// measures the real run at parse time, and a band that clips its label reads
/// worse than no band, so the units stay a little generous — and no placement
/// reads them.
fn fit_width(text: &str, width: f32) -> f32 {
    width / width_units(text)
}

/// The width of `text` at one unit of label size.
///
/// A capital and a lowercase letter are counted apart because they differ by a
/// third of an em: a map labels a tile with a ticker of capitals and a group with
/// a title, and one mean for both would clip the first and shrink the second.
fn width_units(text: &str) -> f32 {
    text.chars()
        .map(|character| {
            if character.is_lowercase() {
                ADVANCE_LOWER
            } else {
                ADVANCE_UPPER
            }
        })
        .sum::<f32>()
        + TRACKING
}

/// The fill of a node of the group hue `hue`, shaded by its own label.
///
/// The label seeds the shade, so a rect keeps its color across resizes and the
/// leaves of one group stay a family around the hue of their sector.
fn shade(hue: f32, label: &str) -> Color {
    let seed = stable_hash(label);
    hsv(
        hue + 16.0 * spread(seed, 1),
        0.54 + 0.10 * spread(seed, 2),
        0.62 + 0.14 * spread(seed, 3),
    )
}

/// The RGB color of a hue in degrees, a saturation and a value in `0..=1`.
fn hsv(hue: f32, saturation: f32, value: f32) -> Color {
    let clamped = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let (saturation, value) = (clamped(saturation), clamped(value));
    let turn = if hue.is_finite() {
        hue.rem_euclid(360.0)
    } else {
        0.0
    } / 60.0;
    let sector = turn.floor();
    let frac = turn - sector;
    let (p, q, t) = (
        value * (1.0 - saturation),
        value * (1.0 - saturation * frac),
        value * (1.0 - saturation * (1.0 - frac)),
    );
    let (red, green, blue) = match sector as u32 % 6 {
        0 => (value, t, p),
        1 => (q, value, p),
        2 => (p, value, t),
        3 => (p, q, value),
        4 => (t, p, value),
        _ => (value, p, q),
    };
    let byte = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
    Color::new(byte(red), byte(green), byte(blue), 255)
}

/// An FNV-1a hash of `text`.
///
/// A node's shade must not move when the window does, so it comes from the
/// label and never from a draw or an address.
fn stable_hash(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A draw in `-1..1` from `seed`, so one seed gives one shade per `round`.
fn spread(seed: u64, round: u32) -> f32 {
    let mut mixed = seed ^ (u64::from(round) << 40);
    mixed = (mixed ^ (mixed >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    mixed = (mixed ^ (mixed >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    mixed ^= mixed >> 33;
    // The top 24 bits give a value a float holds exactly.
    (mixed >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
}

/// A splitmix64 stream, so the sample tree is the same on every run.
struct Rand(u64);

impl Rand {
    /// A stream from `seed`.
    const fn new(seed: u64) -> Self {
        Rand(seed)
    }

    /// The next word of the stream.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^ (word >> 31)
    }

    /// A draw in `0..1`.
    ///
    /// The top 24 bits give a value an `f32` holds exactly.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u32 << 24) as f32
    }

    /// A draw in `lo..hi`.
    fn between(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// Where the label of a leaf sits, and at what size, or `None` when the rect
/// cannot hold its run.
///
/// The label centers in the rect, which reads as one caption per tile, and takes
/// the largest size that fits the rect's width and one line of its height, up to
/// [`FONT_LEAF`] times `labels`.
/// The scale is a ceiling: a tile whose own room decides its caption keeps that
/// size at any level, and a scale below 1.0 never takes a word under
/// [`FONT_MIN`], because a label that cannot be read is not a smaller label.
/// The list is stated in frame units, so a tile that holds a label at the floor
/// keeps it for a zoom to reveal.
/// A tile that would need a size below the floor carries none: the letters would
/// run over the outline into the tile beside it, and one no taller than a line
/// would draw its label outside itself.
fn leaf_label(placed: &Placed, labels: f32) -> Option<(f32, f32, f32)> {
    let rect = placed.rect;
    let by_width = fit_width(&placed.node.label, rect.width() - LEAF_PAD * 2.0);
    let by_height = rect.height() / LINE;
    if by_width.is_nan() || by_width < FONT_MIN || by_height < FONT_MIN {
        return None;
    }
    let font = by_width.min(by_height).min(FONT_LEAF * labels);
    let baseline = rect.min_y() + rect.height() / 2.0 + font * 0.35;
    let x = rect.min_x() + rect.width() / 2.0;
    Some((x, baseline, font))
}

/// `color` at three quarters of its channels, for a group band under its label.
fn dim(color: Color) -> Color {
    let ch = |value: u8| value / 4 * 3;
    Color::new(ch(color.r), ch(color.g), ch(color.b), color.a)
}

/// Paint the part of `layout` that `region` covers, at `scale` device pixels per
/// frame unit.
///
/// The map is painted from the layout itself, the way it is listed from it: a
/// tile is a fill, a rect's boundary is a stroke, and a label is the outlines of
/// the host's sans-serif face.
/// A document and an XML parse stood here before, and a picture of sixteen
/// hundred rectangles paid four megabytes of tree and a round trip through
/// `<rect>` elements to land on the same pixels this function writes.
fn painted(
    layout: &[Placed],
    region: Crop,
    scale: f32,
    labels: f32,
) -> Result<DecodedImage, SurfaceError> {
    let mut sheet = Sheet::new(region, scale)?;
    sheet.pixmap.fill(rgba(PAPER));
    // The fills, then the outlines over them, then the labels over those: an
    // outline is drawn after every fill, because half of it lands on the
    // neighbour's tile and that half is what makes two touching lines overlap
    // instead of add up.
    for placed in layout {
        if !sheet.needs(placed.rect) {
            continue;
        }
        let (rect, color) = match placed.ink {
            Ink::Leaf => (placed.rect, placed.fill),
            Ink::Group { band, .. } => (band, dim(placed.fill)),
            Ink::Bare => continue,
        };
        sheet.fill(rect, color);
    }
    for placed in layout {
        if placed.rect.is_empty() || !sheet.needs(placed.rect) {
            continue;
        }
        let width = outline_for(placed);
        sheet.outline(placed.rect, width);
    }
    for placed in layout {
        let Some((anchor, baseline, size)) = label_at(placed, labels) else {
            continue;
        };
        // A caption is sized from an *estimate* of its advance width, so a run of
        // wide letters can hang past its own rect: the cull pads by the size the
        // label draws at and not by the line it does not have.
        if !sheet.reaches(placed.rect, size) {
            continue;
        }
        sheet.label(&placed.node.label, anchor, baseline, size);
    }
    Ok(sheet.finish())
}

/// A pixmap, and the frame-to-pixel mapping of one paint.
struct Sheet {
    pixmap: tiny_skia::Pixmap,
    /// Device pixels per frame unit, the fit to the texture side included.
    scale: f32,
    /// The frame corner that lands on the pixel origin.
    origin: (f32, f32),
}

impl Sheet {
    /// A pixmap for `region`, `scale` device pixels per frame unit.
    ///
    /// A region larger than the texture limit would ask for more pixels than an
    /// upload takes, so the paint drops resolution instead of clipping and the
    /// draw stretches it back over the region.
    fn new(region: Crop, scale: f32) -> Result<Self, SurfaceError> {
        let wanted = (region.width() * scale)
            .max(region.height() * scale)
            .max(1.0);
        let limit = crate::MAX_TEXTURE_SIDE as f32;
        let fit = if wanted > limit { limit / wanted } else { 1.0 };
        let width = (region.width() * scale * fit).round().max(1.0) as u32;
        let height = (region.height() * scale * fit).round().max(1.0) as u32;
        let pixmap = tiny_skia::Pixmap::new(width, height)
            .ok_or_else(|| SurfaceError::Render("the treemap found no pixmap".to_owned()))?;
        Ok(Sheet {
            pixmap,
            scale: scale * fit,
            origin: (region.min_x(), region.min_y()),
        })
    }

    /// Whether `rect` reaches the pixels of this paint.
    ///
    /// The test pads the region by the heaviest line of the map, because an
    /// outline straddles its rect: half of a top-level line lies outside the
    /// rect it draws. A deep zoom of a patch therefore walks the layout and
    /// draws a handful of it.
    fn needs(&self, rect: Crop) -> bool {
        self.reaches(rect, OUTLINE_TOP / 2.0)
    }

    /// Whether `rect`, grown by `slack` frame units on every side, reaches the
    /// pixels of this paint.
    fn reaches(&self, rect: Crop, slack: f32) -> bool {
        let (width, height) = self.extent();
        rect.max_x() > self.origin.0 - slack
            && rect.min_x() < self.origin.0 + width + slack
            && rect.max_y() > self.origin.1 - slack
            && rect.min_y() < self.origin.1 + height + slack
    }

    /// The frame box this paint covers.
    fn extent(&self) -> (f32, f32) {
        (
            self.pixmap.width() as f32 / self.scale,
            self.pixmap.height() as f32 / self.scale,
        )
    }

    /// `rect` in device pixels.
    fn device(&self, rect: Crop) -> Option<tiny_skia::Rect> {
        tiny_skia::Rect::from_xywh(
            (rect.min_x() - self.origin.0) * self.scale,
            (rect.min_y() - self.origin.1) * self.scale,
            rect.width() * self.scale,
            rect.height() * self.scale,
        )
    }

    /// Fill `rect` with `color`.
    fn fill(&mut self, rect: Crop, color: Color) {
        let Some(device) = self.device(rect) else {
            return;
        };
        self.pixmap.fill_rect(
            device,
            &paint_of(color),
            tiny_skia::Transform::identity(),
            None,
        );
    }

    /// Stroke `rect`'s own boundary, `width` frame units wide.
    fn outline(&mut self, rect: Crop, width: f32) {
        let Some(device) = self.device(rect) else {
            return;
        };
        let path = tiny_skia::PathBuilder::from_rect(device);
        self.pixmap.stroke_path(
            &path,
            &paint_of(PAPER),
            &tiny_skia::Stroke {
                width: width * self.scale,
                ..tiny_skia::Stroke::default()
            },
            tiny_skia::Transform::identity(),
            None,
        );
    }

    /// Fill the glyphs of `label`, from `anchor` on `baseline`, at `size`.
    fn label(&mut self, label: &str, anchor: Anchor, baseline: f32, size: f32) {
        if !(size.is_finite() && size > 0.0) {
            return;
        }
        let Some(advances) = label_run_of(label) else {
            return;
        };
        let mut x = pen_start(anchor, &advances, size);
        for &(id, advance) in advances.iter() {
            if let Some(path) = glyph_path(id) {
                // The outline is the face's at one em and y-up, so the size
                // scales it and the flip lands it on the page.
                let at = tiny_skia::Transform::from_row(
                    size * self.scale,
                    0.0,
                    0.0,
                    -size * self.scale,
                    (x - self.origin.0) * self.scale,
                    (baseline - self.origin.1) * self.scale,
                );
                self.pixmap.fill_path(
                    &path,
                    &paint_of(INK),
                    tiny_skia::FillRule::Winding,
                    at,
                    None,
                );
            }
            x += advance * size;
        }
    }

    /// The pixels of this paint.
    fn finish(self) -> DecodedImage {
        let (width, height) = (self.pixmap.width(), self.pixmap.height());
        // Every paint of a map is opaque, so the premultiplied buffer the
        // rasterizer writes is the straight-alpha one the viewer uploads.
        DecodedImage::from_exact(ImgW::new(width), ImgH::new(height), self.pixmap.take())
    }
}

/// `color` as the rasterizer's paint.
fn paint_of(color: Color) -> tiny_skia::Paint<'static> {
    // The pixmap is handed up as straight alpha (see [`Sheet::finish`]), which is
    // true only while every paint of a map is opaque: the paper, the ink and the
    // shades of [`shade`] all are, and a translucent one would darken the plane
    // silently instead of reading as a see-through color.
    debug_assert_eq!(color.a, 255, "a treemap paints opaque colors only");
    tiny_skia::Paint {
        shader: tiny_skia::Shader::SolidColor(rgba(color)),
        anti_alias: true,
        ..tiny_skia::Paint::default()
    }
}

/// `color` as the rasterizer's own color type.
fn rgba(color: Color) -> tiny_skia::Color {
    tiny_skia::Color::from_rgba8(color.r, color.g, color.b, color.a)
}

/// The outline of one glyph at one em, in the y-up space the face writes.
///
/// One entry per glyph id, because [`crate::svg::sans_serif_face`] hands out one
/// face for the process: an outline is a pure function of an id under that face,
/// and a size scales it when it is painted, so a tile's caption and a sector's
/// header share the entry. Resolving one walks the face's own glyph table, which
/// is worth a memo when a map draws four thousand glyphs of some hundred
/// letters.
fn glyph_path(id: u32) -> Option<Arc<tiny_skia::Path>> {
    // A memo of a pure function: a poisoned lock answers the table it holds,
    // because the entry it lost is one a later call resolves again.
    let cache = GLYPHS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = cache.get(&id) {
        return entry.clone();
    }
    // The first paint of a map misses a hundred ids, and resolving one parses the
    // face and walks its glyph table, so the lock is dropped for it: two workers
    // that miss the same id resolve it twice and keep the same answer, which is
    // cheaper than a patch waiting on the other worker's hundred.
    drop(cache);
    let outline = resolved(id);
    GLYPHS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(id)
        .or_insert(outline)
        .clone()
}

/// The outline of glyph `id` at one em, resolved from the label face.
fn resolved(id: u32) -> Option<Arc<tiny_skia::Path>> {
    use skrifa::{
        FontRef, MetadataProvider as _,
        instance::{LocationRef, Size},
        outline::DrawSettings,
    };
    crate::svg::sans_serif_face().and_then(|(bytes, face)| {
        let font = FontRef::from_index(&bytes, face).ok()?;
        let glyph = font.outline_glyphs().get(skrifa::GlyphId::new(id))?;
        let mut pen = Pen(tiny_skia::PathBuilder::new());
        glyph
            .draw(
                DrawSettings::unhinted(Size::new(1.0), LocationRef::default()),
                &mut pen,
            )
            .ok()?;
        Some(Arc::new(pen.0.finish()?))
    })
}

/// The pen of one glyph: skrifa's outline commands into a tiny-skia path.
struct Pen(tiny_skia::PathBuilder);

impl skrifa::outline::OutlinePen for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }

    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.0.quad_to(cx, cy, x, y);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.cubic_to(cx0, cy0, cx1, cy1, x, y);
    }

    fn close(&mut self) {
        self.0.close();
    }
}

/// The outline of each glyph of the label face, keyed by glyph id.
///
/// A process-wide table because no owner can pass it down: [`painted`] paints
/// whatever layout a caller hands it, and an outline is a pure function of a
/// glyph id under the one face [`crate::svg::sans_serif_face`] hands out.
static GLYPHS: LazyLock<Mutex<HashMap<u32, Option<Arc<tiny_skia::Path>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// A treemap: one plane that takes the shape of the window that shows it.
#[derive(Debug)]
pub struct TreemapSurface {
    tree: Node,
    canvas: Mutex<Canvas>,
}

/// The frame a treemap paints and the label scale it paints it at.
///
/// The plane is the window's shape, so nothing here is a size the source chose:
/// a resize rewrites the frame and the whole picture is laid out again.
#[derive(Debug)]
struct Canvas {
    /// The plane size the view frames, which follows the window.
    frame: Size,
    /// The scale of every label of the map, which is the map's alternative zoom
    /// (see [`Surface::alt_zoom`]) and 1.0 until the view hands over another.
    labels: f32,
    /// The primitives of `frame` at `labels`, built by the first draw that asks
    /// for them.
    ///
    /// The list holds no scale and no region, so it survives every zoom and pan
    /// of the same frame and only a resize or a step of the label scale rebuilds
    /// it. No layout is kept beside it: a layout borrows the tree it draws and
    /// costs a tenth of the paint that reads it.
    scene: Option<(Size, f32, Arc<[Primitive]>)>,
}

impl TreemapSurface {
    /// Open `path` as a treemap.
    ///
    /// The file is opened and never read: a `.treemap` path is a way to ask for
    /// the sample tree, so its bytes cannot change the picture, and a path that
    /// vanished still fails here like every other source.
    ///
    /// # Errors
    ///
    /// The function errors when the file cannot be opened.
    pub fn open(path: &Path) -> Result<Self, SurfaceError> {
        Ok(Self::from_tree(open_file(path)?))
    }

    /// A treemap of `tree`, framed for the default window.
    #[must_use]
    pub fn from_tree(tree: Node) -> Self {
        TreemapSurface {
            tree,
            canvas: Mutex::new(Canvas {
                frame: Self::frame_for(DEFAULT_FRAME),
                labels: 1.0,
                scene: None,
            }),
        }
    }

    /// The plane a treemap takes for a window of `win` pixels.
    ///
    /// The shape is the window's, so a fit covers every edge, and the long side
    /// clamps into the range a vector base raster takes: the declared size and
    /// the base raster then agree, and a region arrives in frame units.
    fn frame_for(win: Size) -> Size {
        let sane = |value: f32| {
            if value.is_finite() && value > 0.0 {
                value
            } else {
                1.0
            }
        };
        let (w, h) = (sane(win.w), sane(win.h));
        let long = w.max(h);
        let side = crate::svg::base_side(long).raw().max(1) as f32;
        let scale = side / long;
        Size {
            w: (w * scale).round().max(1.0),
            h: (h * scale).round().max(1.0),
        }
    }

    /// Paint `view` of the map: the rect of the plane it names, at the pixels
    /// per unit it names.
    ///
    /// The paint is the expensive half, so it happens on the caller's worker and
    /// never at [`Surface::bounds`]: a resize frame only records the new frame.
    /// The layout is laid out here rather than kept, because a layout is a tenth
    /// of a millisecond of the paint it feeds and it borrows the tree it draws.
    fn paint(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        let (frame, labels) = {
            let canvas = self.canvas.lock().map_err(|_| locked())?;
            (canvas.frame, canvas.labels)
        };
        let placed = laid_out(&self.tree, frame, labels);
        let region = view.region.unwrap_or(frame.whole());
        painted(&placed, region, view.scale, labels)
    }
}

/// The primitives of one layout, `frame` units wide, at the label scale
/// `labels`.
///
/// This is the list the window draws, and the same three passes [`painted`]
/// writes as pixels: the paper, one rect per tile, the darker band of a group,
/// one outline per rect, and one glyph run per label.
/// The outlines are second because half of each lands on the neighbour's tile
/// (see [`outline`]).
fn primitives(layout: &[Placed], frame: Size, labels: f32) -> Vec<Primitive> {
    let mut out = Vec::with_capacity(layout.len() * 3 + 1);
    // The paper fills first, so the plane never holds the window color behind
    // it, and a tile left empty shows paper and not a hole.
    out.push(Primitive::Rect {
        rect: scene::rect_of(frame.whole()),
        paint: Paint::Solid(PAPER),
    });
    for placed in layout {
        match placed.ink {
            Ink::Leaf => {
                out.push(Primitive::Rect {
                    rect: scene::rect_of(placed.rect),
                    paint: Paint::Solid(placed.fill),
                });
            }
            Ink::Group { band, .. } => {
                out.push(Primitive::Rect {
                    rect: scene::rect_of(band),
                    paint: Paint::Solid(dim(placed.fill)),
                });
            }
            Ink::Bare => {}
        }
    }
    for placed in layout {
        if let Some(line) = outline(placed) {
            out.push(line);
        }
    }
    for placed in layout {
        let Some((anchor, baseline, size)) = label_at(placed, labels) else {
            continue;
        };
        if let Some(run) = label_run(&placed.node.label, anchor, baseline, size) {
            out.push(run);
        }
    }
    out
}

/// What a placed rect writes: the anchor its pen starts from, the baseline it
/// sits on, and the size of its label.
///
/// One placement per label, read by both painters: the list of primitives the
/// window draws and the pixels a cell or a settled plane gets. A header's pen
/// starts at its band's pad and a caption centers on its rect's middle, because
/// the estimate decides a label's *size* and never where a word starts — two
/// painters that measured the same word for its position put a header nine to
/// twelve units off the other one.
fn label_at(placed: &Placed, labels: f32) -> Option<(Anchor, f32, f32)> {
    match placed.ink {
        Ink::Leaf => {
            let (center, baseline, font) = leaf_label(placed, labels)?;
            Some((Anchor::Center(center), baseline, font))
        }
        Ink::Group { band, font } => Some((
            Anchor::Left(band.min_x() + BAND_PAD),
            band.min_y() + band.height() / 2.0 + font * 0.35,
            font,
        )),
        Ink::Bare => None,
    }
}

/// The outline of one placed rect, in the paper color, or `None` for a rect
/// with no area.
///
/// The stroke straddles the rect's own boundary, so half of it lands on the
/// neighbour's tile: two outlines on one line cover the same pixels, and the
/// line shows the thicker of the two rather than their sum.
fn outline(placed: &Placed) -> Option<Primitive> {
    let rect = placed.rect;
    if rect.is_empty() {
        return None;
    }
    let width = outline_for(placed);
    Some(Primitive::Path {
        path: kurbo::Shape::into_path(scene::rect_of(rect), 1e-3),
        transform: kurbo::Affine::IDENTITY,
        fill: None,
        fill_rule: scene::FillRule::NonZero,
        stroke: Some(scene::Stroke {
            // A square corner and a butt cap, which is what the raster half
            // strokes too: a rounded join would round the outer corner of a
            // level by half its line, and the two painters would disagree there.
            style: kurbo::Stroke::new(f64::from(width))
                .with_join(kurbo::Join::Miter)
                .with_caps(kurbo::Cap::Butt),
            paint: Paint::Solid(PAPER),
        }),
    })
}

/// Where a run of a label sits: where its pen starts, or the middle of its
/// advance width.
///
/// The two are what a text renderer calls a run's start and its middle, and
/// neither is the ink: a glyph's first pixel sits right of its pen by its left
/// side bearing.
/// Both painters of this module read one placement per label ([`label_at`]), so
/// a header never rests at one x and jumps to another when the list takes the
/// window over from the raster plane.
#[derive(Clone, Copy)]
enum Anchor {
    /// The pen starts here.
    Left(f32),
    /// The advance width centers here.
    Center(f32),
}

/// The glyph run of one label, placed by `anchor` and sitting on `baseline`.
///
/// A label is text this tree lays out itself, so it answers a
/// [`Primitive::Glyphs`] run rather than a picture: the outlines come from the
/// host's sans-serif face and stay sharp at any zoom.
/// `None` on a host with no such face, and then the rectangle keeps its fill and
/// carries no label.
fn label_run(label: &str, anchor: Anchor, baseline: f32, size: f32) -> Option<Primitive> {
    if !(size.is_finite() && size > 0.0) {
        return None;
    }
    let (font, face) = crate::svg::sans_serif_face()?;
    let glyphs = place_run(label, &font, face, size, anchor, baseline)?;
    if glyphs.is_empty() {
        return None;
    }
    Some(Primitive::Glyphs {
        run: scene::GlyphRun {
            font,
            face,
            size,
            glyphs: Arc::from(glyphs),
        },
        transform: kurbo::Affine::IDENTITY,
        paint: Paint::Solid(INK),
    })
}

/// Where each glyph of `label` lands, measured at `size`.
///
/// The pen starts where `anchor` puts it, so a caller states the placement the
/// document writes: a run that centers is as wide as its own real advances, and
/// a run that starts needs no width at all.
fn place_run(
    label: &str,
    font: &[u8],
    face: u32,
    size: f32,
    anchor: Anchor,
    baseline: f32,
) -> Option<Vec<scene::PlacedGlyph>> {
    let advances = run_of(label, font, face)?;
    let mut x = pen_start(anchor, &advances, size);
    let mut out = Vec::with_capacity(advances.len());
    for &(id, advance) in advances.iter() {
        out.push(scene::PlacedGlyph { id, x, y: baseline });
        x += advance * size;
    }
    Some(out)
}

/// Where the pen of a run starts, for an anchor and a measured run.
///
/// An advance is a fraction of the label size and nothing else, so one run
/// measured at one unit serves every size a frame gives it.
fn pen_start(anchor: Anchor, advances: &[(u32, f32)], size: f32) -> f32 {
    match anchor {
        Anchor::Left(left) => left,
        Anchor::Center(center) => {
            let width: f32 = advances
                .iter()
                .map(|&(_, advance)| advance * size)
                .sum::<f32>();
            center - width / 2.0
        }
    }
}

/// The measured run of `label`, from the face this process resolved.
fn label_run_of(label: &str) -> Option<Run> {
    let (font, face) = crate::svg::sans_serif_face()?;
    run_of(label, &font, face)
}

/// The glyph ids of `label` and their advances at one unit of size, or `None`
/// when the face does not carry the run.
///
/// Resolving a run parses the face, walks its charmap and reads a metric per
/// character, which costs about 260 ns a label; a map fits five hundred labels
/// into one frame, so that measurement is a third of the list a frame rebuilds
/// on every resize. The run is a pure function of the label and the face, and
/// [`sans_serif_face`] hands out one face for the process, so one entry serves
/// every frame and every label that names it.
///
/// [`sans_serif_face`]: crate::svg::sans_serif_face
fn run_of(label: &str, font: &[u8], face: u32) -> Option<Run> {
    use skrifa::{
        FontRef, MetadataProvider as _,
        instance::{LocationRef, Size},
    };
    // A memo of a pure function: a poisoned lock answers the table it holds,
    // because the entry it lost is one a later call measures again.
    let mut runs = RUNS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(run) = runs.get(label) {
        return run.clone();
    }
    let measured = FontRef::from_index(font, face).ok().and_then(|font_ref| {
        let charmap = font_ref.charmap();
        // One unit of label size is the size this run is measured at.
        let metrics = font_ref.glyph_metrics(Size::new(1.0), LocationRef::default());
        let mut advances = Vec::with_capacity(label.chars().count());
        for ch in label.chars() {
            let id = charmap.map(ch)?;
            advances.push((id.to_u32(), metrics.advance_width(id).unwrap_or(0.0)));
        }
        Some(Arc::from(advances))
    });
    runs.insert(label.into(), measured.clone());
    measured
}

/// The glyph ids of one label and their advances at one unit of label size.
type Run = Arc<[(u32, f32)]>;

/// The run of each label this process has measured, keyed by the label.
///
/// A process-wide table because no owner can pass it down: [`layout`] and
/// [`primitives`] are public functions of a tree and a frame, and a label's run
/// is a pure function of the label under the one face
/// [`crate::svg::sans_serif_face`] hands out, so a second copy of it would
/// measure the same bytes again.
static RUNS: LazyLock<Mutex<HashMap<Box<str>, Option<Run>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The file, opened and dropped, so a path that vanished fails at open.
///
/// The tree is the sample tree either way: a `.treemap` file carries no data
/// this backend reads.
fn open_file(path: &Path) -> Result<Node, SurfaceError> {
    std::fs::File::open(path)?;
    Ok(sample_tree())
}

/// The error a poisoned canvass lock answers.
fn locked() -> SurfaceError {
    SurfaceError::Render("the treemap canvas lock is poisoned".into())
}

impl Surface for TreemapSurface {
    fn plane_count(&self) -> usize {
        1
    }

    fn bounds(&self, plane: usize) -> Result<Size, SurfaceError> {
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        Ok(self.canvas.lock().map_err(|_| locked())?.frame)
    }

    fn render_whole(&self, plane: usize, scale: f32) -> Result<DecodedImage, SurfaceError> {
        // The plane is the frame, so a whole render is a region render of all of
        // it.
        self.render(View::whole(plane, scale))
    }

    fn render(&self, view: View) -> Result<DecodedImage, SurfaceError> {
        if view.plane != 0 {
            return Err(SurfaceError::Plane(view.plane));
        }
        if !(view.scale.is_finite() && view.scale > 0.0) {
            return Err(SurfaceError::Scale(view.scale));
        }
        // The layout anchors a region, so a patch paints only the rect the
        // window shows, at the scale it shows it.
        self.paint(view)
    }

    fn display(&self, plane: usize) -> Result<Option<Arc<[Primitive]>>, SurfaceError> {
        // The layout *is* the list: a rect per tile, the darker band of a group,
        // and one picture per label. No scale and no region, so a zoom reuses it
        // and only a resize of the window or a step of the label scale rebuilds
        // it.
        if plane != 0 {
            return Err(SurfaceError::Plane(plane));
        }
        let mut canvas = self.canvas.lock().map_err(|_| locked())?;
        let frame = canvas.frame;
        let labels = canvas.labels;
        if let Some((built, scale, list)) = canvas.scene.as_ref()
            && *built == frame
            && same_scale(*scale, labels)
        {
            return Ok(Some(Arc::clone(list)));
        }
        let placed = laid_out(&self.tree, frame, labels);
        let list: Arc<[Primitive]> = Arc::from(primitives(&placed, frame, labels));
        canvas.scene = Some((frame, labels, Arc::clone(&list)));
        Ok(Some(list))
    }

    fn progressive(&self) -> Result<Option<Box<dyn ChunkSource>>, SurfaceError> {
        // The layout lays out and paints in one step.
        Ok(None)
    }

    // The tree paints at any scale, so a settled zoom pays for a sharper patch
    // of the same map.
    fn can_refine(&self) -> bool {
        true
    }

    fn frame_window(&self, win: Size) -> bool {
        let frame = Self::frame_for(win);
        let Ok(mut canvas) = self.canvas.lock() else {
            // A poisoned lock keeps the frame it had: a treemap that cannot
            // paint again has no new frame to answer.
            return false;
        };
        if canvas.frame == frame {
            return false;
        }
        canvas.frame = frame;
        true
    }

    fn alt_zoom(&self) -> Option<AltZoom> {
        // The scale of the map's labels: a header takes the room its band needs,
        // so a step of it takes that room from the tiles below and the map lays
        // itself out again.
        Some(TEXT_RANGE)
    }

    fn set_alt_zoom(&self, level: f32) -> bool {
        let Ok(mut canvas) = self.canvas.lock() else {
            // A poisoned lock keeps the scale it had: a treemap that cannot lay
            // itself out again has no new picture to answer.
            return false;
        };
        let level = TEXT_RANGE.clamp(level);
        if same_scale(canvas.labels, level) {
            return false;
        }
        canvas.labels = level;
        true
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// The label scale a map opens at, which is what a layout test reads.
    const OPEN: f32 = 1.0;

    /// A frame of the default window.
    fn frame() -> Crop {
        DEFAULT_FRAME.whole()
    }

    /// The leaf rects of a layout.
    fn leaves(placed: &[Placed]) -> Vec<Crop> {
        placed
            .iter()
            .filter(|p| matches!(p.ink, Ink::Leaf))
            .map(|p| p.rect)
            .collect()
    }

    /// Whether `inner` lies inside `outer` to within a thousandth of a pixel.
    ///
    /// A rect stores its corner and its size, so a far edge that lands exactly on
    /// the boundary rounds apart in the last digit of an `f32`.
    fn inside(inner: Crop, outer: Crop) -> bool {
        const EPSILON: f32 = 1e-3;
        inner.is_empty()
            || (inner.min_x() >= outer.min_x() - EPSILON
                && inner.min_y() >= outer.min_y() - EPSILON
                && inner.max_x() <= outer.max_x() + EPSILON
                && inner.max_y() <= outer.max_y() + EPSILON)
    }

    /// Whether two rects share more than a thousandth of a pixel.
    ///
    /// A rect stores its corner and its size, so the far edge of one rect and
    /// the near edge of its neighbour round apart in the last digit of an
    /// `f32` when the two neighbours were summed in different orders.
    /// A raster rounds to whole pixels, so that share paints nothing.
    fn overlaps(a: Crop, b: Crop) -> bool {
        const EPSILON: f32 = 1e-3;
        a.min_x() + EPSILON < b.max_x()
            && b.min_x() + EPSILON < a.max_x()
            && a.min_y() + EPSILON < b.max_y()
            && b.min_y() + EPSILON < a.max_y()
    }

    #[test]
    fn the_sample_tree_is_the_same_on_every_run() {
        assert_eq!(sample_tree(), sample_tree());
    }

    #[test]
    fn the_sample_tree_reaches_three_levels_and_about_two_thousand_leaves() {
        let tree = sample_tree();
        assert_eq!(tree.children.len(), SECTORS.len());
        assert_eq!(tree.children[0].children.len(), 5);
        let count = leaves(&layout(&tree, frame(), OPEN)).len();
        assert!(
            (1000..3000).contains(&count),
            "the sample tree holds {count} leaves"
        );
    }

    #[test]
    fn every_leaf_lands_inside_the_frame() {
        let tree = sample_tree();
        let outer = frame();
        for rect in leaves(&layout(&tree, outer, OPEN)) {
            assert!(inside(rect, outer), "{rect:?} leaves the frame {outer:?}");
        }
    }

    #[test]
    fn two_leaves_never_share_a_pixel() {
        let rects = leaves(&layout(&sample_tree(), frame(), OPEN));
        for (i, a) in rects.iter().enumerate() {
            for b in &rects[i + 1..] {
                assert!(!overlaps(*a, *b), "{a:?} overlaps {b:?}");
            }
        }
    }

    /// The bands take their share and the outlines take none, so the leaves
    /// cover most of the frame: every level's line is painted over the tiles
    /// rather than taken out of them, and only the group headers keep area for
    /// themselves.
    #[test]
    fn the_leaves_cover_most_of_the_frame_and_leave_it_only_to_the_bands() {
        let outer = frame();
        let covered: f32 = leaves(&layout(&sample_tree(), outer, OPEN))
            .iter()
            .map(|rect| rect.width() * rect.height())
            .sum();
        let share = covered / (outer.width() * outer.height());
        assert!((0.75..0.95).contains(&share), "the leaves cover {share}");
    }

    /// A containing group draws a heavier line than what it holds, so the depth
    /// of a group still reads now that the lines overlap instead of adding up.
    ///
    /// A sector of the sample map draws the heaviest line and an industry the one
    /// below it, and a tile the finest — which is the whole table, read off the
    /// map a reader sees rather than off the three constants.
    #[test]
    fn a_containing_group_draws_a_heavier_line() {
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        let mut sectors = 0;
        let mut industries = 0;
        for node in &placed {
            if !matches!(node.ink, Ink::Group { .. }) {
                continue;
            }
            match node.depth {
                0 => {
                    assert!((outline_for(node) - OUTLINE_TOP).abs() < 1e-6);
                    sectors += 1;
                }
                1 => {
                    assert!((outline_for(node) - OUTLINE_MID).abs() < 1e-6);
                    industries += 1;
                }
                _ => {}
            }
        }
        assert!(
            sectors > 0 && industries > 0,
            "the map holds {sectors} sectors and {industries} industries"
        );
        // Read off the map as it draws it: the line of the heaviest placed group
        // stands over an industry's, and an industry's over a tile's.
        assert_eq!(placed[0].depth, 0, "the first placed node is a sector");
        let sector = outline_for(&placed[0]);
        assert!(
            sector > OUTLINE_MID && OUTLINE_MID > OUTLINE_LEAF,
            "a sector reads heavier than an industry and an industry heavier than a tile"
        );
    }

    /// A tile is a tile wherever it sits, and never the line of a group.
    ///
    /// The line used to follow the node's depth alone, so a tree of two levels —
    /// a sector whose children are leaves, which is what the public `Node` lets a
    /// caller build — drew its tiles at an industry's weight, and a tree of one
    /// level drew a sector's line around the whole plane.
    #[test]
    fn a_tile_carries_the_finest_line_wherever_it_sits() {
        let tree = Node::group(
            "root",
            vec![
                Node::group("a", vec![Node::leaf("aa", 1.0), Node::leaf("ab", 1.0)]),
                Node::group("b", vec![Node::leaf("ba", 1.0), Node::leaf("bb", 1.0)]),
            ],
        );
        let placed = layout(&tree, frame(), OPEN);
        let leaves: Vec<&Placed> = placed
            .iter()
            .filter(|node| matches!(node.ink, Ink::Leaf))
            .collect();
        assert_eq!(leaves.len(), 4, "the shallow-tree map holds four tiles");
        for leaf in leaves {
            assert_eq!(leaf.depth, 1, "a tile of this map sits in a sector");
            assert!(
                (outline_for(leaf) - OUTLINE_LEAF).abs() < 1e-6,
                "a tile draws the finest line of the map, and it drew {}",
                outline_for(leaf)
            );
        }
        // A map that is one tile alone is a tile too, and not a frame around the
        // window.
        let only = Node::leaf("only", 1.0);
        let alone = layout(&only, frame(), OPEN);
        assert_eq!(alone.len(), 1);
        assert!((outline_for(&alone[0]) - OUTLINE_LEAF).abs() < 1e-6);
    }

    /// A boundary between two tiles of this map is one line of ink, and never
    /// two lines and a gutter.
    ///
    /// Each rect used to deflate before it laid its children out, so a nesting
    /// level took room out of the level below it and the black of a map was the
    /// sum of every level it crossed: two companies of different sectors were
    /// 13 frame pixels apart (`2.5 + 2.5 + 1.5` on each side), those of two
    /// industries of one sector 8, and those of one industry 3. The lines
    /// straddle their boundaries now, so nothing is taken out of the plane and
    /// the black between two tiles is one line.
    #[test]
    fn a_level_takes_no_room_out_of_the_plane() {
        let outer = frame();
        let tree = sample_tree();
        let placed = layout(&tree, outer, OPEN);
        let area = |rect: Crop| f64::from(rect.width()) * f64::from(rect.height());
        // The tiles and the bands of the groups are the plane: no level keeps a
        // margin for the line it draws.
        let covered: f64 = placed
            .iter()
            .filter_map(|node| match node.ink {
                Ink::Leaf => Some(node.rect),
                Ink::Group { band, .. } => Some(band),
                Ink::Bare => None,
            })
            .map(area)
            .sum();
        let whole = area(outer);
        assert!(
            (covered - whole).abs() < whole * 1e-3,
            "the rects cover {covered} of {whole}: the rest is a gutter"
        );
        for node in &placed {
            assert!(inside(node.rect, outer), "{:?} leaves the frame", node.rect);
        }
    }

    /// The black across a boundary is one line, and never two lines and a
    /// gutter.
    ///
    /// The gutters used to add up per level, so a map of fifteen hundred tiles
    /// read as a wall of black frames. The outlines straddle their boundaries
    /// now, so the lines on one boundary cover the same pixels and the black a
    /// reader sees is the heaviest of them and never their sum.
    #[test]
    fn a_boundary_between_two_tiles_shows_one_line() {
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        let surface = TreemapSurface::from_tree(sample_tree());
        let image = surface.render_whole(0, 1.0).expect("a plane");
        let (width, height) = (image.width().raw() as usize, image.height().raw() as usize);
        let rgba = image.as_rgba();
        // The paper's own luma is 16 and the darkest fill's is 59, so a tenth of
        // the sum separates a line from the tile beside it.
        let ink = |x: usize, y: usize| {
            let at = (y * width + x) * 4;
            3 * u32::from(rgba[at]) + 6 * u32::from(rgba[at + 1]) + u32::from(rgba[at + 2]) < 300
        };
        let widest = OUTLINE_TOP.ceil() as usize;
        let mut measured = 0;
        for (index, left) in placed.iter().enumerate() {
            if !matches!(left.ink, Ink::Leaf) {
                continue;
            }
            for right in &placed[index + 1..] {
                let (a, b) = (left.rect, right.rect);
                if !matches!(right.ink, Ink::Leaf) || (a.max_x() - b.min_x()).abs() > 1e-3 {
                    continue;
                }
                let (top, bottom) = (a.min_y().max(b.min_y()), a.max_y().min(b.max_y()));
                if bottom - top < 6.0 {
                    continue;
                }
                let x = a.max_x().round() as usize;
                // The narrowest of a few rows of the pair, because a row that
                // lands on the corner where a third tile begins crosses that
                // tile's own line and says nothing about this boundary.
                let run = (1..=5_u32)
                    .map(|share| {
                        let y = (top + (bottom - top) * share as f32 / 6.0) as usize;
                        let y = y.min(height - 1);
                        let from = (0..x).rev().find(|x| !ink(*x, y)).map_or(0, |x| x + 1);
                        let to = (x..width).find(|x| !ink(*x, y)).unwrap_or(width - 1);
                        to - from
                    })
                    .min()
                    .expect("a handful of rows");
                assert!(
                    run <= widest,
                    "the boundary at x={x} shows {run} pixels of ink, and a top-level line is \
                     {widest}: a level is adding to it"
                );
                measured += 1;
            }
        }
        assert!(measured > 100, "the map shares {measured} boundaries");
    }

    /// A placed leaf of `label` over `rect`, which is what a paint reads a
    /// label's size from.
    fn leaf_at(label: &'static str, rect: Crop) -> Placed<'static> {
        let node: &'static Node = Box::leak(Box::new(Node::leaf(label, 1.0)));
        Placed {
            rect,
            node,
            depth: 2,
            fill: shade(120.0, label),
            ink: Ink::Leaf,
        }
    }

    /// A label takes the largest size its own rect holds: up to the cap of the
    /// map, and never so small that the run leaves the tile.
    #[test]
    fn a_leaf_label_takes_the_room_its_rect_leaves() {
        let big = leaf_at("ABCD12", region::crop(0.0, 0.0, 200.0, 120.0));
        let (_, _, big_font) = leaf_label(&big, OPEN).expect("a wide tile carries its label");
        assert!(
            (big_font - FONT_LEAF).abs() < 1e-6,
            "a tile with room takes the cap of {FONT_LEAF}: {big_font}"
        );

        let small = leaf_at("ABCD12", region::crop(0.0, 0.0, 40.0, 14.0));
        let (_, _, small_font) = leaf_label(&small, OPEN).expect("a small tile still carries it");
        assert!(
            small_font < big_font && small_font > FONT_MIN,
            "a smaller tile takes a smaller label: {small_font} against {big_font}"
        );
        assert!(
            small_font <= fit_width(&small.node.label, small.rect.width()),
            "the label the small tile takes still fits it"
        );
    }

    /// A tile whose room runs out keeps its label at the floor and lets a zoom
    /// read it, and one that cannot hold even those letters carries none: the
    /// run would cross the outline into the tile beside it.
    #[test]
    fn a_tile_too_small_for_a_readable_label_still_keeps_one_it_can_hold() {
        // A tile that only holds a label below the size a reader could make out:
        // it keeps the word the list states, and a zoom is what reads it.
        let tiny = leaf_at("ABCD12", region::crop(0.0, 0.0, 24.0, 40.0));
        let (_, baseline, font) = leaf_label(&tiny, OPEN).expect("a small tile keeps its label");
        assert!(
            (FONT_MIN..7.0).contains(&font),
            "a small tile takes a size the map used to drop: {font}"
        );
        // The ink of one line, which the size has to stay inside: a descender
        // reaches a third of an em below the baseline and a capital about seven
        // tenths above it.
        assert!(
            baseline + font * 0.35 <= tiny.rect.max_y() + 1e-3
                && baseline - font * 0.7 >= tiny.rect.min_y() - 1e-3,
            "and the line it draws sits inside its tile"
        );

        let narrow = leaf_at("ABCD12", region::crop(0.0, 0.0, 12.0, 40.0));
        assert!(
            leaf_label(&narrow, OPEN).is_none(),
            "a tile narrower than its run at the floor carries no label"
        );
        let squat = leaf_at("ABCD12", region::crop(0.0, 0.0, 60.0, 4.0));
        assert!(
            leaf_label(&squat, OPEN).is_none(),
            "a tile no taller than the floor's line carries no label"
        );
    }

    /// A group's header follows its own width, and its band never takes more
    /// than a third of the rect: a header in a wide sector reads from across the
    /// window and one in a narrow group still fits its strip.
    #[test]
    fn a_group_band_grows_with_its_rect() {
        let wide = band_for(region::crop(0.0, 0.0, 600.0, 300.0), 0, "Technology", OPEN)
            .expect("a wide group carries a band");
        let narrow = band_for(region::crop(0.0, 0.0, 80.0, 300.0), 0, "Technology", OPEN)
            .expect("a narrow group carries a band");
        assert!(
            wide.1 > narrow.1,
            "the wide band's header is larger: {} against {}",
            wide.1,
            narrow.1
        );
        assert!(
            (wide.1 - FONT_TOP).abs() < 1e-6,
            "a sector with room takes the cap of {FONT_TOP}: {}",
            wide.1
        );
        for (band, font) in [wide, narrow] {
            assert!(
                (band.height() - font * BAND).abs() < 1e-6,
                "the band measures its own header"
            );
            assert!(
                band.height() * BAND_SHARE <= 300.0 + 1e-3,
                "no band takes more than a third of the rect"
            );
        }
        assert!(
            band_for(region::crop(0.0, 0.0, 30.0, 300.0), 0, "Technology", OPEN).is_none(),
            "a group too narrow for its run carries no band"
        );
    }

    #[test]
    fn a_group_carries_a_band_exactly_when_its_label_fits() {
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        let banded: Vec<&Placed> = placed
            .iter()
            .filter(|p| matches!(p.ink, Ink::Group { .. }))
            .collect();
        assert!(!banded.is_empty(), "no group carries a label");
        for group in banded {
            let Ink::Group { band, .. } = group.ink else {
                unreachable!("the filter holds a band")
            };
            assert!(group.rect.contains_rect(&band));
            assert!(band.height() < group.rect.height() / 2.0);
        }
    }

    /// The alternative zoom is the scale of the map's labels: a group's band
    /// grows with the header it holds, so it hands its children the rect minus a
    /// taller band and the tiles below lay themselves out again in what is left.
    #[test]
    fn a_higher_label_scale_takes_its_room_from_the_children() {
        let tree = Node::group(
            "Market",
            vec![Node::group(
                "Sector",
                vec![
                    Node::leaf("AAA", 3.0),
                    Node::leaf("BBB", 2.0),
                    Node::leaf("CCC", 1.0),
                ],
            )],
        );
        let outer = region::crop(0.0, 0.0, 600.0, 400.0);
        let read = |labels: f32| -> (f32, f32, f32) {
            let placed = layout(&tree, outer, labels);
            let group = placed
                .iter()
                .find(|placed| matches!(placed.ink, Ink::Group { .. }))
                .expect("the sector lands first");
            let Ink::Group { band, font } = group.ink else {
                panic!("the sector carries a band at {labels}")
            };
            let child = placed
                .iter()
                .find(|placed| matches!(placed.ink, Ink::Leaf))
                .expect("a tile lands under the sector");
            (font, band.height(), child.rect.height())
        };
        let (open_font, open_band, open_child) = read(OPEN);
        let (big_font, big_band, big_child) = read(2.0);
        assert!(
            (big_font - open_font * 2.0).abs() < 1e-3,
            "the header doubles with the scale: {big_font} against {open_font}"
        );
        assert!(
            (big_band - open_band * 2.0).abs() < 1e-3,
            "and its band grows with it: {big_band} against {open_band}"
        );
        assert!(
            big_child < open_child,
            "so a tile under it takes the room the band left: {big_child} against {open_child}"
        );
    }

    /// The label scale is a ceiling and never a floor: a tile with room for a
    /// larger word takes it, and a tile whose own rect decides the size keeps
    /// that size at every level, because a caption that cannot grow is still the
    /// word the tile carries.
    #[test]
    fn a_tile_caption_grows_only_into_the_room_its_rect_leaves() {
        let roomy = leaf_at("ABCD12", region::crop(0.0, 0.0, 200.0, 120.0));
        let (_, _, open) = leaf_label(&roomy, OPEN).expect("a wide tile carries its label");
        let (_, _, bigger) = leaf_label(&roomy, 2.0).expect("and a larger one at a higher scale");
        assert!(
            (bigger - open * 2.0).abs() < 1e-3,
            "a tile with room doubles its caption: {bigger} against {open}"
        );

        // A tile whose width holds its run at five units and no more: the scale
        // raises the ceiling and its own room still answers the size.
        let cramped = leaf_at("ABCD12", region::crop(0.0, 0.0, 30.0, 20.0));
        let (_, _, small) = leaf_label(&cramped, OPEN).expect("a small tile carries its label");
        let (_, _, same) = leaf_label(&cramped, TEXT_MAX).expect("and keeps it at the top");
        assert!(
            (same - small).abs() < 1e-3,
            "a tile with no room keeps the size its rect gives it: {same} against {small}"
        );
        assert!(
            small < FONT_LEAF,
            "which is under the cap, so the scale was never what sized it"
        );
    }

    /// The top of the scale grows the words a map has room for and never deletes
    /// the ones it had: a scale that lifted the floor of a readable label would
    /// drop every caption of a small tile, and the map would keep its headers and
    /// no tiles.
    #[test]
    fn a_map_at_the_top_of_the_scale_still_labels_its_tiles() {
        let tree = sample_tree();
        let frame = DEFAULT_FRAME;
        let captions = |labels: f32| {
            laid_out(&tree, frame, labels)
                .iter()
                .filter(|placed| matches!(placed.ink, Ink::Leaf))
                .filter(|placed| leaf_label(placed, labels).is_some())
                .count()
        };
        let open = captions(OPEN);
        let top = captions(TEXT_MAX);
        assert!(open > 300, "the map labels {open} tiles at its own scale");
        assert!(
            top > open * 3 / 4,
            "the top of the scale keeps the captions a tile can still hold: {top} against {open}"
        );
    }

    /// The map's alternative zoom is the scale of its labels, and a level it does
    /// not paint yet is a new list: the level it already paints costs no rebuild.
    #[test]
    fn a_label_scale_rebuilds_the_list_and_a_repeat_does_not() {
        let surface = TreemapSurface::from_tree(sample_tree());
        assert_eq!(
            surface.alt_zoom(),
            Some(TEXT_RANGE),
            "a map states the levels its labels move between"
        );
        let open = surface.display(0).unwrap().expect("a map lists itself");
        assert!(!surface.set_alt_zoom(OPEN), "a map opens at 1.0");
        assert!(surface.set_alt_zoom(2.0), "a level it never painted");
        let zoomed = surface.display(0).unwrap().expect("a map lists itself");
        assert!(
            !Arc::ptr_eq(&open, &zoomed),
            "the list of the new level is a new one"
        );
        assert!(!surface.set_alt_zoom(2.0), "the level it paints already");
        assert!(Arc::ptr_eq(&zoomed, &surface.display(0).unwrap().unwrap()));
        // The stops are the map's own, so a caller that measures its level
        // elsewhere cannot push the text past what a rect can hold.
        assert!(surface.set_alt_zoom(TEXT_MAX * 4.0));
        assert!(!surface.set_alt_zoom(TEXT_MAX), "it landed on the stop");
        assert_eq!(surface.alt_zoom(), Some(TEXT_RANGE));
    }

    #[test]
    fn a_squarified_area_follows_its_weight() {
        let outer = region::crop(0.0, 0.0, 400.0, 300.0);
        let weights = [4.0, 2.0, 1.0, 1.0];
        let rects = squarify(&weights, outer);
        let area = outer.width() * outer.height();
        for (weight, rect) in weights.iter().zip(&rects) {
            let want = weight / 8.0 * area;
            let got = rect.width() * rect.height();
            assert!(
                (got - want).abs() < want * 0.02,
                "weight {weight} took {got} of {want}"
            );
        }
    }

    #[test]
    fn a_weight_of_zero_takes_an_empty_rect_and_the_rest_keeps_its_share() {
        let outer = region::crop(0.0, 0.0, 200.0, 100.0);
        let rects = squarify(&[1.0, 0.0, -2.0, 1.0], outer);
        assert!(rects[1].is_empty() && rects[2].is_empty());
        assert!((rects[0].width() * rects[0].height() - 10_000.0).abs() < 200.0);
        assert!((rects[3].width() * rects[3].height() - 10_000.0).abs() < 200.0);
    }

    #[test]
    fn a_frame_keeps_the_shape_of_its_window() {
        for (w, h) in [
            (1920.0, 1080.0),
            (800.0, 600.0),
            (600.0, 1000.0),
            (37.0, 91.0),
        ] {
            let frame = TreemapSurface::frame_for(Size { w, h });
            let want = w / h;
            let got = frame.w / frame.h;
            assert!((want - got).abs() < 0.01, "{w}x{h} took {frame:?}");
            assert!(frame.w.max(frame.h) >= 1024.0 && frame.w.max(frame.h) <= 8192.0);
        }
    }

    /// A pixel of window stretches the map instead of laying it out again.
    ///
    /// A squarified layout is discontinuous in the shape it fills: 1280 beside
    /// 1299 moves a hundred leaves by up to three hundred units, so a window
    /// dragged a pixel at a time lands on a new layout on every frame. The grid
    /// holds the tree still across a run of pixels, so the map stretches by a
    /// fraction of a percent instead of jumping, and it still fills the plane.
    #[test]
    fn a_drag_of_a_pixel_stretches_the_map_instead_of_laying_it_out() {
        let tree = sample_tree();
        let shape = |w: f32| -> Vec<(String, [f32; 4])> {
            let frame = Size { w, h: 800.0 };
            laid_out(&tree, frame, OPEN)
                .iter()
                .map(|placed| {
                    (
                        placed.node.label.clone(),
                        // Normalized by the frame, so a stretch is no change.
                        [
                            placed.rect.min_x() / frame.w,
                            placed.rect.min_y() / frame.h,
                            placed.rect.width() / frame.w,
                            placed.rect.height() / frame.h,
                        ],
                    )
                })
                .collect()
        };
        // The map still covers the whole plane it is laid out for.
        for w in [1280.0, 1281.0, 1295.0, 1296.0, 1303.0] {
            let frame = region::crop(0.0, 0.0, w, 800.0);
            for placed in laid_out(&tree, Size { w, h: 800.0 }, OPEN) {
                assert!(
                    inside(placed.rect, frame),
                    "{:?} leaves the frame of {w}",
                    placed.rect
                );
            }
        }
        // A window that grows by a pixel keeps the layout it had, to within a
        // hundredth of the plane.
        let before = shape(1280.0);
        for w in [1281.0, 1290.0, 1295.0] {
            let after = shape(w);
            let worst = before
                .iter()
                .filter_map(|(label, a)| {
                    let b = after.iter().find(|(other, _)| other == label)?.1;
                    Some((0..4).map(|i| (a[i] - b[i]).abs()).fold(0.0, f32::max))
                })
                .fold(0.0, f32::max);
            assert!(
                worst < 0.01,
                "a window of {w} moved a tile by {worst} of the plane"
            );
        }
    }

    #[test]
    fn a_nonsense_window_still_answers_a_plane() {
        let frame = TreemapSurface::frame_for(Size {
            w: 0.0,
            h: f32::NAN,
        });
        assert!(frame.w >= 1.0 && frame.h >= 1.0);
    }

    #[test]
    fn a_treemap_takes_the_frame_its_window_names() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let before = surface.bounds(0).unwrap();
        assert_eq!(before, TreemapSurface::frame_for(DEFAULT_FRAME));
        assert!(surface.frame_window(Size {
            w: 1920.0,
            h: 1080.0
        }));
        let after = surface.bounds(0).unwrap();
        assert_eq!(
            after,
            TreemapSurface::frame_for(Size {
                w: 1920.0,
                h: 1080.0
            })
        );
        // The same window twice changes nothing, so the view reads no new
        // plane and repaints nothing.
        assert!(!surface.frame_window(Size {
            w: 1920.0,
            h: 1080.0
        }));
    }

    #[test]
    fn a_rendered_treemap_measures_the_frame_and_its_corner_is_the_paper() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let plane = surface.bounds(0).unwrap();
        let image = surface.render_whole(0, 1.0).unwrap();
        assert_eq!(image.width().raw(), plane.w as u32);
        assert_eq!(image.height().raw(), plane.h as u32);
        // The corner sits inside the outermost outline, which straddles the
        // frame edge, so the first pixel is paper and never a fill: the window
        // color has nowhere to land.
        let corner = &image.as_rgba()[..4];
        assert_eq!(corner, [PAPER.r, PAPER.g, PAPER.b, PAPER.a]);
    }

    #[test]
    fn a_fresh_window_paints_its_own_shape() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let win = Size {
            w: 900.0,
            h: 1600.0,
        };
        surface.frame_window(win);
        let plane = surface.bounds(0).unwrap();
        let image = surface
            .render(View::whole(0, plane.h / win.h))
            .expect("the paint of the new frame");
        assert_eq!(image.width().raw(), 900);
        assert_eq!(image.height().raw(), 1600);
    }

    #[test]
    fn a_region_paint_measures_the_region_it_was_asked_for() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let region = region::crop(100.0, 50.0, 200.0, 120.0);
        let image = surface.render(View::region(0, region, 0.5)).unwrap();
        assert_eq!(image.width().raw(), 100);
        assert_eq!(image.height().raw(), 60);
    }

    #[test]
    fn a_plane_out_of_range_is_an_error() {
        let surface = TreemapSurface::from_tree(sample_tree());
        assert!(matches!(surface.bounds(1), Err(SurfaceError::Plane(1))));
        assert!(matches!(
            surface.render_whole(3, 1.0),
            Err(SurfaceError::Plane(3))
        ));
        assert!(matches!(surface.display(1), Err(SurfaceError::Plane(1))));
    }

    #[test]
    fn the_display_list_is_the_layout_as_rects_and_one_outline_each() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let list = surface.display(0).expect("a list").expect("some");
        let frame = surface.bounds(0).expect("a frame");
        let tree = sample_tree();
        let placed = layout(&tree, frame.whole(), OPEN);
        // The paper, then one rect per tile: every placed node fills one.
        let rects = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::Rect { .. }))
            .count();
        assert_eq!(rects, placed.len() + 1);
        // One outline per placed rect, stroked and never filled, in the paper
        // color, at the width of its own level.
        let outlines: Vec<&Primitive> = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::Path { .. }))
            .collect();
        assert_eq!(outlines.len(), placed.len(), "one outline per rect");
        for (line, node) in outlines.iter().zip(&placed) {
            let Primitive::Path { fill, stroke, .. } = line else {
                unreachable!("the filter holds a path")
            };
            assert!(fill.is_none(), "an outline strokes and never fills");
            let stroke = stroke.as_ref().expect("an outline carries a stroke");
            assert_eq!(stroke.paint, Paint::Solid(PAPER));
            let want = match node.depth {
                0 => OUTLINE_TOP,
                1 => OUTLINE_MID,
                _ => OUTLINE_LEAF,
            };
            assert!(
                (stroke.style.width - f64::from(want)).abs() < 1e-9,
                "a rect at depth {} draws a line of {want}: {}",
                node.depth,
                stroke.style.width
            );
        }
        // A label is a glyph run and never a picture, so a map carries no raster
        // leaf at all.
        for primitive in list.iter() {
            assert!(
                matches!(
                    primitive,
                    Primitive::Rect { .. } | Primitive::Path { .. } | Primitive::Glyphs { .. }
                ),
                "a map draws rects, outlines and glyphs, not {primitive:?}"
            );
        }
        // A host with no fonts answers no face, and then the map is the same map
        // without its labels.
        if crate::svg::sans_serif_face().is_some() {
            assert!(
                list.iter()
                    .any(|primitive| matches!(primitive, Primitive::Glyphs { .. })),
                "a labelled map answers at least one glyph run"
            );
        }
    }

    /// Every label of a map names one face, so the display pass parses it once.
    ///
    /// A copy per label would copy the whole face per rectangle of the map, and
    /// the pass caches the outlines it resolved by the bytes of the face, so one
    /// shared `Arc` is what keeps a relaid map cheap.
    #[test]
    fn the_labels_of_a_map_share_one_face() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let list = surface.display(0).expect("a list").expect("some");
        let mut faces = list.iter().filter_map(|primitive| {
            if let Primitive::Glyphs { run, .. } = primitive {
                Some(std::sync::Arc::clone(&run.font))
            } else {
                None
            }
        });
        let Some(first) = faces.next() else {
            // A host with no fonts draws no label, so there is no face to share.
            return;
        };
        for face in faces {
            assert!(
                Arc::ptr_eq(&first, &face),
                "every label of a map names the same face"
            );
        }
    }

    #[test]
    fn a_label_run_advances_from_its_anchor() {
        let Some((font, face)) = crate::svg::sans_serif_face() else {
            // A host with no fonts draws no label, which is what `label_run`
            // answers there too.
            return;
        };
        let left = place_run("vv", &font, face, 11.0, Anchor::Left(100.0), 50.0).expect("a run");
        assert_eq!(left.len(), 2);
        assert!(left[1].x > left[0].x, "a glyph advances to its right");
        assert_eq!(left[0].x, 100.0, "a run that starts starts at its anchor");
        assert_eq!(left[0].y, 50.0, "the baseline is the one asked for");
        // A centered run takes its own real width, so it straddles the middle
        // however wide the glyphs are.
        let centered =
            place_run("vv", &font, face, 11.0, Anchor::Center(100.0), 50.0).expect("a run");
        let run = run_of("vv", &font, face).expect("a run");
        let width: f32 = run.iter().map(|&(_, advance)| advance * 11.0).sum();
        assert!(centered[0].x < 100.0, "the run starts left of its center");
        assert!(
            (centered[0].x - (100.0 - width / 2.0)).abs() < 1e-3,
            "the first glyph sits half a run left of the center"
        );
    }

    /// A header's pen starts at its band's pad and a caption centers on its
    /// rect's middle, and the list places its glyphs from the same anchor.
    ///
    /// The first frames of a launch paint the raster plane and the frame the
    /// list arrives paints the glyphs instead, so a placement the two painters
    /// derived apart showed as a jump: a header the list centered on the
    /// *estimate* of its width landed nine to twelve units right of the raster's
    /// own x. Both now read one placement per label (`label_at`), and this walks
    /// the list and the layout against the two anchors the map means.
    #[test]
    fn a_header_starts_at_its_band_and_a_caption_centers_on_its_rect() {
        let Some((font, face)) = crate::svg::sans_serif_face() else {
            // A host with no fonts draws no label, so there is no placement to
            // read: the map is its rectangles there.
            return;
        };
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        // What the map means by each label, in the order `primitives` walks the
        // layout: the label, whether it centers, the x its pen or its middle
        // names, and the baseline it sits on.
        let wanted: Vec<(&str, bool, f32, f32)> = placed
            .iter()
            .filter_map(|node| match node.ink {
                Ink::Group { band, font } => Some((
                    node.node.label.as_str(),
                    false,
                    band.min_x() + BAND_PAD,
                    band.min_y() + band.height() / 2.0 + font * 0.35,
                )),
                // The placement is the rect's and not `leaf_label`'s, so a
                // caption that stopped centering in its rect would fail here
                // even though both painters moved together.
                Ink::Leaf => leaf_label(node, OPEN).map(|(_, _, font)| {
                    let rect = node.rect;
                    (
                        node.node.label.as_str(),
                        true,
                        rect.min_x() + rect.width() / 2.0,
                        rect.min_y() + rect.height() / 2.0 + font * 0.35,
                    )
                }),
                Ink::Bare => None,
            })
            .collect();
        let list = primitives(&placed, DEFAULT_FRAME, OPEN);
        let runs: Vec<&Primitive> = list
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::Glyphs { .. }))
            .collect();
        assert_eq!(wanted.len(), runs.len(), "one run per labelled node");
        let mut headers = 0;
        let mut captions = 0;
        for (index, (label, caption, anchor, baseline)) in wanted.iter().enumerate() {
            let Primitive::Glyphs { run, .. } = runs[index] else {
                continue;
            };
            let first = run.glyphs.first().expect("a run carries a glyph");
            assert!(
                (first.y - baseline).abs() < 1e-3,
                "{label} sits on {baseline}, and the list sets it on {}",
                first.y
            );
            let placed_at = if *caption {
                captions += 1;
                // A caption is read by the middle of its advance width, which is
                // the point its anchor names.
                let advances = run_of(label, &font, face).expect("a measured run");
                let width: f32 = advances
                    .iter()
                    .map(|&(_, advance)| advance * run.size)
                    .sum();
                first.x + width / 2.0
            } else {
                headers += 1;
                first.x
            };
            assert!(
                (placed_at - anchor).abs() < 1e-3,
                "the list places {label} at {placed_at}, and the map places it at {anchor}"
            );
        }
        assert!(headers > 0, "the sample map carries a header");
        assert!(captions > 0, "the sample map carries a caption");
    }

    /// One measurement of a label serves every frame that lays it out.
    ///
    /// Resolving a run parses the face and walks its charmap, and a map fits
    /// five hundred labels into a frame, so a resize that measured them again
    /// paid a third of the list it rebuilt. The entry outlives the frame and the
    /// list: a relaid map draws its labels from what the first layout measured.
    #[test]
    fn a_label_is_measured_once() {
        let Some((font, face)) = crate::svg::sans_serif_face() else {
            // A host with no fonts measures no run, which is what every label of
            // its map answers too.
            return;
        };
        let first = run_of("VERSATILE", &font, face).expect("a face carries a title");
        let second = run_of("VERSATILE", &font, face).expect("the entry stays");
        assert!(Arc::ptr_eq(&first, &second), "the run is measured once");
        // An advance is a fraction of the label size, so the run the same label
        // takes at twice the size is twice as wide and lands twice as far from
        // its center.
        // A centered run is what pins the scaling: a left-started one would put
        // its first glyph on the anchor at every size, so only the same value
        // twice would be compared.
        let at_one =
            place_run("VERSATILE", &font, face, 1.0, Anchor::Center(0.0), 0.0).expect("a run");
        let at_two =
            place_run("VERSATILE", &font, face, 2.0, Anchor::Center(0.0), 0.0).expect("a run");
        assert_eq!(at_one.len(), at_two.len());
        for (one, two) in at_one.iter().zip(&at_two) {
            assert_eq!(one.id, two.id, "one measurement answers both sizes");
            assert!(
                (two.x - one.x * 2.0).abs() < 1e-3,
                "the run at twice the size lands twice as far out: {} and {}",
                one.x,
                two.x
            );
        }
    }

    #[test]
    fn one_list_serves_every_zoom_of_a_frame() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let first = surface.display(0).expect("a list").expect("some");
        let again = surface.display(0).expect("a list").expect("some");
        assert!(
            Arc::ptr_eq(&first, &again),
            "the frame's list is built once"
        );
        // A window of another shape is another frame, so it rebuilds.
        assert!(surface.frame_window(Size { w: 640.0, h: 480.0 }));
        let resized = surface.display(0).expect("a list").expect("some");
        assert!(!Arc::ptr_eq(&first, &resized));
    }

    #[test]
    fn the_thumbnail_scale_paints_a_smaller_plane() {
        let surface = TreemapSurface::from_tree(sample_tree());
        let image = surface.render_whole(0, 0.4).unwrap();
        assert_eq!(image.width().raw(), (DEFAULT_FRAME.w * 0.4) as u32);
    }

    /// The pixel at (`x`, `y`) of a painted plane.
    fn pixel(image: &DecodedImage, x: u32, y: u32) -> [u8; 3] {
        let at = ((y * image.width().raw() + x) * 4) as usize;
        let data = image.as_rgba();
        [data[at], data[at + 1], data[at + 2]]
    }

    /// How many pixels of `image` carry `color`.
    fn count_of(image: &DecodedImage, color: Color) -> usize {
        image
            .as_rgba()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] == color.r && px[1] == color.g && px[2] == color.b)
            .count()
    }

    /// The plane carries the paper under its lines, the fills of its tiles, and
    /// the ink of its labels.
    ///
    /// A document and a rasterizer stood here: the map writes its three passes
    /// into a pixmap, so a level of the alternative zoom costs a megabyte and no
    /// XML tree.
    #[test]
    fn the_painted_plane_carries_the_paper_the_tiles_and_the_ink() {
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        let image = painted(&placed, DEFAULT_FRAME.whole(), 1.0, OPEN).expect("a plane");
        assert_eq!(
            (image.width().raw(), image.height().raw()),
            (DEFAULT_FRAME.w as u32, DEFAULT_FRAME.h as u32)
        );
        // Every rect's boundary is a paper line, and a map of this many tiles
        // draws thousands of them.
        assert!(
            count_of(&image, PAPER) > 10_000,
            "the map paints its lines: {}",
            count_of(&image, PAPER)
        );
        // A label is ink, and the sample map carries hundreds of them. The
        // sandbox resolves no system font, so a host with no face draws no label
        // and its ink is read only where one resolves.
        if crate::svg::sans_serif_face().is_some() {
            assert!(
                count_of(&image, INK) > 2_000,
                "the map paints its labels: {}",
                count_of(&image, INK)
            );
        }
        // A tile's own corner carries its fill: its outline straddles it and its
        // caption centers on it, so two units in is the tile and nothing else.
        // The tile is one of the map's own captions-less ones, so no glyph can
        // land on the pixel being read.
        let leaf = placed
            .iter()
            .filter(|placed| {
                matches!(placed.ink, Ink::Leaf)
                    && placed.rect.width() > 6.0
                    && placed.rect.height() > 6.0
                    && leaf_label(placed, OPEN).is_none()
            })
            .max_by(|a, b| {
                (a.rect.width() * a.rect.height()).total_cmp(&(b.rect.width() * b.rect.height()))
            })
            .expect("a map of this many tiles carries one too small for a caption");
        let (x, y) = (
            (leaf.rect.min_x() + 2.0) as u32,
            (leaf.rect.min_y() + 2.0) as u32,
        );
        assert_eq!(
            pixel(&image, x, y),
            [leaf.fill.r, leaf.fill.g, leaf.fill.b],
            "a tile's own corner is its fill"
        );
    }

    /// A patch paints the rect it is asked for, and paints it exactly the way
    /// the whole plane paints that same rect.
    ///
    /// The layout is the region's anchor, so a window that shows a corner of the
    /// map pays for that corner and never for the plane it lies on.
    #[test]
    fn a_patch_paints_the_region_it_is_asked_for() {
        let tree = sample_tree();
        let placed = layout(&tree, frame(), OPEN);
        let whole = painted(&placed, DEFAULT_FRAME.whole(), 2.0, OPEN).expect("a plane");
        let wanted = region::crop(100.0, 80.0, 200.0, 120.0);
        let patch = painted(&placed, wanted, 2.0, OPEN).expect("a patch");
        assert_eq!(
            (patch.width().raw(), patch.height().raw()),
            (400, 240),
            "the patch covers the rect it was asked for, at the scale it names"
        );
        // The box's own corner in the whole plane: 100 and 80 frame units at two
        // pixels a unit.
        let (left, top) = (200, 160);
        let mut worst = 0u8;
        let mut differing = 0usize;
        for row in 0..240u32 {
            for column in 0..400u32 {
                let theirs = pixel(&whole, left + column, top + row);
                let ours = pixel(&patch, column, row);
                let mut differs = false;
                for channel in 0..3 {
                    let gap = theirs[channel].abs_diff(ours[channel]);
                    worst = worst.max(gap);
                    differs |= gap > 0;
                }
                differing += usize::from(differs);
            }
        }
        // Two paints of one box can only part where a rasterizer rounds a
        // coordinate differently: the boxes are 96,000 pixels and a level's
        // edges land on a fraction of one, so a handful of them may differ by a
        // shade and none by a color.
        assert!(worst <= 16, "the patch and the plane differ by {worst}");
        assert!(
            differing * 1_000 <= 400 * 240,
            "{differing} pixels of {} differ",
            400 * 240
        );
    }

    /// One outline serves every label and every size that names its glyph.
    ///
    /// Resolving one walks the face's glyph table, and a map draws four thousand
    /// glyphs of some hundred letters, so the outline is kept at one em and the
    /// paint scales it.
    #[test]
    fn a_glyph_outline_is_resolved_once() {
        let Some(advances) = label_run_of("VERSATILE") else {
            // A host with no fonts resolves no face, and then it outlines no
            // glyph either.
            return;
        };
        let id = advances[0].0;
        let first = glyph_path(id).expect("the face carries its own letter");
        let again = glyph_path(id).expect("the entry stays");
        assert!(Arc::ptr_eq(&first, &again), "the outline is resolved once");
        // The entry is the glyph at one em, so a caption and a header share it.
        let bounds = first.bounds();
        assert!(
            (0.1..=1.0).contains(&bounds.width()),
            "the outline is one em wide: {bounds:?}"
        );
    }

    #[test]
    fn the_shade_of_a_label_never_moves() {
        let tree = sample_tree();
        let first = layout(&tree, frame(), OPEN);
        let second = layout(&tree, frame(), OPEN);
        let colors: Vec<Color> = first.iter().map(|p| p.fill).collect();
        assert_eq!(colors, second.iter().map(|p| p.fill).collect::<Vec<_>>());
    }

    proptest! {
        // No seed file: a saved case becomes a plain `#[test]` beside these
        // strategies, so the suite reads its regressions in one place.
        #![proptest_config(ProptestConfig {
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Every squarified rect stays inside the frame, no two share a pixel,
        /// and the rects never take more area than the frame holds.
        #[test]
        fn squarify_keeps_the_rects_inside_and_apart(
            weights in prop::collection::vec(0.01_f32..100.0, 1..40),
            width in 20.0_f32..800.0,
            height in 20.0_f32..800.0,
        ) {
            let outer = region::crop(0.0, 0.0, width, height);
            let rects = squarify(&weights, outer);
            let mut sum = 0.0;
            for (i, a) in rects.iter().enumerate() {
                prop_assert!(a.width() >= 0.0 && a.height() >= 0.0);
                prop_assert!(inside(*a, outer));
                sum += a.width() * a.height();
                for b in &rects[i + 1..] {
                    prop_assert!(!overlaps(*a, *b));
                }
            }
            prop_assert!(sum <= width * height * 1.001);
            prop_assert!(sum >= width * height * 0.999);
        }
    }
}
