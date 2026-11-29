# A source states its own zoom

Status: accepted. Implemented on the tree that carries this record.

## Context

`ZoomMode` names how the *window* frames a plane: fit down, fit all, fit width,
fit height, fill, or a free factor. Every one of those is a number of output
pixels per surface unit, so it means the same thing on a photograph, a PDF page
and a treemap, and the fit and the wheel own it alone.

That is the whole story for a picture and not for a map. A treemap's rectangles
are laid out for the window, and what a reader zooms *into* there is not more
pixels: it is the text. A label takes the largest size its own rect leaves room
for, under a cap per depth, and a group keeps a band at the top of its rect for
the header it carries. Enlarging the labels therefore enlarges the bands, a band
takes its room from the group's children, and the tiles below lay themselves out
again in what is left. A treemap's zoom rearranges the picture rather than
magnifying it, and no factor of pixels per unit says that.

The question this record answers is who owns that second scale, and how a viewer
that knows nothing about maps can still offer it.

## Decision

**A source states the range of its own zoom, and reads the level the view hands
over.** `Surface::alt_zoom` answers `Some(AltZoom { min, max })` or `None`, and
`Surface::set_alt_zoom(level) -> bool` takes a level and says whether the picture
changed. The level is a multiplier on the source's own reading of scale, and 1.0
is the picture the source paints with no alternative zoom, so a level means the
same thing at any window size. The defaults are `None` and `false`, so `Ctrl-+`
does nothing on a picture and no backend that has no such reading writes a line
of code for it.

**Two keys and the wheel move it, where a source states one.** `Ctrl-+` and
`Ctrl--` ramp the level through the same held-key machinery as `+` and `-`, with a
rate of its own (`ALT_ZOOM_RATE`), because a map that laid itself out at the speed
a picture zooms read as a stutter. The rate takes no Shift multiplier: `+` sits on
Shift and `=` on most layouts, so a shifted ramp would run one direction twice as
fast as the other and land on the picture's own speed, which is the speed this
constant exists to stay under. `Ctrl` with the wheel names one notch
(`ALT_ZOOM_STEP`) instead, and the level on screen eases to the one that notch
names over the same frame constant as the picture's own scale (`EASE_TIME`): the
notch writes `ViewState::alt_zoom_target` and `ViewState::ease_alt_zoom` walks
`alt_zoom` to it, so a scroll glides the map through the levels between instead
of landing the whole rearrangement in one frame. A notch that landed outright was
the one place this zoom stepped where a picture's never does.

A step that travels nowhere is not a refusal. The ease names the level the source
paints already on a frame with an `alpha` of zero — a window off screen renders
one with a `dt` of zero — and a source answers `false` for a level it holds; read
as the refusal a broken source gives, that answer dropped the target and left the
map on a level nobody asked for. Only a step the source refused outright drops
the aim now.

The diversion happens only where `ViewState::states_alt_zoom` is true. On a
source that answers `None`, `Ctrl` with the zoom keys and `Ctrl` with the wheel
keep meaning the picture's own zoom, which is what they meant before this record:
`Ctrl` and the wheel is how a reader zooms a document, and a gesture that went
silent because the source had no text reading would read as a broken key. The
plain keys, the plain wheel, `Ctrl+j`/`Ctrl+k` and the `Shift+f`/right-button
drag always keep the picture's own zoom.

**The level is view state, and the source answers whether it landed.** A level is
a number the view holds (`ViewState::alt_zoom`) and hands over, not a knob the
source keeps alone: it goes back to 1.0 on every open, since a level measured for
one map says nothing about the next picture, and it is clamped into the range the
source states so a caller may measure it from anything. A wheel notch aims at a
second number (`ViewState::alt_zoom_target`), because a notch is a target and not
a level: the frames between it and the level on screen are the levels the map
walks through. The step itself is `region::eased`, the law the picture's scale
takes, so one wheel notch glides both halves of the same gesture alike. A held key
hands its level over outright and writes the target beside it, so a hold leaves
no ease behind the key, and a level that lands is a level the target already
names.

The view marks the plane stale when the answer is `true`, which is what a plane
that *moved* does (see `ViewState::frame_window`). The plane itself does not
move: a treemap answers the same `bounds` at every level, so `frame_window` stays
`false` and the header is never read twice. The flag is the same one the frame
loop already reads, so the settled frame asks for the picture of the level it
holds and the paint on screen keeps drawing until that answer lands. It retires
nothing: the paint generation stays where it is, so an answer already in flight
still draws when it arrives.

**The list carries the level it was asked for.** `CropMsg::Scene` gains `alt`,
and `drain_crops` lands an answer when it names the plane and the box the view
holds, whatever level it was built at, and then asks again when that level is not
the one on screen.

Landing it is the point. A held key moves the level on every frame, and the first
shape of this check refused the answer of a level the view had left — with the
paint generation reset alongside it, which retired the answer while it was in
flight. The map then stood still for the whole hold and jumped once on the
release, which is the one thing a continuous zoom cannot do. So the picture of an
older level draws while it is the best the view has, and the ask that follows it
brings the map to the level the key holds: a hold shows the map laying itself out
again at the pace the source can, and a wheel notch shows the same glide over the
frames between the level it held and the one it named.

**The treemap's alternative zoom is the ceiling on its label sizes.**
`TEXT_RANGE` is 0.5 to 4.0, and the scale multiplies `cap_for` and `leaf_label`'s
cap. That makes the level an argument of `layout` rather than a setting of the
paint: a group's band measures its own header, so a higher level hands the
children a taller band to work around. At 4.0 a sector's header reaches
eighty-eight units and its band a third of its rect; at 0.5 it reaches eleven and
its band a twenty-fifth, so the tiles below it take nearly all of the group.

The scale is a ceiling and not a floor. `FONT_MIN` is the size a word needs to
read at all, so it stays where it is at every level: scaling it as well dropped
every caption of a small tile past 2.0 — the whole sample map carried no tile
text at 3.0, only its thirty-six headers — which is the opposite of growing the
text. What a level does to a caption is bounded by the caption's own rect: a tile
with room takes a larger word, a tile whose width decides keeps the size its rect
gives it, and the sample map keeps 633 of its 758 captions at 4.0, thinning only
where the bands took the room. So the useful part of the range is where the
ceiling binds — the headers and the roomy tiles — and a reader who wants more
words goes the other way.

## Why the state lives in the source, and the level in the view

The alternative was to pass the level through the requests: `View`, `display`,
`display_box` and `render_whole` would each gain a number. That is the purer
shape, and it costs a field in the one request struct every backend already
takes plus a new argument in three methods every backend implements, for a
feature one backend uses.

It also loses the answer a caller needs. A source that lays itself out again is
the source that knows whether a level changed anything, and a request-shape API
has nowhere to say so: the view would repaint on every frame of a hold whether or
not the picture differed, and a level that landed on a stop would cost the same
as one that moved. `set_alt_zoom -> bool` is that answer, and it is the shape
`frame_window -> bool` already has on this trait.

The level itself stays in the view because the view owns the inputs: the ramps,
the wheel and the reset on an open are all its state, and a source that held the
level would have to be told to reset by a caller that already knows when a
picture opens.

## Consequences

- Every source but a treemap answers `None`, so `Ctrl-+` and `Ctrl--` do nothing
  on a picture, an SVG, a PDF page or a book. A book's list is a page's, and its
  pages state no scale of their own.
- `AltZoom::clamp` answers 1.0 for a level that is not a number, because there is
  no stop to land on, and it orders the two stops before clamping: they are public
  fields, and `f32::clamp` panics on a range that runs backwards. A finite level
  outside the range lands on the near stop.
- A source holds 1.0 until a view hands over another level, which is what lets
  the view reset its own number on an open without asking the source. A level must
  leave `bounds` and `frame_window` alone: the picture of another level is a
  picture of the same plane, so the view marks the plane stale and asks for the
  picture again rather than measuring a plane it never fits.
- The comparison of a level is exact (`same_level`, `same_scale`), because a
  level keys a paint: a tolerance would land the list of a level the view has
  already left.
- The treemap's paint and list caches are keyed by the frame *and* the level, so
  a step re-lays out once and a repeated level costs nothing.
- A continuous hold redraws as answers arrive, each one a level or two behind the
  key, and lands the exact level on the frame the hold ends. The worker's rate is
  the limit, so a slow layout shows fewer, coarser steps than a fast one — the
  same shape a window drag has, where the map follows at the pace it can be laid
  out again.
- The `debug!` "display list" event carries `alt`, so a report that asks why a
  list was rebuilt reads the level beside the milliseconds.

## Testing

`treemap` pins that a higher level doubles a group's header and its band and
takes that room from the tiles below; that a caption grows only into the room its
rect leaves, so a roomy tile doubles while a tile its own width decides keeps its
size at the top of the range; that the map at that top still labels three
quarters of the tiles it labels at rest, which is the regression the fixed floor
exists for; and that a level the map does not paint yet answers a fresh list while
the level it paints costs no rebuild and a level past the stop lands on it.
`vv-view` pins that a level lands on the source and marks the plane stale, that it
clamps into the stated range (and that a swapped pair of stops answers rather than
panicking) and that a source with no range of its own answers `false` and leaves
`Ctrl` to the picture; that a fresh open returns the level to 1.0; that an answer
of a level the view has left still draws and asks again, which fails on the code
that retired it; and that the alt ramps move from their own keys and never from
the picture's. A GPU paint opens
the map's list at 1.0 and at 3.0: the headers grow, the captions stay, and both
frames paint through the pass.
