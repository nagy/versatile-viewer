# The display list's budget, measured

Status: measurement, 2026-11-27; updated 2026-12-19 when vello began growing
its bump buffers. The constants it sets live in
`crates/vv-gpu/src/display.rs`.

## The question

`Work` counts the lines a frame asks `vello` to flatten, and that count decides
whether one path is clipped to the band (`PRIMITIVE_BUDGET`). `vello` sizes its
own buffers with Wang's formula and this pass counts with the same formula, so
the estimate has to be an upper bound. How far does it run past what the
flattener actually writes?

## The method

The flatten shader counts its own output into `BumpAllocators::lines`, and
`Renderer::render_to_texture_async` hands that number back when vello is built
with its `debug_layers` feature. A scratch crate beside this tree
(`~/agent/vello-gpu-bench`, `cargo run --release --bin overcount -- [shapes|deep]`
in this repo's devshell, where the driver is lavapipe) renders one path of
curves into an 800 by 600 target at a set of scales and prints the count beside
this pass's estimate for the same geometry, mirroring `Work` and `count_path`
line for line. Its output is beside it in `report-2026-11-27-overcount.txt`.

The crate stays out of the tree: it is a measurement of an engine, and it is
not a dependency of the build.

## What it found

**The floor was too low.** With `LINES_PER_CURVE` at the five that
`vello_encoding` floors its own count with, a wave of eight units at a quarter
of the fit scale answered 100,001 lines where the renderer wrote 119,003: 0.84
of the truth, an under-report, which a budget must never make. The real count
stops falling as a curve shrinks, because a curve is a few Euler-spiral pieces
and each piece draws at least one line, and six lines a curve is where this
sweep bottoms out. The floor is eight.

**The over-count grows with the zoom.** A ratio above one is an estimate that
is safe and loose, and the loosesness is not a constant:

| shape (20,000 cubics unless noted) | 0.125× | 0.25× | 1× | 8× | 64× | 512× | 1024× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wave, 60 units | 1.16 | 1.63 | 2.16 | 3.02 | 3.63 | – | – |
| wave, 8 units | 3.90 | 1.34 | 1.64 | 1.74 | 1.97 | – | – |
| wave, 2 units | 7.44 | 3.86 | 2.60 | 1.49 | 1.62 | 1.87 | 1.84 |
| wave, 0.05 units | 7.44 | 7.44 | 7.27 | 3.77 | 2.88 | 2.99 | 3.12 |
| quarter circle, 4,000 | 1.29 | 1.59 | 1.70 | 1.65 | 1.72 | 1.75 | 1.77 |
| nearly straight, page long, 2,000 | 7.12 | 7.68 | 8.30 | 8.07 | 9.91 | 10.96 | 10.75 |
| wave, 60 units, deep zoom, 200 | – | – | – | – | 3.65 | 4.12 | 4.16 |

The deep-zoom row goes on to 4.53 at 32,768×. The smallest over-count anywhere
in the sweep is 1.16, at an eighth of the fit scale, and the largest is 11.4 for
a nearly straight curve whose floor dominates.

**Why.** `flatten.wgsl` fits each cubic to Euler spirals and then subdivides one
piece at most a hundred times (`clamp(ceil(…), 1.0, 100.0)`, "this may give
slightly incorrect rendering but avoids hangs"), and it approximates a curve by
smooth pieces rather than by a polyline, so its count sits nearer the optimal
integral than Wang's worst-case bound. Wang's keeps growing as the square root
of the scale where the flattener saturates, which is why the ratio climbs with
the zoom.

## Glyphs

A glyph run carries no geometry — the ids, their positions and the face's bytes
— so the pass cannot measure its ink from the list the way it measures a path.
It used to charge a fabricated bound instead: every glyph stood for 40 curves at
the floor of eight lines, 320 lines a glyph whatever the glyph and whatever its
size, and a six-letter label of a treemap 1,920 lines.

The count now reads what each glyph's outline is made of — its curves and its
straight segments — from the face itself, which is the outline `vello` resolves,
and measures the curves with the same Wang's formula and the same floor (see
`Faces` in `crates/vv-gpu/src/display.rs`). A straight segment needs no
flattening and is charged the one line it draws, at any zoom: half the capitals
of a monospace face are drawn entirely of them, and folding those into the floor
under-reported a glyph the flattener writes eleven lines of by a third, which is
the one direction a budget must never miss in.

The face the devshell resolves carries 9.67 curves a glyph for six uppercase
letters and digits, and the renderer writes this for that run:

| size (px) | curves | estimate | real | ratio |
| --- | ---: | ---: | ---: | ---: |
| 4 | 58 | 464 | 100 | 4.64 |
| 6.5 | 58 | 464 | 100 | 4.64 |
| 11 | 58 | 464 | 108 | 4.30 |
| 18 | 58 | 477 | 122 | 3.91 |
| 24 | 58 | 550 | 131 | 4.20 |

The over-count sits inside the band the path sweep found, and the old bound was
nineteen times the truth. `cargo run --release --bin glyphs -- <font path>` in
the bench crate beside this tree prints it again
(`report-2026-11-29-glyphs.txt` there, run on DejaVu Sans).

What it buys is a treemap that labels every tile wide enough for its run at the
zoom it is read at. The sample map of a 1600 by 1000 window carries 681 runs and
asks 339,755 lines, where the fabricated bound charged 1,920 lines a run and so
1,307,520 for those runs alone: with a slightly older label sizing the same
window measured 1,574,375 against the 1,572,864 budget, and the band was refused
and fell back to the plane raster. A window of 1900 by 2000 carries 980 runs and
asks 479,632 lines, against 1,881,600 by the bound.

## What the numbers set

- `LINES_PER_CURVE` is 8, not `vello_encoding`'s 5, so the count never answers
  less than the renderer writes: the floor of a budget over-reports or it is not
  a floor.
- A glyph run is counted from the face's outlines and not from a bound, so the
  floor above is the only assumption it rests on: the sweep measured path
  curves, and a glyph curve flattens like one. A glyph's straight segments are
  counted as the lines they are, the way a path's are, because they are the one
  case where a fixed floor would answer less than the renderer writes.
- `PRIMITIVE_BUDGET` is three quarters of the real `1 << 21` lines buffer: a
  primitive past a whole band alone is one no band holding it can paint, so
  clipping it bounds the work and the memory a deep frame asks for, and a
  primitive under the budget costs no 20 to 45 ms walk of the frame thread. A
  page of twenty thousand curves at eight times its fit is 1.47 M estimated
  lines against the 1.57 M budget, and vello paints it whole at 490,000 real
  ones.
- A frame whose total work crosses the defaults is no longer refused: the Nix
  build patches `vello` and `vello_encoding` to read the bump counters and retry
  with grown buffers up to the device binding limit. The old `LINE_BUDGET`
  refusal was three quarters of the default line buffer; it is gone.

## Where the estimate stays loose

A deep zoom of a wavy path over-reports about 4.5 times, and a shallow one of
nearly straight curves about ten times, so single primitives are clipped earlier
than vello's actual line count would require. Following the flattener there
would need the Euler-spiral fit error of each curve, which this walk does not
compute; the clip and the device-limit fallback are what keep the picture on
screen while the count is loose, and the GPU tests pin both buffer growth and
fallback at the device binding limit.

## After a vello upgrade

Re-run the sweep before trusting these numbers: check whether
`render_to_texture_async` still answers the allocator, whether
`vello_encoding::BufferSizes::new` still fixes `lines` at `1 << 21`, whether
`flatten.wgsl` still caps a piece at a hundred lines, and whether the flattener
still fits Euler spirals. The buffer-growth patch lives in `nix/patches/` and
applies to `vello` and `vello_encoding` 0.12.1; re-check or reapply it on a
version bump.
