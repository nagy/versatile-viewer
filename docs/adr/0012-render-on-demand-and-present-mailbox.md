# Render on demand and present mailbox

Status: accepted. Implemented on the tree that carries this record; amends the
present-mode default and frame loop of ADR 0002.

## Context

The viewer drew a frame continuously and relied on `Fifo` to pace the loop to
the monitor refresh. A pointer move reached the next frame, then waited behind
the queued image, so the `v` region selection visibly trailed the cursor by
about one frame. The same lag applied to every pointer-driven gesture. Setting
`VV_PRESENT=mailbox` removed it immediately: the border followed the pointer
with no selection animation involved.

`Mailbox` alone is not enough as a default. Without a blocking present mode the
continuous loop spins as fast as the device allows on a still picture, burning
CPU and GPU while nothing changes. A hidden or unfocused window has nothing to
draw at all.

## Decision

The default present mode is `Mailbox` when the surface offers it, with `Fifo`
as the fallback every Vulkan surface offers. `VV_PRESENT` still names any mode
explicitly. `Immediate` stays opt-in because it tears.

The frame loop is event-driven. The host waits with `ControlFlow::WaitUntil` for
a timer or indefinitely for input and user events; it asks for a frame on input,
on an MCP push, on a worker wake, and at the timer deadlines the viewer names.
A static window schedules no frames and pays no present.

Workers call one shared `vv_core::wake::Wake` after sending an answer. The host
installs the callback on the viewer with `Viewer::set_wake`, and it sends one
user event through the winit event loop proxy. The same handle reaches the
image loader, region and display-list workers, grid decodes, map tiles, the map
scene worker, display passes and pushed pictures.

`Viewer` answers three questions the host schedules from:

- `needs_pointer_moves` and `needs_travel` decide whether a free cursor move or
  a raw device delta can change the picture. A hover over a still window asks
  for no frame.
- `needs_continuous` reports a running ease, a held-key ramp, a repeat, a blur
  crossfade, a map glide or a pending pointer restore.
- `next_deadline` reports the crop debounce, the prefetch give-up, the opening
  wait and the immediate follow-up a resize frame asks for, the waits no worker
  will answer.

A resize frame's plane repaint and display-list encode wait for the settled
window size, so that frame schedules one immediate follow-up. A non-fatal
swapchain acquire error schedules a short retry so a reconfigured surface does
not sleep with an unpresented input frame.

A continuous animation under `Mailbox` is paced by a timer at the monitor's
refresh rate. Under `Fifo` the loop keeps the native blocking pace instead, so
a fallback surface does not miss a refresh to a timer phase. A frame after an
idle gap starts a fresh clock, so a newly pressed key eases from the picture on
screen instead of jumping by the idle seconds. A hidden or obscured window polls
its X map state every 50 ms and paints nothing until it is shown again.

## Consequences

An idle window paints zero frames. A pointer selection, pan, zoom or map drag
updates at the next presented frame with no queued frame ahead of it. A running
animation still paints at the display refresh rate, and `Immediate` remains
unpaced by choice.

Every asynchronous producer that can change the picture must wake the host
after sending its answer; a producer that forgets it would leave its result
unpainted until the next input event. Tests that drive `Viewer::render` without
an event loop leave the callback unset, and `Wake::wake` is then a no-op.

## Alternatives

**Switch between `Mailbox` and `Fifo` on focus or pointer presence.** Presence
is not activity: a parked mouse inside a focused window would still spin, a
keyboard input with the pointer outside would still lag, and reconfiguring the
swapchain on every transition can hitch. An input burst timeout is still a
heuristic where the viewer already knows exactly when it needs a frame.

**Event-driven rendering alone.** It removes idle redraws but keeps `Fifo`'s
queued-frame latency, so the selection still trails the cursor.

**`Immediate` by default.** Lowest latency, but tears the picture during every
pan and zoom and runs uncapped unless the host also schedules it.
