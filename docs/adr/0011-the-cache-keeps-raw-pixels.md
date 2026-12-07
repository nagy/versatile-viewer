# The thumbnail cache keeps raw pixels and nothing else

Status: accepted. Implemented on the tree that carries this record.

## Context

ADR 0005 moved the cache into `vv-cache` with two payload kinds per source: a
256 px preview and a 128 px sidecar. The preview was a lossy JPEG XL codestream
(`jixel` encode, `jxl-oxide` decode) because a codestream costs tens of
kilobytes where raw RGBA8 costs a megabyte. The sidecar was raw, because a grid
of a thousand cells reads the small entry a thousand times and a decode per read
dominated the launch.

That split spent CPU to save disk. A codestream costs about 15 ms per read, so a
warm directory of five hundred files paid roughly a second of decode, spread
over the pool, for a window that draws most cells at 50 to 100 px. The bytes a
warm launch actually wants are in the page cache, and a read of them is a memcpy:
measured on this tree, 500 entries of 393 MB read in 15 ms over 8 threads.

## Decision

Both payload kinds are raw. An entry carries RGB8 when no pixel is transparent
and RGBA8 when one is, so a read is the file read and nothing else, and a warm
cell's cost no longer depends on a decoder or on a quality knob. `Codec` keeps
the two variants and `FORMAT` moves to 5, which rejects every entry the previous
build wrote; the first launch on the new build is cold.

The preview drops from 512 px to 256 px, because raw pixels cost their size on
disk: an entry is 128 to 256 KiB instead of tens of kilobytes. A directory of
five hundred files holds about 80 MiB of entries rather than 400 MiB, which fits
the unchanged 256 MB write budget per run. A grid cell stays sharp up to a 256 px
draw, and the image view's stand-in while a decode catches up is softer than the
codestream was.

`jixel` and `jxl-oxide` leave the `vv-cache` manifest. `jxl-oxide` stays in
`vv-source`, which still decodes a JPEG XL file, and `rgba_from_samples` stays in
`vv-pixels` for that decode.

## Consequences

A warm launch is bounded by bytes read instead of by decodes: a directory of five
hundred files reads about 24 MiB of sidecars where it once decoded five hundred
codestreams.

Disk and page cache carry what the CPU no longer does. A directory of
transparent PNGs is the worst case, at four bytes a pixel per entry.

`Cache::store` is the only way in and `Cache::store_raw` is gone, because the
cache no longer has a kind to choose. A warm cell and a cold one hold identical
bytes, so a test that compares two painters compares exact pixels.

The cache crate names no decoder, so a change to the entry format compiles the
pixel and dimension layers alone.

The 512 px entries the previous build wrote under its own key are unreachable
from this one and nothing evicts them, the same as any entry whose source went
away: the directory is the user's to clear.

## Alternatives

**Keep the codestream for the preview.** That is what the tree had. It buys tens
of megabytes of disk per directory at about 15 ms per read, and the read is the
thing a warm launch is made of.

**Raw at the drawn size only.** A cell would decode the source again whenever the
window drew it bigger, so a zoomed grid re-reads every file in it. The two fixed
sizes keep a warm cell warm at either zoom.

**Drop the preview entirely and keep the 128 px sidecar.** A quarter of the disk
of this record, and the image view's stand-in and any cell drawn past 128 px read
an upscaled thumbnail instead of the picture.
