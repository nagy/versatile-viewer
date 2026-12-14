# versatile-viewer

The vocabulary of the viewer's sources, frames and painted picture.

## Language

**Display list**:
The resolution-independent primitives a source answers for one plane or box instead of a raster.
_Avoid_: Scene, vector list

**Display pass**:
The viewer's path from a **display list** to the picture on screen, including the fallback shown when a frame cannot be painted from the list.
_Avoid_: Scene pass, ListPass
