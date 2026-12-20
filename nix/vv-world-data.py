#!/usr/bin/env python3
"""Pack Natural Earth 1:110m land, borders and country labels for vv.

Coordinates are quantized to thousandths of a degree and delta-coded with
zigzag varints. The output is a tiny deterministic blob the viewer maps into
Web Mercator when it loads.
"""

import json
import struct
import sys


MAGIC = b"VVWORLD1"


def varint(out, value):
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def zigzag(value):
    return (value << 1) ^ (value >> 63)


def swarint(out, value):
    varint(out, zigzag(value))


def milli(value):
    return int(round(float(value) * 1000.0))


def feature_lines(geometry):
    if not geometry:
        return []
    kind = geometry["type"]
    coordinates = geometry["coordinates"]
    if kind == "Polygon":
        return list(coordinates)
    if kind == "MultiPolygon":
        return [ring for polygon in coordinates for ring in polygon]
    if kind == "LineString":
        return [coordinates]
    if kind == "MultiLineString":
        return list(coordinates)
    return []


def write_path(out, points, closed):
    packed = []
    for point in points:
        if point is None:
            continue
        x, y = milli(point[0]), milli(point[1])
        packed.append((x, y))
    if closed and len(packed) > 1 and packed[0] == packed[-1]:
        packed.pop()
    if (closed and len(packed) < 3) or (not closed and len(packed) < 2):
        return False
    varint(out, len(packed))
    px = py = 0
    for x, y in packed:
        swarint(out, x - px)
        swarint(out, y - py)
        px, py = x, y
    return True


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv):
    if len(argv) != 5:
        raise SystemExit(
            "usage: vv-world-data.py LAND BORDERS COUNTRIES OUTPUT"
        )
    land_path, border_path, country_path, output_path = argv[1:]
    land = []
    for feature in load(land_path)["features"]:
        for ring in feature_lines(feature.get("geometry")):
            land.append((ring, True))
    borders = []
    for feature in load(border_path)["features"]:
        for line in feature_lines(feature.get("geometry")):
            borders.append((line, False))
    countries = []
    for feature in load(country_path)["features"]:
        props = feature.get("properties") or {}
        name = props.get("NAME") or props.get("ADMIN")
        lon = props.get("LABEL_X")
        lat = props.get("LABEL_Y")
        if not name or lon is None or lat is None:
            continue
        countries.append(
            (
                str(name),
                milli(lon),
                milli(lat),
                max(0, int(round(float(props.get("MIN_LABEL", 0)) * 10))),
                max(0, int(round(float(props.get("MAX_LABEL", 8)) * 10))),
                max(0, int(round(float(props.get("LABELRANK", 5))))),
            )
        )

    encoded_land = bytearray()
    land_count = 0
    for ring, closed in land:
        section = bytearray()
        if write_path(section, ring, closed):
            encoded_land.extend(section)
            land_count += 1
    encoded_borders = bytearray()
    border_count = 0
    for line, closed in borders:
        section = bytearray()
        if write_path(section, line, closed):
            encoded_borders.extend(section)
            border_count += 1

    out = bytearray(MAGIC)
    out.extend(struct.pack("<III", land_count, border_count, len(countries)))
    out.extend(encoded_land)
    out.extend(encoded_borders)
    for name, lon, lat, min_zoom, max_label, rank in countries:
        raw = name.encode("utf-8")
        varint(out, len(raw))
        out.extend(raw)
        swarint(out, lon)
        swarint(out, lat)
        varint(out, min_zoom)
        varint(out, max_label)
        varint(out, rank)
    with open(output_path, "wb") as handle:
        handle.write(out)
    print(
        f"land={land_count} borders={border_count} countries={len(countries)} "
        f"bytes={len(out)}"
    )


if __name__ == "__main__":
    main(sys.argv)
