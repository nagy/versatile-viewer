//! Minimal Mapbox Vector Tile (MVT) protobuf decoding.
//!
//! Only the fields a renderer needs are read: layers, features, tags, values
//! and geometry commands. No protobuf compiler, build script or C library sits
//! behind this module.
//!
//! Coordinates stay in tile units (usually 0..=4096) and in `f32`; the map view
//! turns them into world units with the layer extent.

use derive_more::{Display, Error};

/// Why a vector tile did not decode.
#[derive(Debug, Display, Error)]
pub enum MvtError {
    /// The protobuf wire stream ended before a field was complete.
    #[display("truncated vector tile")]
    Truncated,
    /// A varint or length field is malformed.
    #[display("malformed vector tile: {_0}")]
    Malformed(#[error(ignore)] String),
    /// A packed field used a wire type this decoder does not read.
    #[display("unsupported protobuf wire type {_0}")]
    WireType(#[error(ignore)] u8),
}

/// One decoded vector tile.
#[derive(Debug, Clone, Default)]
pub struct Tile {
    pub layers: Vec<Layer>,
}

impl Tile {
    /// The layer named `name`, when the tile holds one.
    #[must_use]
    pub fn layer(&self, name: &str) -> Option<&Layer> {
        self.layers.iter().find(|layer| layer.name == name)
    }
}

/// One decoded MVT layer.
#[derive(Debug, Clone)]
pub struct Layer {
    pub name: String,
    pub extent: u32,
    pub keys: Vec<String>,
    pub values: Vec<Value>,
    pub features: Vec<Feature>,
}

/// One feature with its tag indices and geometry.
#[derive(Debug, Clone)]
pub struct Feature {
    pub tags: Vec<u32>,
    pub geometry: Geometry,
}

/// A feature's geometry in tile units.
#[derive(Debug, Clone, PartialEq)]
pub enum Geometry {
    /// Points and multipoints.
    Points(Vec<[f32; 2]>),
    /// Lines and multilines.
    Lines(Vec<Vec<[f32; 2]>>),
    /// Polygon rings. Exterior and hole rings share the list; exterior rings
    /// keep the MVT winding and holes reverse it, so merged fills use the
    /// non-zero rule without a ring-grouping pass.
    Polygons(Vec<Vec<[f32; 2]>>),
}

impl Geometry {
    /// The `$type` string a style filter compares against.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Points(_) => "Point",
            Self::Lines(_) => "LineString",
            Self::Polygons(_) => "Polygon",
        }
    }
}

/// One decoded MVT value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    String(String),
    Number(f64),
    Bool(bool),
}

impl Layer {
    /// The value of `key` in `feature`, when the feature carries that tag.
    #[must_use]
    pub fn property(&self, feature: &Feature, key: &str) -> Option<&Value> {
        for &[key_index, value_index] in feature.tags.as_chunks::<2>().0 {
            if self
                .keys
                .get(key_index as usize)
                .is_some_and(|candidate| candidate == key)
            {
                return self.values.get(value_index as usize);
            }
        }
        None
    }

    /// Whether `feature` has a tag named `key`.
    #[must_use]
    pub fn has_property(&self, feature: &Feature, key: &str) -> bool {
        feature
            .tags
            .as_chunks::<2>()
            .0
            .iter()
            .any(|&[key_index, _]| self.keys.get(key_index as usize).is_some_and(|k| k == key))
    }
}

/// Decode one uncompressed MVT protobuf.
///
/// # Errors
///
/// The function errors when the protobuf wire stream is malformed or uses an
/// unsupported wire type.
pub fn decode(bytes: &[u8]) -> Result<Tile, MvtError> {
    let mut reader = Reader::new(bytes);
    let mut layers = Vec::new();
    while !reader.done() {
        let (field, wire) = reader.key()?;
        match (field, wire) {
            (3, 2) => layers.push(decode_layer(reader.bytes()?)?),
            _ => reader.skip(wire)?,
        }
    }
    Ok(Tile { layers })
}

fn decode_layer(bytes: &[u8]) -> Result<Layer, MvtError> {
    let mut reader = Reader::new(bytes);
    let mut name = String::new();
    let mut extent = 4096_u32;
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut raw_features = Vec::new();
    while !reader.done() {
        let (field, wire) = reader.key()?;
        match (field, wire) {
            (1, 2) => {
                name = String::from_utf8(reader.bytes()?.to_vec())
                    .map_err(|_| MvtError::Malformed("layer name is not UTF-8".to_owned()))?;
            }
            (2, 2) => raw_features.push(reader.bytes()?),
            (3, 2) => {
                keys.push(
                    String::from_utf8(reader.bytes()?.to_vec())
                        .map_err(|_| MvtError::Malformed("key is not UTF-8".to_owned()))?,
                );
            }
            (4, 2) => values.push(decode_value(reader.bytes()?)?),
            (5, 0) => {
                extent = u32::try_from(reader.varint()?)
                    .map_err(|_| MvtError::Malformed("extent overflow".to_owned()))?;
            }
            _ => reader.skip(wire)?,
        }
    }
    if extent == 0 {
        return Err(MvtError::Malformed("layer extent is zero".to_owned()));
    }
    let mut features = Vec::with_capacity(raw_features.len());
    for raw in raw_features {
        features.push(decode_feature(raw)?);
    }
    Ok(Layer {
        name,
        extent,
        keys,
        values,
        features,
    })
}

fn decode_feature(bytes: &[u8]) -> Result<Feature, MvtError> {
    let mut reader = Reader::new(bytes);
    let mut tags = Vec::new();
    let mut geom_type = 0_u64;
    let mut geometry = Vec::new();
    while !reader.done() {
        let (field, wire) = reader.key()?;
        match (field, wire) {
            (2, 2) => read_packed(&mut reader, &mut tags)?,
            (2, 0) => tags.push(
                u32::try_from(reader.varint()?)
                    .map_err(|_| MvtError::Malformed("tag overflow".to_owned()))?,
            ),
            (3, 0) => geom_type = reader.varint()?,
            (4, 2) => read_packed(&mut reader, &mut geometry)?,
            (4, 0) => geometry.push(
                u32::try_from(reader.varint()?)
                    .map_err(|_| MvtError::Malformed("geometry overflow".to_owned()))?,
            ),
            _ => reader.skip(wire)?,
        }
    }
    let geometry = match geom_type {
        1 => Geometry::Points(decode_points(&geometry)?),
        2 => Geometry::Lines(decode_lines(&geometry)?),
        3 => Geometry::Polygons(decode_polygons(&geometry)?),
        other => {
            return Err(MvtError::Malformed(format!(
                "unsupported geometry type {other}"
            )));
        }
    };
    Ok(Feature { tags, geometry })
}

fn read_packed(reader: &mut Reader<'_>, out: &mut Vec<u32>) -> Result<(), MvtError> {
    let bytes = reader.bytes()?;
    let mut packed = Reader::new(bytes);
    while !packed.done() {
        out.push(
            u32::try_from(packed.varint()?)
                .map_err(|_| MvtError::Malformed("packed value overflow".to_owned()))?,
        );
    }
    Ok(())
}

fn decode_value(bytes: &[u8]) -> Result<Value, MvtError> {
    let mut reader = Reader::new(bytes);
    let mut value = Value::String(String::new());
    while !reader.done() {
        let (field, wire) = reader.key()?;
        match (field, wire) {
            (1, 2) => {
                value = Value::String(
                    String::from_utf8(reader.bytes()?.to_vec())
                        .map_err(|_| MvtError::Malformed("value is not UTF-8".to_owned()))?,
                );
            }
            (2, 5) => {
                let bytes: [u8; 4] = reader
                    .fixed(4)?
                    .try_into()
                    .map_err(|_| MvtError::Malformed("float width".to_owned()))?;
                value = Value::Number(f64::from(f32::from_le_bytes(bytes)));
            }
            (3, 1) => {
                let bytes: [u8; 8] = reader
                    .fixed(8)?
                    .try_into()
                    .map_err(|_| MvtError::Malformed("double width".to_owned()))?;
                value = Value::Number(f64::from_le_bytes(bytes));
            }
            (4, 0) => {
                value = Value::Number(reader.varint()? as i64 as f64);
            }
            (5, 0) => {
                value = Value::Number(reader.varint()? as f64);
            }
            (6, 0) => {
                value = Value::Number(unzigzag(reader.varint()?) as f64);
            }
            (7, 0) => {
                value = Value::Bool(reader.varint()? != 0);
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(value)
}

const MOVE_TO: u64 = 1;
const LINE_TO: u64 = 2;
const CLOSE_PATH: u64 = 7;

fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

fn commands(geometry: &[u32]) -> Result<Vec<(u64, u64)>, MvtError> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < geometry.len() {
        let command = u64::from(geometry[i]);
        i += 1;
        let id = command & 0x7;
        let count = command >> 3;
        if count == 0 {
            return Err(MvtError::Malformed(
                "zero geometry command count".to_owned(),
            ));
        }
        if count > 1_000_000 {
            return Err(MvtError::Malformed(
                "geometry command is too large".to_owned(),
            ));
        }
        match id {
            MOVE_TO | LINE_TO => {
                let needed = usize::try_from(count)
                    .ok()
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| MvtError::Malformed("geometry count overflow".to_owned()))?;
                if i + needed > geometry.len() {
                    return Err(MvtError::Malformed("truncated geometry".to_owned()));
                }
                i += needed;
            }
            CLOSE_PATH => {}
            other => {
                return Err(MvtError::Malformed(format!(
                    "unsupported geometry command {other}"
                )));
            }
        }
        out.push((id, count));
    }
    Ok(out)
}

fn decode_points(geometry: &[u32]) -> Result<Vec<[f32; 2]>, MvtError> {
    let mut points = Vec::new();
    let mut cursor = (0_i64, 0_i64);
    let mut i = 0;
    for (id, count) in commands(geometry)? {
        i += 1;
        match id {
            MOVE_TO => {
                for _ in 0..count {
                    let dx = unzigzag(u64::from(geometry[i]));
                    let dy = unzigzag(u64::from(geometry[i + 1]));
                    i += 2;
                    cursor.0 += dx;
                    cursor.1 += dy;
                    points.push([cursor.0 as f32, cursor.1 as f32]);
                }
            }
            LINE_TO => i += count as usize * 2,
            _ => {}
        }
    }
    Ok(points)
}

fn decode_lines(geometry: &[u32]) -> Result<Vec<Vec<[f32; 2]>>, MvtError> {
    let mut lines: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut cursor = (0_i64, 0_i64);
    let mut current: Option<Vec<[f32; 2]>> = None;
    let mut i = 0;
    for (id, count) in commands(geometry)? {
        i += 1;
        match id {
            MOVE_TO => {
                if let Some(line) = current.take()
                    && !line.is_empty()
                {
                    lines.push(line);
                }
                for _ in 0..count {
                    let dx = unzigzag(u64::from(geometry[i]));
                    let dy = unzigzag(u64::from(geometry[i + 1]));
                    i += 2;
                    cursor.0 += dx;
                    cursor.1 += dy;
                    if let Some(line) = current.as_mut() {
                        line.push([cursor.0 as f32, cursor.1 as f32]);
                    } else {
                        current = Some(vec![[cursor.0 as f32, cursor.1 as f32]]);
                    }
                }
            }
            LINE_TO => {
                let line = current.get_or_insert_with(Vec::new);
                for _ in 0..count {
                    let dx = unzigzag(u64::from(geometry[i]));
                    let dy = unzigzag(u64::from(geometry[i + 1]));
                    i += 2;
                    cursor.0 += dx;
                    cursor.1 += dy;
                    line.push([cursor.0 as f32, cursor.1 as f32]);
                }
            }
            _ => {}
        }
    }
    if let Some(line) = current
        && !line.is_empty()
    {
        lines.push(line);
    }
    Ok(lines)
}

fn decode_polygons(geometry: &[u32]) -> Result<Vec<Vec<[f32; 2]>>, MvtError> {
    let mut rings: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut cursor = (0_i64, 0_i64);
    let mut current: Option<Vec<[f32; 2]>> = None;
    let mut i = 0;
    for (id, count) in commands(geometry)? {
        i += 1;
        match id {
            MOVE_TO => {
                if let Some(ring) = current.take()
                    && !ring.is_empty()
                {
                    rings.push(ring);
                }
                let mut ring = Vec::new();
                for _ in 0..count {
                    let dx = unzigzag(u64::from(geometry[i]));
                    let dy = unzigzag(u64::from(geometry[i + 1]));
                    i += 2;
                    cursor.0 += dx;
                    cursor.1 += dy;
                    ring.push([cursor.0 as f32, cursor.1 as f32]);
                }
                current = Some(ring);
            }
            LINE_TO => {
                let ring = current.get_or_insert_with(Vec::new);
                for _ in 0..count {
                    let dx = unzigzag(u64::from(geometry[i]));
                    let dy = unzigzag(u64::from(geometry[i + 1]));
                    i += 2;
                    cursor.0 += dx;
                    cursor.1 += dy;
                    ring.push([cursor.0 as f32, cursor.1 as f32]);
                }
            }
            CLOSE_PATH => {
                if let Some(ring) = current.take()
                    && !ring.is_empty()
                {
                    rings.push(ring);
                }
            }
            _ => {}
        }
    }
    if let Some(ring) = current
        && !ring.is_empty()
    {
        rings.push(ring);
    }
    Ok(rings)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn done(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn varint(&mut self) -> Result<u64, MvtError> {
        let mut value = 0_u64;
        let mut shift = 0_u32;
        loop {
            let byte = *self.bytes.get(self.pos).ok_or(MvtError::Truncated)?;
            self.pos += 1;
            if shift >= 64 {
                return Err(MvtError::Malformed("varint overflow".to_owned()));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }

    fn key(&mut self) -> Result<(u32, u8), MvtError> {
        let key = self.varint()?;
        let field = u32::try_from(key >> 3)
            .map_err(|_| MvtError::Malformed("field number overflow".to_owned()))?;
        let wire = (key & 0x7) as u8;
        Ok((field, wire))
    }

    fn bytes(&mut self) -> Result<&'a [u8], MvtError> {
        let length = usize::try_from(self.varint()?)
            .map_err(|_| MvtError::Malformed("length overflow".to_owned()))?;
        let end = self
            .pos
            .checked_add(length)
            .ok_or_else(|| MvtError::Malformed("length overflow".to_owned()))?;
        let slice = self.bytes.get(self.pos..end).ok_or(MvtError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn fixed(&mut self, length: usize) -> Result<&'a [u8], MvtError> {
        let end = self
            .pos
            .checked_add(length)
            .ok_or_else(|| MvtError::Malformed("length overflow".to_owned()))?;
        let slice = self.bytes.get(self.pos..end).ok_or(MvtError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, wire: u8) -> Result<(), MvtError> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                self.fixed(8)?;
            }
            2 => {
                self.bytes()?;
            }
            5 => {
                self.fixed(4)?;
            }
            other => return Err(MvtError::WireType(other)),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(out: &mut Vec<u8>, mut value: u64) {
        while value >= 0x80 {
            out.push((value as u8 & 0x7f) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }

    fn field_varint(out: &mut Vec<u8>, field: u64, value: u64) {
        varint(out, field << 3);
        varint(out, value);
    }

    fn field_bytes(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
        varint(out, (field << 3) | 2);
        varint(out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    }

    fn zigzag(value: i64) -> u64 {
        ((value << 1) ^ (value >> 63)) as u64
    }

    fn packed(out: &mut Vec<u8>, field: u64, values: &[u64]) {
        let mut bytes = Vec::new();
        for value in values {
            varint(&mut bytes, *value);
        }
        field_bytes(out, field, &bytes);
    }

    fn feature(geom_type: u64, command: &[u64], tags: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        packed(&mut out, 2, tags);
        field_varint(&mut out, 3, geom_type);
        packed(&mut out, 4, command);
        out
    }

    fn layer(name: &str, features: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        field_bytes(&mut out, 1, name.as_bytes());
        for feature in features {
            field_bytes(&mut out, 2, feature);
        }
        field_bytes(&mut out, 3, b"class");
        let mut value = Vec::new();
        field_bytes(&mut value, 1, b"road");
        field_bytes(&mut out, 4, &value);
        field_varint(&mut out, 5, 4096);
        out
    }

    fn tile(layer: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        field_bytes(&mut out, 3, layer);
        out
    }

    #[test]
    fn a_line_feature_decodes_and_finds_a_property() {
        let command = [
            (1_u64 << 3) | 1,
            zigzag(10),
            zigzag(20),
            2_u64 | (1 << 3),
            zigzag(30),
            zigzag(0),
        ];
        let tile =
            decode(&tile(&layer("roads", &[feature(2, &command, &[0, 0])]))).expect("decodes");
        let layer = tile.layer("roads").expect("layer");
        let feature = &layer.features[0];
        assert_eq!(feature.geometry.type_name(), "LineString");
        assert_eq!(
            layer.property(feature, "class"),
            Some(&Value::String("road".to_owned()))
        );
        assert!(layer.has_property(feature, "class"));
        assert_eq!(
            feature.geometry,
            Geometry::Lines(vec![vec![[10.0, 20.0], [40.0, 20.0]]])
        );
    }

    #[test]
    fn a_polygon_with_a_hole_keeps_both_rings() {
        let command = [
            (1_u64 << 3) | 1,
            zigzag(0),
            zigzag(0),
            (3_u64 << 3) | 2,
            zigzag(10),
            zigzag(0),
            zigzag(0),
            zigzag(10),
            zigzag(-10),
            zigzag(0),
            7_u64 | (1 << 3),
            (1_u64 << 3) | 1,
            zigzag(2),
            zigzag(2),
            (3_u64 << 3) | 2,
            zigzag(6),
            zigzag(0),
            zigzag(0),
            zigzag(6),
            zigzag(-6),
            zigzag(0),
            7_u64 | (1 << 3),
        ];
        let tile = decode(&tile(&layer("landuse", &[feature(3, &command, &[])]))).expect("decodes");
        let Geometry::Polygons(rings) = &tile.layers[0].features[0].geometry else {
            panic!("polygon geometry");
        };
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0].len(), 4);
        assert_eq!(rings[1].len(), 4);
    }

    #[test]
    fn a_truncated_tile_is_an_error() {
        assert!(matches!(
            decode(&[0x1a, 0x05, 0x00]),
            Err(MvtError::Truncated)
        ));
    }
}
