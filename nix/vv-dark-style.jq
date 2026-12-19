# Recolor the merged OpenMapTiles style into the naysayer dark palette.
#
# The upstream style paints light land on paper. Here the background is the
# naysayer paper, landcover stays close to the plate, and roads and labels carry
# the naysayer accents. Source alpha is kept, and every color keeps the CSS
# syntax the style already uses.
#
# Upstream road shields carry no text halo because a sprite plate sits behind
# the text; the viewer skips sprites, so the dark variant outlines shield text
# to keep it readable over the colored road lines.

def parse_hsl:
  capture("^hsla?\\(\\s*(?<h>[0-9.]+)\\s*,\\s*(?<s>[0-9.]+)%\\s*,\\s*(?<l>[0-9.]+)%(?:\\s*,\\s*(?<a>[0-9.]+))?\\s*\\)$")
  | {h: (.h | tonumber), s: (.s | tonumber), l: (.l | tonumber), a: ((.a // "1") | tonumber)};

def rgba($rgb; $a):
  "rgba(\($rgb[0]), \($rgb[1]), \($rgb[2]), \($a))";

def css_hsl($h; $s; $l; $a):
  ($h | round) as $hh
  | ($s | round) as $ss
  | ($l | round) as $ll
  | if $a == 1 then "hsl(\($hh), \($ss)%, \($ll)%)"
    else "hsla(\($hh), \($ss)%, \($ll)%, \($a))" end;

# Nearest naysayer accent for a source hue. Grays are handled before this runs.
def accent_rgb($h):
  if $h < 15 or $h >= 345 then [249, 38, 114]   # #F92672
  elif $h < 50 then [253, 151, 31]             # #FD971F
  elif $h < 75 then [230, 219, 116]            # #E6DB74
  elif $h < 115 then [166, 226, 46]            # #A6E22E
  elif $h < 155 then [140, 222, 148]           # #8cde94
  elif $h < 180 then [46, 192, 156]            # #2ec09c
  elif $h < 240 then [102, 217, 239]           # #66D9EF
  elif $h < 290 then [174, 129, 255]           # #AE81FF
  elif $h < 345 then [253, 95, 240]            # #FD5FF0
  else [249, 38, 114] end;

def accent_hue($h):
  if $h < 15 or $h >= 345 then 338
  elif $h < 50 then 32
  elif $h < 75 then 54
  elif $h < 115 then 80
  elif $h < 155 then 126
  elif $h < 180 then 165
  elif $h < 240 then 190
  elif $h < 290 then 261
  elif $h < 345 then 305
  else 338 end;

def map_background:
  parse_hsl as $c | rgba([6, 35, 41]; $c.a);     # #062329

def map_halo:
  parse_hsl as $c | rgba([6, 35, 41]; $c.a);

def map_text($id):
  parse_hsl as $c
  | if $c.s < 15 then rgba([209, 184, 151]; $c.a)  # #d1b897
    else rgba(accent_rgb($c.h); $c.a) end;

def map_fill_outline:
  parse_hsl as $c | rgba([6, 35, 41]; $c.a);

def map_fill($id):
  parse_hsl as $c
  | ($id | ascii_downcase) as $i
  | if ($i | contains("building")) then
      css_hsl(35; 24; 17; $c.a)
    elif (($c.h >= 175 and $c.h <= 230 and $c.s >= 20)
          or ($i | contains("water"))
          or ($i | contains("glacier"))) then
      css_hsl(190; 50; 17; $c.a)
    elif (($c.h >= 60 and $c.h <= 175 and $c.s >= 20)
          or ($i | contains("park"))
          or ($i | contains("grass"))
          or ($i | contains("wood"))
          or ($i | contains("forest"))) then
      css_hsl(150; 32; (12 + (100 - $c.l) * 0.12); $c.a)
    elif $c.s < 15 then
      rgba([11, 51, 53]; $c.a)                    # #0b3335
    else
      css_hsl(accent_hue($c.h); 24; 15; $c.a)
    end;

def map_line($id):
  parse_hsl as $c
  | ($id | ascii_downcase) as $i
  | if ($i | contains("outline")) or ($i | contains("hatching")) then
      rgba([6, 35, 41]; $c.a)
    elif ($i | contains("river")) or ($i | contains("waterway")) then
      rgba([102, 217, 239]; $c.a)
    elif ($i | contains("ferry")) then
      rgba([102, 217, 239]; $c.a)
    elif ($i | contains("rail")) or ($i | contains("subway")) then
      rgba([125, 143, 138]; $c.a)
    elif ($i | contains("border")) then
      rgba(accent_rgb($c.h); $c.a)
    elif ($i | contains("runway")) or ($i | contains("taxiway")) then
      rgba([102, 217, 239]; $c.a)
    elif ($i | contains("cablecar")) then
      rgba([209, 184, 151]; $c.a)
    elif ($i | contains("path")) and (($i | contains("road")) | not) then
      (if ($i | contains("cycleway")) then [102, 217, 239]
       elif ($i | contains("bridleway")) then [140, 222, 148]
       elif ($i | contains("footway")) or ($i | contains("steps")) then [209, 184, 151]
       else accent_rgb($c.h) end) as $rgb
      | rgba($rgb; $c.a)
    elif ($i | contains("highway")) then
      rgba([249, 38, 114]; $c.a)
    elif ($i | contains("trunk")) then
      rgba([253, 151, 31]; $c.a)
    elif ($i | contains("primary")) then
      rgba([230, 219, 116]; $c.a)
    elif ($i | contains("secondary")) then
      rgba([140, 222, 148]; $c.a)
    elif ($i | contains("tertiary")) then
      rgba([122, 208, 198]; $c.a)
    elif ($i | contains("minor")) or ($i | contains("service")) then
      rgba([193, 209, 227]; $c.a)
    elif ($i | contains("track")) or ($i | contains("pedestrian")) or ($i | contains("pier")) then
      rgba([209, 184, 151]; $c.a)
    elif ($i | contains("raceway")) then
      rgba([249, 38, 114]; $c.a)
    elif ($i | contains("road")) or ($i | contains("bridge")) or ($i | contains("tunnel")) then
      if $c.s < 15 then rgba([193, 209, 227]; $c.a)
      else rgba(accent_rgb($c.h); $c.a) end
    elif $c.s < 15 then
      css_hsl(183; 18; (28 + $c.l * 0.45); $c.a)
    else
      rgba(accent_rgb($c.h); $c.a)
    end;

def map_expr(f):
  if type == "string" then
    if test("^hsla?\\(") then f else . end
  elif type == "array" then
    map(map_expr(f))
  elif type == "object" then
    map_values(map_expr(f))
  else . end;

def recolor_layer:
  . as $layer
  | ($layer.id // "") as $id
  | if ($layer | has("paint")) and (($layer.paint | type) == "object") then
      .paint |= with_entries(
        if .key == "background-color" then .value |= map_expr(map_background)
        elif ($layer.type == "symbol") and (.key | endswith("halo-color")) then
          .value |= map_expr(map_halo)
        elif ($layer.type == "symbol") and (.key | endswith("color")) then
          .value |= map_expr(map_text($id))
        elif .key == "fill-color" then .value |= map_expr(map_fill($id))
        elif .key == "fill-outline-color" then .value |= map_expr(map_fill_outline)
        elif .key == "line-color" then .value |= map_expr(map_line($id))
        else . end)
    else . end
  | if ($layer.type == "symbol")
      and (($id | ascii_downcase) | test("road shield|highway shield"))
    then .paint += {
      "text-halo-color": "rgba(6, 35, 41, 0.97)",
      "text-halo-width": 1.2
    }
    else . end;

.layers |= map(recolor_layer)
| .name = "vv naysayer dark"
