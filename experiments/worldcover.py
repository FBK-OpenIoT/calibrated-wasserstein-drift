"""Read ESA WorldCover 2021 (10 m) land-cover classes with HTTP range requests.

Standard library only: parses the GeoTIFF's first (full-resolution) IFD and
fetches only the internal tiles needed. Class 40 is cropland.
"""
import math
import struct
import time
import urllib.request
import zlib

BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
PIXELS_PER_DEGREE = 12000  # 3-degree tiles, 36000 x 36000 pixels
CROPLAND = 40
_layouts, _blocks = {}, {}


def _get(url, start=None, length=None, tries=6):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            if start is not None:
                request.add_header("Range", f"bytes={start}-{start + length - 1}")
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def _tile_name(lat, lon):
    lat0 = 3 * math.floor(lat / 3)
    lon0 = 3 * math.floor(lon / 3)
    ns = f"N{lat0:02d}" if lat0 >= 0 else f"S{-lat0:02d}"
    ew = f"E{lon0:03d}" if lon0 >= 0 else f"W{-lon0:03d}"
    return f"ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif", lat0 + 3, lon0


def _layout(url):
    if url in _layouts:
        return _layouts[url]
    head = _get(url, 0, 65536)
    if head[:2] != b"II" or struct.unpack_from("<H", head, 2)[0] != 42:
        raise ValueError(f"{url}: not a little-endian classic TIFF")
    offset = struct.unpack_from("<I", head, 4)[0]
    count = struct.unpack_from("<H", head, offset)[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 7: 1, 11: 4, 12: 8, 16: 8}
    tags = {}
    for i in range(count):
        tag, kind, n, value = struct.unpack_from("<HHII", head, offset + 2 + 12 * i)
        size = sizes[kind] * n
        if size <= 4:
            raw = head[offset + 2 + 12 * i + 8: offset + 2 + 12 * i + 8 + size]
        else:
            raw = head[value:value + size] if value + size <= len(head) else _get(url, value, size)
        fmt = {1: "B", 2: "s", 3: "H", 4: "I", 7: "B", 11: "f", 12: "d", 16: "Q"}[kind]
        tags[tag] = raw if kind == 2 else struct.unpack(f"<{n}{fmt}", raw)
    layout = dict(width=tags[256][0], tile_w=tags[322][0], tile_h=tags[323][0],
                  compression=tags[259][0], predictor=tags.get(317, (1,))[0],
                  offsets=tags[324], counts=tags[325])
    if layout["compression"] not in (8, 32946) or layout["predictor"] != 1:
        raise ValueError(f"{url}: unsupported compression {layout['compression']}")
    _layouts[url] = layout
    return layout


def _block(url, index):
    key = (url, index)
    if key not in _blocks:
        layout = _layout(url)
        data = zlib.decompress(_get(url, layout["offsets"][index], layout["counts"][index]))
        _blocks[key] = data
    return _blocks[key]


def classes(lat, lon, half_width_px=0):
    """Land-cover classes in a (2h+1) x (2h+1) pixel square centred on (lat, lon)."""
    name, top, left = _tile_name(lat, lon)
    url = BASE + name
    layout = _layout(url)
    row0 = int((top - lat) * PIXELS_PER_DEGREE)
    col0 = int((lon - left) * PIXELS_PER_DEGREE)
    per_row = math.ceil(layout["width"] / layout["tile_w"])
    out = []
    for row in range(row0 - half_width_px, row0 + half_width_px + 1):
        for col in range(col0 - half_width_px, col0 + half_width_px + 1):
            if not (0 <= row < layout["width"] and 0 <= col < layout["width"]):
                continue  # square crosses a 3-degree tile edge: ignore the outside part
            tr, tc = divmod(row, layout["tile_h"])[0], divmod(col, layout["tile_w"])[0]
            block = _block(url, tr * per_row + tc)
            out.append(block[(row % layout["tile_h"]) * layout["tile_w"] + col % layout["tile_w"]])
    return out


def cropland_share(lat, lon, half_width_px=50):
    """(class at the point, cropland fraction of a ~1 km square around it)."""
    centre = classes(lat, lon)[0]
    area = classes(lat, lon, half_width_px)
    return centre, sum(c == CROPLAND for c in area) / len(area)
