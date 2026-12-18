"""Read rotated local equal-area maps from the FABDEM tile grid."""

import json
import math
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT


NODATA = -9999.0
METERS_PER_SOURCE_PIXEL = 6_371_000 * math.sqrt(0.005 * 4 * math.pi) / (3 * 2**14)


def tile_index(source_dir: Path) -> dict[tuple[int, int], Path]:
    paths = {path.name: path for path in source_dir.glob("tiles/*/*.tif")}
    index = json.loads((source_dir / "FABDEM_v1-2_tiles.geojson").read_text())
    tiles = {}
    for feature in index["features"]:
        name = feature["properties"]["file_name_corrected"]
        if name in paths:
            lon = int(name[4:7]) * (-1 if name[3] == "W" else 1)
            lat = int(name[1:3]) * (-1 if name[0] == "S" else 1)
            tiles[lat, lon] = paths[name].resolve()
    if not tiles:
        raise ValueError(f"No indexed FABDEM tiles under {source_dir}")
    return tiles


def _wrap_longitude(lon, center=0.0):
    return (lon - center + 180) % 360 - 180 + center


@lru_cache(maxsize=256)
def _tile_geometry(path):
    with rasterio.open(path) as tile:
        return tile.transform, tile.width, tile.height


def _source_vrt(tiles, prime_meridian):
    sources = []
    for path, shift in tiles:
        transform, width, height = _tile_geometry(path)
        sources.append((path, transform.c + shift - prime_meridian, transform.f, width, height))
    pixel = _tile_geometry(sources[0][0])[0].a
    west = min(x for _, x, _, _, _ in sources)
    north = max(y for _, _, y, _, _ in sources)
    placements = [
        (path, round((x - west) / pixel), round((north - y) / pixel), width, height)
        for path, x, y, width, height in sources
    ]
    vrt = ET.Element("VRTDataset", rasterXSize=str(max(x + w for _, x, _, w, _ in placements)),
                     rasterYSize=str(max(y + h for _, _, y, _, h in placements)))
    crs = CRS.from_string(f"+proj=longlat +datum=WGS84 +pm={prime_meridian}")
    ET.SubElement(vrt, "SRS", dataAxisToSRSAxisMapping="1,2").text = crs.to_wkt()
    ET.SubElement(vrt, "GeoTransform").text = f"{west}, {pixel}, 0, {north}, 0, {-pixel}"
    band = ET.SubElement(vrt, "VRTRasterBand", dataType="Float32", band="1")
    ET.SubElement(band, "NoDataValue").text = str(NODATA)
    for path, x, y, width, height in placements:
        source = ET.SubElement(band, "ComplexSource")
        ET.SubElement(source, "SourceFilename", relativeToVRT="0").text = str(path)
        ET.SubElement(source, "SourceBand").text = "1"
        ET.SubElement(source, "SrcRect", xOff="0", yOff="0", xSize=str(width), ySize=str(height))
        ET.SubElement(source, "DstRect", xOff=str(x), yOff=str(y), xSize=str(width), ySize=str(height))
        ET.SubElement(source, "NODATA").text = str(NODATA)
    return MemoryFile(ET.tostring(vrt), ext=".vrt")


class MapSampler:
    def __init__(self, tiles, map_size):
        self.tiles = tiles
        self.map_size = map_size
        self.centers = np.asarray(sorted(tiles))
        self.sin_south = np.sin(np.deg2rad(self.centers[:, 0]))
        self.sin_north = np.sin(np.deg2rad(self.centers[:, 0] + 1))
        self.cumulative_area = np.cumsum(self.sin_north - self.sin_south)

    def random_map(self, rng):
        tile = self.cumulative_area.searchsorted(rng.uniform(0, self.cumulative_area[-1]))
        lat = math.degrees(math.asin(rng.uniform(self.sin_south[tile], self.sin_north[tile])))
        lon = self.centers[tile, 1] + rng.random()
        return self.read(lat, lon, rng.uniform(0, 360))

    def read(self, lat, lon, angle):
        crs = f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
        size = self.map_size
        pixel = METERS_PER_SOURCE_PIXEL
        half = size * pixel / 2
        grid = Affine.rotation(angle) * Affine(pixel, 0, -half, 0, -pixel, half)

        # Densify all four edges before finding the source tiles.
        edge = np.linspace(0, size, 33)
        x, y = grid * (np.concatenate((edge, edge, edge * 0, edge * 0 + size)),
                       np.concatenate((edge * 0, edge * 0 + size, edge, edge)))
        lons, lats = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        lons = _wrap_longitude(lons, lon)
        padding = 2 / 3600
        tiles = []
        for south in range(math.floor(lats.min() - padding), math.floor(lats.max() + padding) + 1):
            for west in range(math.floor(lons.min() - padding), math.floor(lons.max() + padding) + 1):
                wrapped = int(_wrap_longitude(west))
                if path := self.tiles.get((south, wrapped)):
                    tiles.append((path, west - wrapped))
        if not tiles:
            return np.empty((0, 0), dtype=np.float32)

        # Shifting the source prime meridian keeps inverse-warp longitudes continuous.
        prime_meridian = int(math.copysign(180, lon)) if abs(lon) > 90 else 0
        with rasterio.Env(GDAL_CACHEMAX=64 * 1024**2, GDAL_NUM_THREADS="1",
                          GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with _source_vrt(tiles, prime_meridian) as mosaic, mosaic.open() as source:
                with WarpedVRT(source, crs=crs, transform=grid, width=size, height=size,
                               src_nodata=NODATA, nodata=NODATA, dtype="float32",
                               resampling=Resampling.bilinear, SAMPLE_GRID="YES", SOURCE_EXTRA="100") as warp:
                    return warp.read(1)
