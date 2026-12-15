"""Recover ten 2021 Canadian fires from NASA FIRMS and NBAC.

Use benchmark.py's dependencies, plus pyproj, and run
`python recover_2021.py --output-dir results/recovered-2021`.
"""

import argparse
import csv
from datetime import datetime, timezone
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo

from affine import Affine
import numpy as np
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_geom
import requests
import shapefile
from shapely import contains_xy, make_valid, orient_polygons
from shapely.geometry import mapping, MultiPolygon, shape

from benchmark import EXAMPLE, compare, interpolate, progression, read_archive, read_arrival, write_geojson


SAMPLE = {
    5: "America/Yellowknife",
    34: "America/Whitehorse",
    112: "America/Winnipeg",
    152: "America/Winnipeg",
    1178: "America/Toronto",
    1255: "America/Regina",
    1697: "America/Toronto",
    1720: "America/Vancouver",
    1947: "America/Edmonton",
    1980: "America/Vancouver",
}
CRS = "ESRI:102001"
GRID_M = 90
NBAC = "https://cwfis.cfs.nrcan.gc.ca/downloads/nbac/NBAC_2021_20260513.zip"
FIRMS_SAMPLE = "https://osf.io/download/pvadm/"


def read_nbac(cache):
    local = cache / "nbac-2021.zip" if cache else None
    if local and local.is_file():
        return ZipFile(local)
    response = requests.get(NBAC, timeout=90)
    response.raise_for_status()
    return ZipFile(BytesIO(response.content))


def read_scars(archive):
    source = "NBAC_2021_20260513"
    crs = archive.read(source + ".prj").decode().strip()
    scars = {}
    with shapefile.Reader(shp=BytesIO(archive.read(source + ".shp")),
                          shx=BytesIO(archive.read(source + ".shx")),
                          dbf=BytesIO(archive.read(source + ".dbf")), encoding="utf-8") as reader:
        for record in reader.iterShapeRecords():
            attributes = record.record.as_dict()
            fire = int(attributes["NFIREID"])
            if fire in SAMPLE:
                if fire in scars:
                    raise ValueError(f"Multiple NBAC records for sample fire {fire}")
                geom = transform_geom(crs, CRS, record.shape.__geo_interface__)
                scars[fire] = (make_valid(shape(geom)), attributes)
    if scars.keys() != SAMPLE.keys():
        raise ValueError("NBAC archive is missing an expected sample fire")
    return scars


def read_detections(archive):
    dates, x, y, sensors = [], [], [], []
    for sensor, filename in (("MODIS", "modis_2021_Canada.csv"), ("VIIRS", "viirs-snpp_2021_Canada.csv")):
        with TextIOWrapper(archive.open(EXAMPLE + filename), encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                confidence = row["confidence"]
                confident = int(confidence) > 10 if sensor == "MODIS" else confidence in {"n", "h"}
                if row["type"] == "0" and confident:
                    dates.append(row["acq_date"] + "T" + row["acq_time"].zfill(4))
                    x.append(float(row["longitude"]))
                    y.append(float(row["latitude"]))
                    sensors.append(sensor)
    xx, yy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(x, y)
    return np.asarray(dates), np.asarray(xx), np.asarray(yy), np.asarray(sensors)


def event_detections(detections, scar, attributes, zone):
    dates, x, y, sensors = detections
    start = min(d for d in (attributes["AG_SDATE"], attributes["HS_SDATE"]) if d is not None)
    end = attributes["HS_EDATE"] or attributes["AG_EDATE"]
    buffer = scar.buffer(1000)
    left, bottom, right, top = buffer.bounds
    candidates = np.flatnonzero((left <= x) & (x <= right) & (bottom <= y) & (y <= top))
    inside = candidates[contains_xy(buffer, x[candidates], y[candidates])]
    selected, counts = [], {"MODIS": 0, "VIIRS": 0}
    for i in inside:
        utc = datetime.strptime(dates[i], "%Y-%m-%dT%H%M").replace(tzinfo=timezone.utc)
        local = utc.astimezone(zone)
        if start <= local.date() <= end:
            selected.append((local, x[i], y[i]))
            counts[sensors[i]] += 1
    return selected, counts


def grid_for(scar):
    left, bottom, right, top = [int(n) for n in (np.floor(np.asarray(scar.bounds) / GRID_M) * GRID_M)]
    cols = (right - left) // GRID_M + 1
    rows = (top - bottom) // GRID_M + 1
    affine = Affine(GRID_M, 0, left, 0, -GRID_M, top + GRID_M)
    mask = geometry_mask([scar], out_shape=(rows, cols), transform=affine, invert=True)
    return mask, affine


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for component in geometry.geoms:
            yield from polygon_parts(component)


def prepare_features(arrival, affine, fire_id, attributes, zone, counts, retained):
    days = arrival[arrival > 0]
    for cumulative in (False, True):
        for feature in progression(arrival, affine, CRS, fire_id, "MODIS + VIIRS IDW",
                                   "NASA FIRMS + Natural Resources Canada NBAC", cumulative):
            properties = feature["properties"]
            geom = shape(feature["geometry"])
            if not geom.is_valid:
                geom = MultiPolygon(list(polygon_parts(make_valid(geom))))
            if geom.is_empty or not geom.is_valid:
                raise ValueError(f"Invalid geometry for {fire_id}, {properties['date']}")
            feature["geometry"] = mapping(orient_polygons(geom))
            properties.update(
                timestamp=properties["date"] + "T12:00:00Z",
                province_or_territory=attributes["ADMIN_NAME"],
                local_timezone=zone.key,
                area_ha=round(properties.pop("grid_area_ha"), 2),
                is_final=bool(cumulative and properties["day_of_year"] == int(days.max())),
                grid_m=GRID_M,
                modis_detections=counts["MODIS"],
                viirs_detections=counts["VIIRS"],
                retained_detections=retained,
                scar_source=NBAC,
                hotspot_source=FIRMS_SAMPLE,
                citation="NASA FIRMS, distributed by NASA EOSDIS LANCE; Natural Resources Canada, Canadian Forest Service, NBAC 20260513",
            )
            yield feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with read_nbac(args.cache_dir) as nbac:
        scars = read_scars(nbac)
    with read_archive("example", args.cache_dir) as example:
        detections = read_detections(example)

    files = []
    with read_archive("2021", args.cache_dir) as archive:
        for fire, tz in SAMPLE.items():
            fire_id = f"2021_{fire}"
            zone = ZoneInfo(tz)
            scar, attributes = scars[fire]
            hotspots, counts = event_detections(detections, scar, attributes, zone)
            mask, affine = grid_for(scar)
            arrival, retained = interpolate(hotspots, mask, affine)
            features = list(prepare_features(arrival, affine, fire_id, attributes, zone, counts, retained))
            file = args.output_dir / f"{fire_id}_{attributes['ADMIN_NAME']}.geojson"
            write_geojson(file, features)
            files.append(file)

            published, transform, crs = read_arrival(archive, fire_id)
            expected = np.zeros(arrival.shape, dtype=np.int16)
            reproject(published, expected, src_transform=transform, src_crs=crs, src_nodata=0,
                      dst_transform=affine, dst_crs=CRS, dst_nodata=0, resampling=Resampling.nearest)
            shared = (expected > 0) & (arrival > 0)
            first, last = features[0]["properties"], features[-1]["properties"]
            summary = {"file": file.name, "start": first["date"], "end": last["date"],
                       "burn_dates": len(features) // 2, "area_ha": last["area_ha"], "retained": retained,
                       "comparison_cells": int(shared.sum()), **compare(arrival, expected, shared)}
            print(json.dumps(summary), flush=True)

    with ZipFile(args.output_dir / "ten-recovered-fires-2021.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for file in files:
            bundle.write(file, file.name)


if __name__ == "__main__":
    main()
