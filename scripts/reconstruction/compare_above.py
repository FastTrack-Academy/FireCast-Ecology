"""Compare fire-arrival reconstructions with the local 2019 ABoVE release.

Run with the benchmark.py dependencies, plus pyproj:
  python compare_above.py --above ../backend/data/ABoVE_DoB_2019.json --output-dir results/above-check
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from affine import Affine
import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
import requests
from shapely import contains_xy, make_valid
from shapely.geometry import shape
from shapely.ops import transform, unary_union

from benchmark import compare, interpolate, progression


HOTSPOTS = "https://cwfis.cfs.nrcan.gc.ca/downloads/hotspots/archive/2019_hotspots.zip"
CRS = "ESRI:102001"
FIRES = (109, 121, 124, 133, 152, 208, 218, 249, 350, 458, 696, 792, 888, 909, 997, 1005)
MODES = ((30, False), (90, False), (90, True), (30, True))


def load_above(path):
    # The checked-in export is formatted with one GeoJSON feature per line.
    projector = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    grouped = {fire: [] for fire in FIRES}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.startswith('{"type":"Feature"'):
                continue
            feature = json.loads(line.rstrip().rstrip(","))
            prop = feature["properties"]
            if prop["UID_Fire"] in grouped and prop["date_src"] == "FPM" and prop["JD"] > 0:
                geom = make_valid(transform(projector, shape(feature["geometry"])))
                grouped[prop["UID_Fire"]].append((geom, prop))
    if any(not features for features in grouped.values()):
        raise ValueError("Missing one or more sampled ABoVE fires")
    return grouped


def load_hotspots(cache):
    archive = ZipFile(cache) if cache else None
    if archive is None:
        response = requests.get(HOTSPOTS, timeout=120)
        response.raise_for_status()
        archive = ZipFile(BytesIO(response.content))
    xx, yy, dates, modis = [], [], [], []
    with archive, TextIOWrapper(archive.open("2019_hotspots.csv"), encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            if row["sensor"] not in {"MODIS", "VIIRS-I"} or row["rep_date"][5:7] not in {"05", "06", "07", "08", "09", "10"}:
                continue
            lat, lon = float(row["lat"]), float(row["lon"])
            if 47 <= lat <= 72 and -170 <= lon <= -55:
                xx.append(lon)
                yy.append(lat)
                dates.append(row["rep_date"])
                modis.append(row["sensor"] == "MODIS")
    xx, yy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(xx, yy)
    return np.array(xx), np.array(yy), dates, np.array(modis)


def select_hotspots(detections, scar):
    x, y, dates, is_modis = detections
    buffered = scar.buffer(1000)
    left, bottom, right, top = buffered.bounds
    candidates = np.flatnonzero((left <= x) & (x <= right) & (bottom <= y) & (y <= top))
    inside = candidates[contains_xy(buffered, x[candidates], y[candidates])]
    return [(datetime.fromisoformat(dates[i]).replace(tzinfo=timezone.utc), x[i], y[i], is_modis[i])
            for i in inside]


def dominant_episode(points):
    """Retain the episode with most detections after splitting at gaps over 20 days."""
    episodes = []
    for point in sorted(points):
        if not episodes or point[0] - episodes[-1][-1][0] > timedelta(days=20):
            episodes.append([])
        episodes[-1].append(point)
    return max(episodes, key=len)


def reference_grid(features, scar, cell):
    left, bottom, right, top = np.floor(np.asarray(scar.bounds) / cell).astype(int)
    affine = Affine(cell, 0, left * cell, 0, -cell, (top + 1) * cell)
    extent = (top - bottom + 1, right - left + 1)
    by_date = sorted(features, key=lambda pair: pair[1]["JD"], reverse=True)
    reference = rasterize([(geom, prop["JD"]) for geom, prop in by_date],
                          out_shape=extent, transform=affine, fill=0, dtype="int16")
    return reference, affine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--above", type=Path, required=True)
    parser.add_argument("--hotspot-archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode-check", action="store_true",
                        help="Measure the effect of screening separate hotspot episodes at 90 m")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    grouped = load_above(args.above)
    reference_load = perf_counter() - started
    started = perf_counter()
    detections = load_hotspots(args.hotspot_archive)
    hotspot_load = perf_counter() - started
    print(f"Loaded reference in {reference_load:.2f}s and {len(detections[0]):,} hotspots in {hotspot_load:.2f}s", flush=True)

    scores = []
    for fire, features in grouped.items():
        started = perf_counter()
        scar = unary_union([geom for geom, _ in features])
        points = select_hotspots(detections, scar)
        modis = [p[:3] for p in points if p[3]]
        fused = [p[:3] for p in points]
        setup = perf_counter() - started
        prop = features[0][1]
        if len(modis) < 3 or len(fused) - len(modis) < 3:
            print(f"Skipped {fire}, archive has {len(modis)} MODIS and {len(fused) - len(modis)} VIIRS hits", flush=True)
            continue
        if args.episode_check:
            reference, affine = reference_grid(features, scar, 90)
            domain = reference > 0
            screened = dominant_episode(fused)
            for label, selected in (("all detections", fused), ("dominant episode", screened)):
                arrival, retained = interpolate(selected, domain, affine)
                scores.append({"fire_id": fire, "agency": prop["FD_Agency"], "filter": label,
                               "candidate_detections": len(selected), "retained": retained,
                               **compare(arrival, reference, domain)})
            print(f"Checked episode filtering for {fire} ({len(fused)} to {len(screened)} points)", flush=True)
            continue
        rasters = {cell: reference_grid(features, scar, cell) for cell in (30, 90)}
        for cell, combine in MODES:
            reference, affine = rasters[cell]
            domain = reference > 0
            started = perf_counter()
            arrival, retained = interpolate(fused if combine else modis, domain, affine)
            inference = perf_counter() - started
            vector_time = None
            vector_bytes = None
            if combine:
                started = perf_counter()
                vectors = [feature for cumulative in (False, True) for feature in
                           progression(arrival, affine, CRS, f"2019_{fire}", "MODIS + VIIRS IDW", "Fire M3", cumulative)]
                vector_bytes = len(json.dumps({"type": "FeatureCollection", "features": vectors}, separators=(",", ":")))
                vector_time = perf_counter() - started
            result = {"fire_id": fire, "agency": prop["FD_Agency"], "reference_id": prop["REF_ID"],
                      "cell_m": cell, "sensors": "MODIS + VIIRS" if combine else "MODIS",
                      "modis_points": len(modis), "viirs_points": len(fused) - len(modis), "retained": retained,
                      "grid_cells": int(domain.sum()), "bbox_cells": int(domain.size),
                      "area_ha": round(float(domain.sum() * cell ** 2 / 10_000), 2),
                      "burn_dates": int(np.unique(arrival[domain]).size), "setup_s": round(setup, 4),
                      "idw_s": round(inference, 4), "vector_s": vector_time, "geojson_bytes": vector_bytes,
                      **compare(arrival, reference, domain)}
            scores.append(result)
        print(f"Checked {fire} ({prop['FD_Agency']}) with {len(modis)} MODIS and {len(fused) - len(modis)} VIIRS points", flush=True)

    filename = "2019-above-episode-check.csv" if args.episode_check else "2019-above-comparison.csv"
    with (args.output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
