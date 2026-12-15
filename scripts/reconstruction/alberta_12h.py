"""Reconstruct regular 12-hour Alberta sequences on the published daily grids.

Run with the alberta.py dependencies plus pyarrow. The daily release supplies
the eligible incident list and raster footprint. The cached FIRMS records and
agency scars supply the original minute-resolution detection timestamps.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.features import shapes
from shapely import prepare, transform
from shapely.geometry import MultiPolygon, shape

from alberta import (CRS, GRID_M, TO_GRID, candidate_points, choose_points, polygonal,
                     read_current, read_historical, read_hotspots, wgs_geometry)
from benchmark import interpolate_arrival
from compare_above import dominant_episode


STEP = 12 * 3600
AREA_PER_CELL = GRID_M ** 2 / 10_000
SCHEMA = pa.schema([
    ("fire_id", pa.string()), ("season", pa.int16()), ("step", pa.int16()),
    ("step_start_utc", pa.timestamp("s", tz="UTC")), ("step_end_utc", pa.timestamp("s", tz="UTC")),
    ("method", pa.string()), ("scar_source", pa.string()), ("provisional", pa.bool_()),
    ("grid_crs", pa.string()), ("cell_size_m", pa.int16()),
    ("grid_west_m", pa.int32()), ("grid_north_m", pa.int32()),
    ("grid_width", pa.int32()), ("grid_height", pa.int32()),
    ("label_new_cells", pa.list_(pa.int32())), ("label_new_area_ha", pa.float64()),
    ("label_cumulative_area_ha", pa.float64()),
    ("hotspot_count", pa.int32()), ("hotspot_count_modis", pa.int32()),
    ("hotspot_count_viirs", pa.int32()), ("hotspot_count_nrt", pa.int32()),
    ("has_hotspot", pa.bool_()), ("hotspot_cells_in_grid", pa.list_(pa.int32())),
], metadata={b"cadence_hours": b"12", b"time_interval": b"[step_start_utc,step_end_utc)",
             b"cell_index": b"zero-based row-major inside the supplied fire grid",
             b"label_type": b"retrospective IDW from first-detection anchors and final mapped scar"})


def bin_number(timestamp):
    return int(timestamp.timestamp()) // STEP


def timestamp_at(bin_index):
    return datetime.fromtimestamp(bin_index * STEP, tz=timezone.utc)


def to_iso(timestamp):
    return timestamp.isoformat().replace("+00:00", "Z")


def assign_hotspots(episode, affine, mask_shape):
    by_bin = defaultdict(Counter)
    cells = defaultdict(set)
    inv = ~affine
    height, width = mask_shape
    for time, x, y, instrument, quality in episode:
        step = bin_number(time)
        by_bin[step][instrument] += 1
        by_bin[step]["nrt"] += quality == "nrt"
        col, row = np.floor(inv * (x, y)).astype(int)
        if 0 <= row < height and 0 <= col < width:
            cells[step].add(int(row * width + col))
    return by_bin, cells


def complete_geojson(rows, geometries):
    features = []
    for row in rows:
        properties = {k: row[k] for k in ("fire_id", "season", "step", "method", "provisional", "has_hotspot",
                                          "hotspot_count", "label_new_area_ha", "label_cumulative_area_ha")}
        properties["timestamp"] = to_iso(row["step_start_utc"])
        properties["step_end_utc"] = to_iso(row["step_end_utc"])
        features.append({"type": "Feature", "geometry": geometries.get(row["step"]), "properties": properties})
    return {"type": "FeatureCollection", "features": features}


def polygon_geometries(labels, affine):
    grouped = defaultdict(list)
    for geometry, value in shapes(labels, mask=labels > 0, transform=affine):
        grouped[int(value) - 1].append(shape(geometry))
    return {step: wgs_geometry(polygonal(MultiPolygon(parts))) for step, parts in grouped.items()}


def reconstruct(fire, scar, hotspots, daily_folder, year):
    fire_id, geometry, start, end, source = scar
    with rasterio.open(daily_folder / fire["raster"]) as dataset:
        mask = dataset.read(1) > 0
        affine = dataset.transform
    candidates = candidate_points(hotspots, geometry, year, start, end)
    selected, method, status = choose_points(candidates, geometry)
    if status != "modeled" or method != fire["method"]:
        raise ValueError(f"The selected inputs for {fire_id} differ from the daily release")
    episode = dominant_episode(candidates)
    first, last = bin_number(episode[0][0]), bin_number(episode[-1][0])
    row_i, col_i, predicted, retained = interpolate_arrival(
        [p[:3] for p in selected], mask, affine, lambda t: t.timestamp() / STEP - first)
    if retained != int(fire["retained_detections"]):
        raise ValueError(f"The retained hotspot count changed for {fire_id}")
    step_indices = np.clip(np.floor(predicted).astype(np.int16), 0, last - first)
    height, width = mask.shape
    flat_indices = row_i * width + col_i
    order = np.argsort(step_indices, kind="stable")
    counts = np.bincount(step_indices, minlength=last - first + 1)
    start_of = np.concatenate(([0], np.cumsum(counts)))
    by_bin, hotspot_cells = assign_hotspots(episode, affine, mask.shape)
    rows = []
    base = dict(fire_id=fire_id, season=year, method=method, scar_source=source, provisional=year == 2026,
                grid_crs=CRS, cell_size_m=GRID_M, grid_west_m=int(affine.c), grid_north_m=int(affine.f),
                grid_width=width, grid_height=height)
    for index, n in enumerate(counts):
        b = first + index
        modis, viirs = by_bin[b]["MODIS"], by_bin[b]["VIIRS"]
        rows.append(dict(base, step=index, step_start_utc=timestamp_at(b), step_end_utc=timestamp_at(b + 1),
                         label_new_cells=flat_indices[order[start_of[index]:start_of[index + 1]]].tolist(),
                         label_new_area_ha=round(n * AREA_PER_CELL, 2),
                         label_cumulative_area_ha=round(start_of[index + 1] * AREA_PER_CELL, 2),
                         hotspot_count=modis + viirs, hotspot_count_modis=modis, hotspot_count_viirs=viirs,
                         hotspot_count_nrt=by_bin[b]["nrt"], has_hotspot=bool(modis + viirs),
                         hotspot_cells_in_grid=sorted(hotspot_cells[b])))

    labels = np.zeros(mask.shape, dtype=np.int16)
    labels[row_i, col_i] = 1 + step_indices
    geojson = complete_geojson(rows, polygon_geometries(labels, affine))
    return rows, geojson


def build_season(year, cache, daily_root, output, boundary, workers):
    daily = daily_root / str(year)
    with (daily / f"alberta-fire-catalog-{year}.csv").open(newline="", encoding="utf-8") as stream:
        fires = {r["fire_id"]: r for r in csv.DictReader(stream) if r["status"] == "modeled"}
    hotspots = read_hotspots(cache, year)
    scars = read_historical(cache, year, boundary, only=fires) if year < 2026 else read_current(cache, boundary)
    tasks = [scar for scar in scars if scar[0] in fires]
    if len(tasks) != len(fires):
        raise ValueError(f"{year}: Missing a scar for an expected fire")

    def run(scar):
        return reconstruct(fires[scar[0]], scar, hotspots, daily, year)

    vector_path = output / f"alberta-{year}-12h-geojson.zip"
    table_path = output / f"alberta-{year}-12h.parquet"
    steps = detected = growth = 0
    with pq.ParquetWriter(table_path.with_suffix(".tmp"), SCHEMA, compression="zstd") as writer, \
         ZipFile(vector_path.with_suffix(".tmp"), "w", ZIP_DEFLATED, compresslevel=3) as vectors, \
         ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (rows, geojson) in enumerate(pool.map(run, tasks), 1):
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            name = rows[0]["fire_id"]
            vectors.writestr(f"{name}.geojson", json.dumps(geojson, separators=(",", ":"), allow_nan=False))
            steps += len(rows)
            detected += sum(r["has_hotspot"] for r in rows)
            growth += sum(f["geometry"] is not None for f in geojson["features"])
            if index % 10 == 0 or index == len(tasks):
                print(f"{year}: completed {index}/{len(tasks)} fires", flush=True)
    table_path.with_suffix(".tmp").replace(table_path)
    vector_path.with_suffix(".tmp").replace(vector_path)
    print(json.dumps(dict(season=year, fires=len(fires), steps=steps, steps_with_hotspot=detected,
                          steps_with_estimated_growth=growth)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--daily", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2020, 2027)))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = json.loads((args.cache / "ab-boundary.geojson").read_bytes())
    boundary = polygonal(transform(shape(raw["features"][0]["geometry"]), TO_GRID, interleaved=False))
    prepare(boundary)
    for year in args.years:
        build_season(year, args.cache, args.daily, args.output, boundary, args.workers)


if __name__ == "__main__":
    main()
