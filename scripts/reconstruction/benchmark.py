"""Reconstruct one retrospective fire from FIRMS and export a 2024 CFSDS fire.

Run `python benchmark.py --output-dir results` with numpy, requests, rasterio,
pyshp, scipy, shapely, matplotlib, and timezone data installed. Source archives are
downloaded from the Canadian Fire Spread Dataset (https://osf.io/f48ry/).
"""

import argparse
import calendar
import csv
from datetime import date, datetime, timedelta, timezone
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from rasterio.features import geometry_mask, shapes
from rasterio.io import MemoryFile
from rasterio.warp import transform, transform_geom
import requests
from scipy.spatial import cKDTree
import shapefile
from shapely.geometry import Point, shape


ARCHIVES = {"example": "pvadm", "2021": "cekx6", "2024": "h68kf"}
EXAMPLE = "CFSDS_example_Nov2023/"
CFSDS = "Canadian Fire Spread Dataset v1.1 (Barber et al.; https://osf.io/f48ry/; CC BY 4.0)"


def read_archive(name, cache):
    url = f"https://osf.io/download/{ARCHIVES[name]}/"
    if cache is None:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        return ZipFile(BytesIO(response.content))
    path = cache / f"{name}.zip"
    if path.is_file():
        return ZipFile(path)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return ZipFile(path)


def read_arrival(archive, fire_id):
    year = int(fire_id.split("_")[0])
    with MemoryFile(archive.read(f"{fire_id}_krig.tif")) as memory, memory.open() as raster:
        band = raster.read(1, masked=True).filled(0)
        last_day = 365 + calendar.isleap(year)
        if (band > last_day).any():
            raise ValueError(f"Unexpected day-of-year values in {fire_id}")
        return band.astype(np.int16), raster.transform, raster.crs


def read_example_scar(archive, crs):
    with shapefile.Reader(
        shp=BytesIO(archive.read(EXAMPLE + "perimeter.shp")),
        shx=BytesIO(archive.read(EXAMPLE + "perimeter.shx")),
        dbf=BytesIO(archive.read(EXAMPLE + "perimeter.dbf")),
    ) as dataset:
        record, = dataset.shapeRecords()
        source_crs = archive.read(EXAMPLE + "perimeter.prj").decode().strip()
        geometry = transform_geom(source_crs, crs, record.shape.__geo_interface__)
        return shape(geometry), record.record["AFSDATE"], record.record["EDATE"]


def read_hotspots(archive, filename, crs, scar, start, end):
    local_time = ZoneInfo("America/Vancouver")
    candidates = []
    with TextIOWrapper(archive.open(EXAMPLE + filename), encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["type"] != "0":
                continue
            confidence = row["confidence"]
            confident = int(confidence) > 10 if row["instrument"] == "MODIS" else confidence in {"n", "h"}
            if not confident:
                continue
            utc = datetime.strptime(row["acq_date"] + row["acq_time"].zfill(4), "%Y-%m-%d%H%M")
            local = utc.replace(tzinfo=timezone.utc).astimezone(local_time)
            if start <= local.date() <= end:
                candidates.append((local, float(row["longitude"]), float(row["latitude"])))
    if not candidates:
        return []
    times, longitudes, latitudes = zip(*candidates)
    xx, yy = transform("EPSG:4326", crs, longitudes, latitudes)
    buffered = scar.buffer(1_000)
    return [(t, x, y) for t, x, y in zip(times, xx, yy) if buffered.covers(Point(x, y))]


def interpolate_arrival(hotspots, mask, affine, time_value):
    ordered = sorted(hotspots)
    if not ordered:
        raise ValueError("No qualifying detections in the buffered scar and event period")
    times, xs, ys = zip(*ordered)
    xy = np.column_stack((xs, ys))
    nearby = cKDTree(xy)
    retained = np.ones(len(times), dtype=bool)
    for i, point in enumerate(xy):
        if retained[i]:
            later = [j for j in nearby.query_ball_point(point, 100) if j > i]
            retained[later] = False
    times = np.array([time_value(t) for t in times])[retained]

    rows, cols = np.nonzero(mask)
    x, y = affine * (cols + 0.5, rows + 0.5)
    neighbors = min(8, len(times))
    distances, indices = cKDTree(xy[retained]).query(np.column_stack((x, y)), k=list(range(1, neighbors + 1)))
    exact = distances[:, 0] == 0
    predictions = np.empty(len(rows))
    predictions[exact] = times[indices[exact, 0]]
    weights = 1 / distances[~exact] ** 2
    predictions[~exact] = np.sum(weights * times[indices[~exact]], axis=1) / weights.sum(axis=1)
    return rows, cols, predictions, int(retained.sum())


def interpolate(hotspots, mask, affine):
    def day_of_year(t):
        return t.timetuple().tm_yday + (t.hour * 60 + t.minute) / 1440

    rows, cols, predictions, retained = interpolate_arrival(hotspots, mask, affine, day_of_year)
    arrival = np.zeros(mask.shape, dtype=np.int16)
    arrival[rows, cols] = np.floor(predictions).astype(np.int16)
    return arrival, retained


def progression(arrival, affine, crs, fire_id, method, source, cumulative):
    days = np.unique(arrival[arrival > 0])
    year = int(fire_id.split("_")[0])
    for day in days:
        mask = (arrival > 0) & (arrival <= day if cumulative else arrival == day)
        date_value = date(year, 1, 1) + timedelta(days=int(day) - 1)
        polygons = [geom["coordinates"] for geom, _ in shapes(mask.astype("uint8"), mask=mask, transform=affine)]
        geometry = transform_geom(crs, "EPSG:4326", {"type": "MultiPolygon", "coordinates": polygons}, precision=6)
        yield {
            "type": "Feature",
            "geometry": geometry,
            "properties": {"fire_id": fire_id, "date": date_value.isoformat(), "day_of_year": int(day),
                           "method": method, "source": source,
                           "extent": "cumulative" if cumulative else "newly_burned",
                           "grid_area_ha": float(mask.sum() * abs(affine.determinant) / 10_000)},
        }


def write_geojson(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": list(features)}, separators=(",", ":")),
                    encoding="utf-8")


def compare(arrival, reference, shared):
    difference = arrival[shared].astype(float) - reference[shared]
    dates = np.arange(min(arrival[shared].min(), reference[shared].min()),
                      max(arrival[shared].max(), reference[shared].max()) + 1)
    ious = []
    for day in dates:
        candidate = arrival[shared] <= day
        baseline = reference[shared] <= day
        ious.append(np.count_nonzero(candidate & baseline) / np.count_nonzero(candidate | baseline))
    return {"mean_absolute_date_difference_days": round(float(np.mean(abs(difference))), 3),
            "within_one_day_percent": round(float(np.mean(abs(difference) <= 1) * 100), 2),
            "mean_cumulative_iou": round(float(np.mean(ious)), 3)}


def plot_comparison(path, rasters, affine):
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    dates = [raster[raster > 0] for raster in rasters.values()]
    first = min(days.min() for days in dates)
    last = max(days.max() for days in dates)
    date_nums = mdates.date2num([date(2021, 1, 1) + timedelta(days=int(day) - 1)
                                for day in range(first, last + 1)])
    for axis, (title, raster) in zip(axes.flat, rasters.items()):
        image = axis.imshow(np.ma.masked_equal(raster, 0), cmap="viridis", vmin=first, vmax=last)
        axis.set_title(title, loc="left")
        axis.set_axis_off()
    bar = figure.colorbar(image, ax=list(axes.flat)[:3], orientation="horizontal", fraction=0.06,
                          label="Estimated burn date")
    ticks = np.linspace(first, last, 5, dtype=int)
    bar.set_ticks(ticks, labels=[mdates.num2date(date_nums[i - first]).strftime("%b %d") for i in ticks])
    for (title, _), values in zip(rasters.items(), dates):
        series = np.searchsorted(np.sort(values), np.arange(first, last + 1), side="right")
        axes[1, 1].plot(date_nums, series * abs(affine.determinant) / 10_000, label=title)
    axes[1, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1, 1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[1, 1].set_ylabel("Cumulative grid area (ha)")
    axes[1, 1].legend(loc="lower right", fontsize=8)
    axes[1, 1].grid(alpha=0.25)
    figure.suptitle("2021 B.C. wildfire 1537 · retrospective burn-date estimates", fontsize=14)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Optional directory for source archives")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fire_id = "2021_1537"
    with read_archive("2021", args.cache_dir) as archive:
        reference, affine, crs = read_arrival(archive, fire_id)
    with read_archive("example", args.cache_dir) as example:
        scar, start, end = read_example_scar(example, crs)
        modis, viirs = [read_hotspots(example, filename, crs, scar, start, end) for filename in
                       ("modis_2021_Canada.csv", "viirs-snpp_2021_Canada.csv")]

    mask = geometry_mask([scar], out_shape=reference.shape, transform=affine, invert=True)
    shared = mask & (reference > 0)
    modis_arrival, modis_count = interpolate(modis, mask, affine)
    fused_arrival, fused_count = interpolate(modis + viirs, mask, affine)
    print(json.dumps({"grid_cell_size_m": abs(affine.a), "agency_cells": int(mask.sum()),
                      "reference_cells": int(np.count_nonzero(reference)), "comparison_cells": int(shared.sum()),
                      "candidate_detections": {"MODIS": len(modis), "VIIRS": len(viirs)},
                      "MODIS only": {"retained_detections": modis_count, **compare(modis_arrival, reference, shared)},
                      "MODIS and VIIRS": {"retained_detections": fused_count, **compare(fused_arrival, reference, shared)}},
                     indent=2))
    plot_comparison(args.output_dir / "bc-2021-method-comparison.png",
                    {"Published CFSDS": reference, "MODIS IDW": modis_arrival, "MODIS + VIIRS IDW": fused_arrival}, affine)
    source = "NASA FIRMS MODIS and S-NPP VIIRS plus NBAC perimeter, via CFSDS example data (https://osf.io/pvadm/)"
    write_geojson(args.output_dir / "bc-2021-inferred-progression.geojson",
                  (feature for cumulative in (False, True) for feature in
                   progression(fused_arrival, affine, crs, fire_id, "MODIS and VIIRS IDW", source, cumulative)))
    with read_archive("2024", args.cache_dir) as archive:
        recent, recent_transform, recent_crs = read_arrival(archive, "2024_188")
    recent_features = [feature for cumulative in (False, True) for feature in
                       progression(recent, recent_transform, recent_crs, "2024_188", "CFSDS kriging", CFSDS, cumulative)]
    write_geojson(args.output_dir / "canada-2024-cfsds-progression.geojson", recent_features)
    final_area = recent_features[-1]["properties"]["grid_area_ha"]
    print(f"2024_188: {len(recent_features) // 2} burn dates, {final_area:.2f} grid ha")


if __name__ == "__main__":
    main()
