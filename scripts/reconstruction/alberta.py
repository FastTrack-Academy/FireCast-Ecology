"""Build a daily wildfire progression release from staged Alberta source data.

Run with benchmark.py dependencies and pyproj. The cache contains annual
NBAC ZIPs (nbac-YYYY.zip), FIRMS exports (ab-firms-YYYY.csv), the provincial
boundary and 2026 perimeter GeoJSONs, and optionally ab-feds-2026.geojson.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.io import MemoryFile
from rasterio.shutil import copy as raster_copy
import shapefile
from shapely import contains_xy, make_valid, orient_polygons, prepare, to_geojson
from shapely import transform as project
from shapely.geometry import MultiPolygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from benchmark import interpolate, write_geojson
from compare_above import dominant_episode
from recover_2021 import CRS, GRID_M, grid_for, polygon_parts


LOCAL = ZoneInfo("America/Edmonton")
WGS = "EPSG:4326"
TO_GRID = Transformer.from_crs(WGS, CRS, always_xy=True).transform
TO_WGS = Transformer.from_crs(CRS, WGS, always_xy=True).transform
FIRMS_CATALOG = "https://data.source.coop/portolan-mirrors/firms-catalog/detections/"
NBAC_SOURCE = "https://cwfis.cfs.nrcan.gc.ca/downloads/nbac/"
AB_SOURCE = "https://geospatial.alberta.ca/mimas/rest/services/wildfire/alberta_fire_status/MapServer/1"
AB_BOUNDARY = "https://services.arcgis.com/lGOekm0RsNxYnT3j/ArcGIS/rest/services/Statistics_Canada_2021_census_boundaries/FeatureServer/0"
FEDS_SOURCE = "https://openveda.cloud/api/features/collections/public.eis_fire_lf_perimeter_nrt"


def polygonal(geometry):
    geometry = geometry if geometry.is_valid else make_valid(geometry)
    if geometry.geom_type == "MultiPolygon":
        return geometry
    return MultiPolygon(list(polygon_parts(geometry)))


def wgs_geometry(geometry):
    converted = project(geometry, TO_WGS, interleaved=False)
    return json.loads(to_geojson(orient_polygons(polygonal(converted))))


def clip(geometry, boundary):
    return polygonal(geometry if boundary.covers(geometry) else boundary.intersection(geometry))


def date_value(value):
    return value if isinstance(value, date) else None


def read_historical(cache, year, boundary, only=None):
    stem = f"NBAC_{year}_20260513"
    sources = defaultdict(list)
    with ZipFile(cache / f"nbac-{year}.zip") as archive:
        proj = archive.read(f"{stem}.prj").decode()
        from_source = Transformer.from_crs(proj, CRS, always_xy=True).transform
        to_source = Transformer.from_crs(CRS, proj, always_xy=True).transform
        bounds = project(boundary, to_source, interleaved=False).bounds
        with shapefile.Reader(shp=BytesIO(archive.read(f"{stem}.shp")),
                              shx=BytesIO(archive.read(f"{stem}.shx")),
                              dbf=BytesIO(archive.read(f"{stem}.dbf")), encoding="utf-8") as reader:
            for item in reader.iterShapeRecords(bbox=bounds):
                p = item.record
                source_id = int(p["NFIREID"])
                if p["PRESCRIBED"].lower() == "true" or (only is not None and f"NBAC-{year}-{source_id}" not in only):
                    continue
                geom = polygonal(project(shape(item.shape.__geo_interface__), from_source, interleaved=False))
                if geom.is_empty or not boundary.intersects(geom):
                    continue
                geom = clip(geom, boundary)
                if not geom.is_empty:
                    sources[source_id].append((geom, p))
    for source_id, parts in sorted(sources.items()):
        start = [date_value(p[k]) for _, p in parts for k in ("HS_SDATE", "AG_SDATE")]
        end = [date_value(p["HS_EDATE"]) or date_value(p["AG_EDATE"]) for _, p in parts]
        geometry = polygonal(unary_union([g for g, _ in parts]))
        yield f"NBAC-{year}-{source_id}", geometry, min(filter(None, start), default=None), \
            max(filter(None, end), default=None), "NBAC 20260513"


def epoch_to_local(value):
    return datetime.fromtimestamp(value / 1000, timezone.utc).astimezone(LOCAL).date() if value else None


def read_current(cache, boundary):
    doc = json.loads((cache / "ab-2026-perimeters.geojson").read_bytes())
    sources = defaultdict(list)
    for feature in doc["features"]:
        if feature["geometry"] is None:
            continue
        p = feature["properties"]
        if not p["FireNumber"].endswith("-2026"):
            continue
        geom = clip(polygonal(project(shape(feature["geometry"]), TO_GRID, interleaved=False)), boundary)
        if not geom.is_empty:
            sources[p["FireNumber"]].append((geom, p))
    for source_id, parts in sorted(sources.items()):
        starts = [epoch_to_local(p["ASSESSMENT_ASSISTANCE_DATE"]) for _, p in parts]
        captures = [epoch_to_local(p["CaptreDate"]) for _, p in parts]
        start = min(filter(None, starts), default=None)
        end = max(filter(None, captures), default=None)
        geometry = polygonal(unary_union([g for g, _ in parts]))
        yield source_id, geometry, (start - timedelta(days=2) if start else None), \
            (end + timedelta(days=1) if end else None), "Alberta Wildfire, provisional 2026"


def read_hotspots(cache, year, boundary=None, output=None):
    source = cache / f"ab-firms-{year}.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    times = [datetime.fromisoformat(r["acq_datetime"]).replace(tzinfo=timezone.utc).astimezone(LOCAL) for r in raw]
    x, y = map(np.asarray, TO_GRID([float(r["longitude"]) for r in raw], [float(r["latitude"]) for r in raw]))
    instruments = [r["instrument"] for r in raw]
    qualities = [r["quality"] for r in raw]
    if output is None:
        return times, x, y, instruments, qualities, None
    inside = set(np.flatnonzero(contains_xy(boundary, x, y)))
    with (output / f"alberta-hotspots-{year}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp", "local_time", *raw[0].keys()])
        writer.writeheader()
        writer.writerows(dict(raw[i], timestamp=times[i].astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                              local_time=times[i].isoformat()) for i in sorted(inside))
    return times, x, y, instruments, qualities, len(inside)


def candidate_points(hotspots, scar, year, start, end):
    times, x, y, instrument, quality, _ = hotspots
    buffered = scar.buffer(1000)
    left, bottom, right, top = buffered.bounds
    points = np.flatnonzero((left <= x) & (x <= right) & (bottom <= y) & (y <= top))
    points = points[contains_xy(buffered, x[points], y[points])]
    first, last = date(year, 1, 1), date(year, 12, 31)
    if start is not None:
        first = max(first, start)
    if end is not None:
        last = min(last, end)
    return [(times[i], x[i], y[i], instrument[i], quality[i]) for i in points if first <= times[i].date() <= last]


def choose_points(points, scar):
    if not points:
        return [], "", "no_hotspot_evidence"
    event = dominant_episode(points)
    # Screen nearby activity before assigning dates to the entire scar.
    close = scar.buffer(250)
    if not np.any(contains_xy(close, [p[1] for p in event], [p[2] for p in event])):
        return event, "", "hotspots_outside_250m"
    if len({p[0].date() for p in event}) < 2:
        return event, "", "single_detected_day"
    modis = [p for p in event if p[3] == "MODIS"]
    used_modis = len(modis) >= 3 and len({p[0].date() for p in modis}) >= 2 and \
        (modis[0][0] - event[0][0]).days <= 2 and (event[-1][0] - modis[-1][0]).days <= 2
    return (modis, "MODIS IDW", "modeled") if used_modis else (event, "VIIRS-supported IDW", "modeled")


def raster_dates(path, arrival, affine, fire_id, year, method):
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", count=1, height=arrival.shape[0], width=arrival.shape[1],
                         dtype="uint16", crs=CRS, transform=affine, nodata=0) as dataset:
            dataset.write(arrival.astype(np.uint16), 1)
            dataset.update_tags(fire_id=fire_id, year=str(year), timezone=LOCAL.key,
                                values="day of year; 0 is no data", method=method)
        with memory.open() as dataset:
            raster_copy(dataset, path, driver="COG", compress="DEFLATE", overview_resampling="NEAREST")


def daily_features(arrival, affine, properties):
    groups = defaultdict(list)
    mask = arrival > 0
    for geometry, value in shapes(arrival, mask=mask, transform=affine):
        groups[int(value)].append(shape(geometry))
    by_day = np.bincount(arrival[mask])
    total = 0
    year = properties["year"]
    for day, parts in sorted(groups.items()):
        total += int(by_day[day])
        dt = (date(year, 1, 1) + timedelta(days=day - 1)).isoformat()
        p = dict(properties, date=dt, timestamp=f"{dt}T19:00:00Z", day_of_year=day, extent="newly_burned",
                 area_ha=round(int(by_day[day]) * 0.81, 2), cumulative_area_ha=round(total * 0.81, 2))
        yield {"type": "Feature", "geometry": wgs_geometry(polygonal(MultiPolygon(parts))), "properties": p}


def write_metadata(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_year(cache, output, year, boundary, workers):
    annual = output / str(year)
    annual.mkdir(parents=True, exist_ok=True)
    rasters = annual / "burn-date-rasters"
    rasters.mkdir(exist_ok=True)
    records, scar_features, day_features = [], [], []
    hotspots = read_hotspots(cache, year, boundary, annual)
    scars = read_historical(cache, year, boundary) if year < 2026 else read_current(cache, boundary)
    def process(item):
        fire_id, geom, start, end, source = item
        points = candidate_points(hotspots, geom, year, start, end)
        selected, method, status = choose_points(points, geom)
        picks = [x[:3] for x in selected]
        raster_name = ""
        dates = []
        retained = 0
        daily = []
        if method:
            mask, affine = grid_for(geom)
            if mask.any():
                arrival, retained = interpolate(picks, mask, affine)
                dates = sorted(set(arrival[mask].tolist()))
            if retained < 3 or len(dates) < 2:
                method, status, dates = "", "insufficient_progression", []
        properties = dict(fire_id=fire_id, year=year, scar_source=source, provisional=year == 2026,
                          scar_area_ha=round(geom.area / 10_000, 2), method=method, status=status,
                          event_start=start.isoformat() if start else "", event_end=end.isoformat() if end else "",
                          any_near_real_time=any(p[4] == "nrt" for p in selected),
                          modis_candidates=sum(p[3] == "MODIS" for p in points),
                          viirs_candidates=sum(p[3] == "VIIRS" for p in points), retained_detections=retained,
                          hotspot_days=len({p[0].date() for p in selected}),
                          observed_hour_bins=len({p[0].astimezone(timezone.utc).replace(minute=0, second=0) for p in selected}),
                          burn_dates=len(dates))
        if method:
            raster_name = f"burn-date-rasters/{fire_id}.tif"
            raster_dates(annual / raster_name, arrival, affine, fire_id, year, method)
            daily = list(daily_features(arrival, affine, properties))
        record = dict(properties, raster=raster_name, first_burn_date=daily[0]["properties"]["date"] if daily else "",
                      last_burn_date=daily[-1]["properties"]["date"] if daily else "")
        scar = {"type": "Feature", "geometry": wgs_geometry(geom), "properties": record}
        return record, scar, daily

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record, scar, daily in pool.map(process, scars):
            records.append(record)
            scar_features.append(scar)
            day_features.extend(daily)

    write_metadata(annual / f"alberta-fire-catalog-{year}.csv", records)
    write_geojson(annual / f"alberta-mapped-fire-scars-{year}.geojson", scar_features)
    write_geojson(annual / f"alberta-daily-fire-progression-{year}.geojson", day_features)
    stats = dict(year=year, mapped_fires=len(records), modeled_fires=sum(r["status"] == "modeled" for r in records),
                 modis_fires=sum(r["method"] == "MODIS IDW" for r in records),
                 viirs_supported_fires=sum(r["method"] == "VIIRS-supported IDW" for r in records),
                 fire_days=len(day_features), timed_hotspots=hotspots[-1])
    print(json.dumps(stats), flush=True)


def build_feds(cache, output, boundary):
    atlas = cache / "ab-feds-2026.geojson"
    if not atlas.is_file():
        return
    archive = json.loads(atlas.read_bytes())
    by_time = defaultdict(list)
    for row in archive["features"]:
        p = row["properties"]
        geom = clip(polygonal(project(shape(row["geometry"]), TO_GRID, interleaved=False)), boundary)
        if not geom.is_empty:
            by_time[(p["region"], int(p["fireid"]), p["t"])].append(geom)
    scars = list(read_current(cache, boundary))
    index = STRtree([g for _, g, _, _, _ in scars])
    features = []
    for (region, event, stamp), group in sorted(by_time.items(), key=lambda pair: pair[0][2]):
        geom = polygonal(unary_union(group))
        time = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
        local = time.astimezone(LOCAL)
        matches = []
        for i in index.query(geom, predicate="intersects"):
            fire, scar, start, end, _ = scars[i]
            if (start is None or start <= local.date()) and (end is None or local.date() <= end + timedelta(days=7)):
                matches.append((scar.intersection(geom).area / min(scar.area, geom.area), fire))
        overlap, fire = max(matches, default=(0, ""))
        features.append({"type": "Feature", "geometry": wgs_geometry(geom),
                         "properties": {"feds_event_id": f"{region}-{event}",
                                        "timestamp": time.isoformat().replace("+00:00", "Z"),
                                        "local_time": local.isoformat(),
                                        "alberta_area_ha": round(geom.area / 10_000, 2),
                                        "alberta_fire_match": fire if overlap >= 0.2 else "",
                                        "overlap_of_smaller_pct": round(overlap * 100, 1),
                                        "source": "NASA Fire Events Data Suite", "model_interval_hours": 12}})
    write_geojson(output / "2026" / "alberta-nasa-feds-12h-2026.geojson", features)
    print(json.dumps(dict(feds_snapshots=len(features), feds_events=len({k[:2] for k in by_time}),
                          matched_snapshots=sum(bool(f["properties"]["alberta_fire_match"]) for f in features))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--years", type=int, nargs="+", default=list(range(2020, 2027)))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    raw = json.loads((args.cache / "ab-boundary.geojson").read_bytes())
    boundary = polygonal(project(shape(raw["features"][0]["geometry"]), TO_GRID, interleaved=False))
    prepare(boundary)
    for year in args.years:
        build_year(args.cache, args.output, year, boundary, args.workers)
    if 2026 in args.years:
        build_feds(args.cache, args.output, boundary)


if __name__ == "__main__":
    main()
