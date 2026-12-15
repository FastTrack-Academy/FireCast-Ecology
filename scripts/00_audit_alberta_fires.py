"""Phase 1 (Step 0): Audit the 2020-2026 Alberta 12-hour wildfire dataset
and build a canonical fire-level manifest for downstream feature pipelines.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer

PROJ = Path(__file__).resolve().parents[1]
PARQUET_DIR = PROJ / "data" / "spine" / "alberta-12h-2020-2026"
DAILY_DIR = PROJ / "data" / "spine" / "alberta-2020-2026"
OUT_MANIFEST = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
OUT_SUMMARY = PROJ / "data" / "interim" / "phase1_audit_summary.json"

CRS = "ESRI:102001"
TO_WGS = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def tile_names_for_bbox(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> list[str]:
    """Return Copernicus GLO-30 1x1 deg tile IDs covering the WGS84 bbox (with small buffer)."""
    buf = 0.02
    lat_lo = math.floor(min_lat - buf)
    lat_hi = math.floor(max_lat + buf)
    lon_lo = math.floor(min_lon - buf)
    lon_hi = math.floor(max_lon + buf)
    tiles = []
    for lat in range(lat_lo, lat_hi + 1):
        ns = f"N{lat:02d}" if lat >= 0 else f"S{abs(lat):02d}"
        for lon in range(lon_lo, lon_hi + 1):
            ew = f"E{lon:03d}" if lon >= 0 else f"W{abs(lon):03d}"
            tiles.append(f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM")
    return tiles


def main() -> None:
    rows = []
    all_tiles: set[str] = set()
    season_stats = []

    for year in range(2020, 2027):
        pq_path = PARQUET_DIR / f"alberta-{year}-12h.parquet"
        cat_path = DAILY_DIR / str(year) / f"alberta-fire-catalog-{year}.csv"
        cat = pd.read_csv(cat_path).set_index("fire_id")

        # Read scalar columns only (fast!)
        cols = [
            "fire_id", "season", "step", "step_start_utc", "step_end_utc",
            "method", "scar_source", "provisional", "grid_crs", "cell_size_m",
            "grid_west_m", "grid_north_m", "grid_width", "grid_height",
            "label_new_area_ha", "label_cumulative_area_ha",
            "hotspot_count", "hotspot_count_modis", "hotspot_count_viirs",
            "hotspot_count_nrt", "has_hotspot",
        ]
        df = pq.read_table(pq_path, columns=cols).to_pandas()

        season_stats.append({
            "season": year,
            "n_fires": int(df["fire_id"].nunique()),
            "n_steps_12h": int(len(df)),
            "steps_with_growth": int((df["label_new_area_ha"] > 0).sum()),
            "steps_with_hotspot": int(df["has_hotspot"].sum()),
            "total_final_area_ha": round(float(df.groupby("fire_id")["label_cumulative_area_ha"].max().sum()), 2),
        })

        for fire_id, g in df.groupby("fire_id", sort=True):
            first = g.iloc[0]
            last = g.iloc[-1]
            cell_m = int(first["cell_size_m"])
            west = float(first["grid_west_m"])
            north = float(first["grid_north_m"])
            width = int(first["grid_width"])
            height = int(first["grid_height"])
            east = west + width * cell_m
            south = north - height * cell_m

            # Transform all 4 corners + center to WGS84 for accurate bbox
            xs = np.array([west, east, west, east, 0.5 * (west + east)])
            ys = np.array([south, south, north, north, 0.5 * (south + north)])
            lons, lats = TO_WGS.transform(xs, ys)
            min_lon, max_lon = float(lons[:4].min()), float(lons[:4].max())
            min_lat, max_lat = float(lats[:4].min()), float(lats[:4].max())
            c_lon, c_lat = float(lons[4]), float(lats[4])

            tiles = tile_names_for_bbox(min_lon, min_lat, max_lon, max_lat)
            all_tiles.update(tiles)

            raster_rel = str(cat.loc[fire_id, "raster"]) if fire_id in cat.index else ""
            raster_abs = DAILY_DIR / str(year) / raster_rel
            raster_rel_repo = f"data/spine/alberta-2020-2026/{year}/{raster_rel}"
            scar_area_ha = float(cat.loc[fire_id, "scar_area_ha"]) if fire_id in cat.index else float(g["label_cumulative_area_ha"].max())

            rows.append({
                "fire_id": fire_id,
                "season": int(year),
                "method": str(first["method"]),
                "scar_source": str(first["scar_source"]),
                "provisional": bool(first["provisional"]),
                "n_steps_12h": int(len(g)),
                "steps_with_growth": int((g["label_new_area_ha"] > 0).sum()),
                "steps_with_hotspot": int(g["has_hotspot"].sum()),
                "start_utc": first["step_start_utc"].isoformat(),
                "end_utc": last["step_end_utc"].isoformat(),
                "duration_days": round(len(g) / 2.0, 1),
                "scar_area_ha": round(scar_area_ha, 2),
                "grid_final_area_ha": round(float(g["label_cumulative_area_ha"].max()), 2),
                "total_hotspots": int(g["hotspot_count"].sum()),
                "centroid_lon": round(c_lon, 5),
                "centroid_lat": round(c_lat, 5),
                "min_lon": round(min_lon, 5),
                "min_lat": round(min_lat, 5),
                "max_lon": round(max_lon, 5),
                "max_lat": round(max_lat, 5),
                "grid_west_m": int(first["grid_west_m"]),
                "grid_north_m": int(first["grid_north_m"]),
                "grid_width": width,
                "grid_height": height,
                "cell_size_m": cell_m,
                "dem_tiles": ";".join(tiles),
                "raster_exists": raster_abs.exists(),
                "raster_path": raster_rel_repo,
            })

    manifest = pd.DataFrame(rows)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_MANIFEST, index=False)

    summary = {
        "total_fires": int(len(manifest)),
        "total_steps_12h": int(manifest["n_steps_12h"].sum()),
        "total_grid_area_ha": round(float(manifest["grid_final_area_ha"].sum()), 2),
        "all_rasters_present": bool(manifest["raster_exists"].all()),
        "unique_copernicus_dem_tiles": len(all_tiles),
        "dem_tiles_list": sorted(all_tiles),
        "bbox_wgs84": {
            "min_lon": round(float(manifest["min_lon"].min()), 4),
            "min_lat": round(float(manifest["min_lat"].min()), 4),
            "max_lon": round(float(manifest["max_lon"].max()), 4),
            "max_lat": round(float(manifest["max_lat"].max()), 4),
        },
        "step_count_quantiles": {
            k: float(v) for k, v in manifest["n_steps_12h"].quantile([0.0, 0.25, 0.5, 0.75, 0.95, 1.0]).items()
        },
        "max_grid_pixels": int((manifest["grid_width"] * manifest["grid_height"]).max()),
        "seasons": season_stats,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Manifest saved: {OUT_MANIFEST} ({len(manifest)} fires, {summary['total_steps_12h']:,} 12h steps)")
    print(f"All rasters present: {summary['all_rasters_present']}")
    print(f"Unique Copernicus GLO-30 1x1 deg tiles needed: {summary['unique_copernicus_dem_tiles']}")
    print(f"Alberta fire bbox (WGS84): {summary['bbox_wgs84']}")
    print("\nSeason breakdown:")
    print(pd.DataFrame(season_stats).to_string(index=False))


if __name__ == "__main__":
    main()
