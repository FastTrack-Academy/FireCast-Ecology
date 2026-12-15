"""Phase 1 (Step 1): Extract exact 12-hour geometry, perimeter, centroid, and
progression-delta features from the 2020-2026 Alberta 90m fire grids.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Transformer

PROJ = Path(__file__).resolve().parents[1]
PARQUET_DIR = PROJ / "data" / "spine" / "alberta-12h-2020-2026"
OUT_PATH = PROJ / "data" / "interim" / "alberta_12h_geometry.parquet"

CRS = "ESRI:102001"
TO_WGS = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def grid_perimeter_m(mask: np.ndarray, cell_m: float) -> float:
    """Compute exact 4-connected pixel-boundary perimeter in meters."""
    if not mask.any():
        return 0.0
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    horiz = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    vert = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    return float((horiz + vert) * cell_m)


def process_fire(g: pd.DataFrame) -> list[dict]:
    first = g.iloc[0]
    cell_m = float(first["cell_size_m"])
    cell_area_m2 = cell_m * cell_m
    west = float(first["grid_west_m"])
    north = float(first["grid_north_m"])
    width = int(first["grid_width"])
    height = int(first["grid_height"])
    start_ts = first["step_start_utc"]

    mask = np.zeros((height, width), dtype=bool)
    sum_x = 0.0
    sum_y = 0.0
    n_cum = 0

    prev_area_m2 = 0.0
    prev_perim_m = 0.0
    prev_cx = np.nan
    prev_cy = np.nan

    out = []
    for row in g.itertuples(index=False):
        new_cells = np.asarray(row.label_new_cells, dtype=np.int64)
        n_new = int(len(new_cells))

        if n_new > 0:
            rows_idx = new_cells // width
            cols_idx = new_cells % width
            # Guard against any duplicate cell indices across steps
            fresh = ~mask[rows_idx, cols_idx]
            rows_idx = rows_idx[fresh]
            cols_idx = cols_idx[fresh]
            n_added = int(len(rows_idx))
            if n_added > 0:
                mask[rows_idx, cols_idx] = True
                xs = west + (cols_idx + 0.5) * cell_m
                ys = north - (rows_idx + 0.5) * cell_m
                active_cx = float(xs.mean())
                active_cy = float(ys.mean())
                sum_x += float(xs.sum())
                sum_y += float(ys.sum())
                n_cum += n_added
            else:
                active_cx = np.nan
                active_cy = np.nan
        else:
            n_added = 0
            active_cx = np.nan
            active_cy = np.nan

        area_m2 = float(n_cum * cell_area_m2)
        area_ha = area_m2 / 10_000.0
        delta_area_m2 = area_m2 - prev_area_m2
        delta_area_ha = delta_area_m2 / 10_000.0

        # Perimeter only changes when new cells are added
        perim_m = grid_perimeter_m(mask, cell_m) if n_added > 0 else prev_perim_m
        delta_perim_m = perim_m - prev_perim_m

        if n_cum > 0:
            cx = sum_x / n_cum
            cy = sum_y / n_cum
            shape_complexity = perim_m / (2.0 * math.sqrt(math.pi * area_m2))
        else:
            cx = west + 0.5 * width * cell_m
            cy = north - 0.5 * height * cell_m
            shape_complexity = 1.0

        if math.isnan(active_cx):
            active_cx, active_cy = cx, cy

        if math.isnan(prev_cx):
            delta_cx = 0.0
            delta_cy = 0.0
            centroid_shift_m = 0.0
            front_advance_m = 0.0
        else:
            delta_cx = cx - prev_cx
            delta_cy = cy - prev_cy
            centroid_shift_m = math.hypot(delta_cx, delta_cy)
            front_advance_m = math.hypot(active_cx - prev_cx, active_cy - prev_cy) if n_added > 0 else 0.0

        prev_area_ha = prev_area_m2 / 10_000.0
        rel_growth = delta_area_ha / (prev_area_ha + 1.0)
        hs_count = int(row.hotspot_count)
        hs_density = hs_count / (area_ha / 100.0 + 0.1)

        step_start = row.step_start_utc
        # Alberta MDT = UTC-6: [12:00, 24:00) UTC is 06:00-18:00 MDT (daytime burning window)
        is_daytime_ab = int(step_start.hour == 12)
        hours_since_start = (step_start - start_ts).total_seconds() / 3600.0

        out.append({
            "fire_id": row.fire_id,
            "season": int(row.season),
            "step": int(row.step),
            "step_start_utc": step_start,
            "step_end_utc": row.step_end_utc,
            "method": row.method,
            "provisional": bool(row.provisional),
            "day_of_year": int(step_start.timetuple().tm_yday),
            "utc_hour": int(step_start.hour),
            "is_daytime_ab": is_daytime_ab,
            "hours_since_start": float(hours_since_start),
            "n_new_cells": n_added,
            "n_cum_cells": n_cum,
            "area_m2": area_m2,
            "area_ha": area_ha,
            "delta_area": delta_area_m2,
            "delta_area_ha": delta_area_ha,
            "log1p_delta_area_ha": math.log1p(max(delta_area_ha, 0.0)),
            "relative_growth_rate": rel_growth,
            "perimeter_m": perim_m,
            "delta_perimeter": delta_perim_m,
            "shape_complexity": shape_complexity,
            "centroid_x": cx,
            "centroid_y": cy,
            "active_cx": active_cx,
            "active_cy": active_cy,
            "delta_cx": delta_cx,
            "delta_cy": delta_cy,
            "centroid_shift_m": centroid_shift_m,
            "front_advance_m": front_advance_m,
            "hotspot_count": hs_count,
            "hotspot_count_modis": int(row.hotspot_count_modis),
            "hotspot_count_viirs": int(row.hotspot_count_viirs),
            "hotspot_count_nrt": int(row.hotspot_count_nrt),
            "has_hotspot": int(bool(row.has_hotspot)),
            "hotspot_density_per_100ha": hs_density,
        })

        prev_area_m2 = area_m2
        prev_perim_m = perim_m
        prev_cx = cx
        prev_cy = cy

    return out


def main() -> None:
    all_rows: list[dict] = []
    for year in range(2020, 2027):
        pq_path = PARQUET_DIR / f"alberta-{year}-12h.parquet"
        df = pq.read_table(pq_path).to_pandas()
        df = df.sort_values(["fire_id", "step"], kind="mergesort")
        for _, g in df.groupby("fire_id", sort=True):
            all_rows.extend(process_fire(g))
        print(f"Geometry extracted: {year} ({df['fire_id'].nunique()} fires, {len(df):,} steps)", flush=True)

    geom_df = pd.DataFrame(all_rows)
    lons, lats = TO_WGS.transform(geom_df["centroid_x"].to_numpy(), geom_df["centroid_y"].to_numpy())
    geom_df["centroid_lon"] = np.round(lons, 5)
    geom_df["centroid_lat"] = np.round(lats, 5)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    geom_df.to_parquet(OUT_PATH, index=False)

    print(f"\nSaved: {OUT_PATH}")
    print(f"Shape: {geom_df.shape}, NaNs: {int(geom_df.isna().sum().sum())}")
    print(geom_df[["delta_area_ha", "perimeter_m", "shape_complexity", "centroid_shift_m", "hotspot_count"]].describe().round(2))


if __name__ == "__main__":
    main()
