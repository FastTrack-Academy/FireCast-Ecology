"""Phase 2 (Step 2): Extract pre-fire 2020 Land Cover of Canada (NRCan NALCMS 30m)
onto every Alberta fire's exact 90m ESRI:102001 grid via direct COG HTTP range reads.

Outputs:
- data/interim/landcover_grids/{fire_id}.npz  (uint8 modal NALCMS class on 90m grid)
- data/interim/alberta_fires_landcover.csv    (fire-level land-cover composition)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time

from affine import Affine
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling
import requests

from cog_reader import read_cog_window_to_grid

PROJ = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
LC_GRID_DIR = PROJ / "data" / "interim" / "landcover_grids"
OUT_CSV = PROJ / "data" / "interim" / "alberta_fires_landcover.csv"

CRS = "ESRI:102001"
LC_URL = "https://datacube-prod-data-public.s3.ca-central-1.amazonaws.com/store/land/landcover/landcover-2020-classification.tif"

# Official NRCan / NALCMS 2020 class definitions
NALCMS_GROUPS = {
    "conifer": {1, 2},          # Temperate/sub-polar & taiga needleleaf forest
    "broadleaf": {5},           # Temperate/sub-polar broadleaf deciduous forest
    "mixedwood": {6},           # Mixed forest
    "wetland": {14},            # Wetland / boreal peatland
    "shrub_grass": {8, 10, 11, 12},
    "cropland": {15},
    "barren_urban": {13, 16, 17, 19},
    "water": {18},
}

_TL = threading.local()


def _session() -> requests.Session:
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "BDC-Alberta-Wildfire-Resilience/1.0"})
        _TL.s = s
    return s


def process_fire(row: pd.Series) -> dict:
    fire_id = str(row["fire_id"])
    grid_path = LC_GRID_DIR / f"{fire_id}.npz"

    rpath = Path(row["raster_path"])
    with rasterio.open(rpath if rpath.is_absolute() else PROJ / rpath) as src:
        burned_mask = src.read(1) > 0
        affine = src.transform
        h, w = burned_mask.shape

    if grid_path.exists():
        lc = np.load(grid_path)["landcover"]
    else:
        lc, ok = read_cog_window_to_grid(
            url=LC_URL,
            dst_shape=(h, w),
            dst_transform=affine,
            dst_crs=CRS,
            resampling=Resampling.mode,
            src_crs_override="EPSG:3979",
            src_nodata=0,
            dst_nodata=0,
            dst_dtype=np.uint8,
            session=_session(),
        )
        if not ok or lc is None:
            lc = np.zeros((h, w), dtype=np.uint8)
        np.savez_compressed(grid_path, landcover=lc)

    vals = lc[burned_mask]
    n_tot = max(int(len(vals)), 1)
    valid = vals[vals > 0]
    n_valid = max(int(len(valid)), 1)

    rec: dict = {
        "fire_id": fire_id,
        "season": int(row["season"]),
        "burned_pixels_90m": int(len(vals)),
        "lc_valid_frac": round(len(valid) / n_tot, 4),
    }

    best_grp = "unknown"
    best_frac = -1.0
    for grp, codes in NALCMS_GROUPS.items():
        frac = float(np.isin(valid, list(codes)).sum()) / n_valid
        rec[f"lc_frac_{grp}"] = round(frac, 4)
        if frac > best_frac:
            best_frac = frac
            best_grp = grp

    rec["lc_frac_forest_total"] = round(
        rec["lc_frac_conifer"] + rec["lc_frac_broadleaf"] + rec["lc_frac_mixedwood"], 4
    )
    rec["lc_dominant_group"] = best_grp
    return rec


def main() -> None:
    LC_GRID_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    rows_in = [r for _, r in manifest.iterrows()]
    results = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(process_fire, r) for r in rows_in]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 25 == 0 or idx == len(rows_in):
                print(f"Land cover progress: {idx}/{len(rows_in)} fires ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(results).sort_values(["season", "fire_id"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved: {OUT_CSV} ({len(df)} fires)")
    print("Dominant pre-fire land-cover distribution across the 314 Alberta fires:")
    print(df["lc_dominant_group"].value_counts().to_string())
    print("\nArea-weighted land-cover means across all burned pixels:")
    w = df["burned_pixels_90m"].to_numpy(dtype=float)
    for col in ["lc_frac_conifer", "lc_frac_broadleaf", "lc_frac_mixedwood", "lc_frac_wetland", "lc_frac_shrub_grass"]:
        print(f"  {col}: {np.average(df[col], weights=w):.1%}")


if __name__ == "__main__":
    main()
