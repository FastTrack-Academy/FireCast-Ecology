"""Phase 1 (Step 2): Download Copernicus GLO-90 DEM tiles for Alberta,
reproject onto each fire's exact 90m ESRI:102001 grid, compute terrain layers
(elevation, slope, aspect, hillshade, TPI), cache per-fire grids, and extract
per-12h-step terrain statistics for all 314 fires.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path

from affine import Affine
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
import requests
from scipy.ndimage import uniform_filter

PROJ = Path(__file__).resolve().parents[1]
PARQUET_DIR = PROJ / "data" / "spine" / "alberta-12h-2020-2026"
MANIFEST_PATH = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
DEM_DIR = PROJ / "data" / "raw" / "cop_dem_glo90"
TERRAIN_GRID_DIR = PROJ / "data" / "interim" / "terrain_grids"
OUT_PATH = PROJ / "data" / "interim" / "alberta_12h_terrain.parquet"

CRS = "ESRI:102001"
GLO90_BASE = "https://copernicus-dem-90m.s3.amazonaws.com"


def glo30_to_glo90_tile(tile30: str) -> str:
    return tile30.replace("Copernicus_DSM_COG_10_", "Copernicus_DSM_COG_30_")


def download_tile(tile90: str) -> tuple[str, str]:
    dest = DEM_DIR / f"{tile90}.tif"
    if dest.exists() and dest.stat().st_size > 1000:
        return tile90, "cached"
    url = f"{GLO90_BASE}/{tile90}/{tile90}.tif"
    tmp = dest.with_suffix(".tif.tmp")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code == 404:
                    return tile90, "missing_404"
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return tile90, "downloaded"
        except Exception as exc:
            if attempt == 2:
                return tile90, f"error:{exc}"
    return tile90, "error"


def compute_terrain_arrays(dem_padded: np.ndarray, cell_m: float, pad: int) -> dict[str, np.ndarray]:
    """Compute elevation, slope (deg), aspect (deg), hillshade (0-255), and TPI (m)."""
    dem = dem_padded.astype(np.float64, copy=False)
    # Fill any isolated NaNs with finite median before gradient
    if not np.isfinite(dem).all():
        med = float(np.nanmedian(dem)) if np.isfinite(dem).any() else 0.0
        dem = np.where(np.isfinite(dem), dem, med)

    # Note: axis 0 is North->South (y decreases with row), axis 1 is West->East (x increases with col)
    dz_dy_row, dz_dx = np.gradient(dem, cell_m)
    dz_dy = -dz_dy_row  # true north-up derivative

    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)

    # Compass aspect in degrees clockwise from North [0, 360):
    # Downslope vector is (-dz_dx, -dz_dy)
    aspect_rad = np.arctan2(-dz_dx, -dz_dy)
    aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0

    # Standard GIS hillshade: sun azimuth 315 deg (NW), altitude 45 deg
    zenith_rad = math.radians(90.0 - 45.0)
    azimuth_rad = math.radians(315.0)
    hs = (
        math.cos(zenith_rad) * np.cos(slope_rad)
        + math.sin(zenith_rad) * np.sin(slope_rad) * np.cos(azimuth_rad - np.radians(aspect_deg))
    )
    hillshade = np.clip(hs * 255.0, 0.0, 255.0)

    # Topographic Position Index: elevation minus 5x5 neighborhood mean (~450m window)
    tpi = dem - uniform_filter(dem, size=5, mode="nearest")

    sl = slice(pad, dem.shape[0] - pad)
    sc = slice(pad, dem.shape[1] - pad)
    return {
        "dem": dem[sl, sc].astype(np.float32),
        "slope_deg": slope_deg[sl, sc].astype(np.float32),
        "aspect_deg": aspect_deg[sl, sc].astype(np.float32),
        "hillshade": hillshade[sl, sc].astype(np.float32),
        "tpi_m": tpi[sl, sc].astype(np.float32),
    }


def build_fire_dem(row: pd.Series) -> dict[str, np.ndarray]:
    pad = 2
    cell_m = float(row["cell_size_m"])
    west = float(row["grid_west_m"])
    north = float(row["grid_north_m"])
    width = int(row["grid_width"])
    height = int(row["grid_height"])

    dst_transform = Affine(cell_m, 0.0, west - pad * cell_m, 0.0, -cell_m, north + pad * cell_m)
    dst_shape = (height + 2 * pad, width + 2 * pad)
    dst = np.full(dst_shape, np.nan, dtype=np.float32)

    tiles = [glo30_to_glo90_tile(t) for t in str(row["dem_tiles"]).split(";") if t]
    paths = [DEM_DIR / f"{t}.tif" for t in tiles if (DEM_DIR / f"{t}.tif").exists()]
    if not paths:
        raise FileNotFoundError(f"No DEM tiles found for {row['fire_id']}: {tiles}")

    srcs = [rasterio.open(p) for p in paths]
    try:
        if len(srcs) == 1:
            src_arr = srcs[0].read(1)
            src_transform = srcs[0].transform
            src_crs = srcs[0].crs
            src_nodata = srcs[0].nodata
        else:
            mosaic, src_transform = merge(srcs)
            src_arr = mosaic[0]
            src_crs = srcs[0].crs
            src_nodata = srcs[0].nodata
    finally:
        for s in srcs:
            s.close()

    reproject(
        source=src_arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_transform,
        dst_crs=CRS,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return compute_terrain_arrays(dst, cell_m, pad)


def circular_mean_deg(angles_deg: np.ndarray) -> tuple[float, float, float]:
    rad = np.radians(angles_deg)
    s = float(np.mean(np.sin(rad)))
    c = float(np.mean(np.cos(rad)))
    mean_deg = float((math.degrees(math.atan2(s, c)) + 360.0) % 360.0)
    return mean_deg, s, c


def summarize_cells(arrays: dict[str, np.ndarray], flat_idx: np.ndarray) -> dict[str, float]:
    elev = arrays["dem"].ravel()[flat_idx]
    slope = arrays["slope_deg"].ravel()[flat_idx]
    aspect = arrays["aspect_deg"].ravel()[flat_idx]
    hs = arrays["hillshade"].ravel()[flat_idx]
    tpi = arrays["tpi_m"].ravel()[flat_idx]

    slope_circ, _, _ = circular_mean_deg(slope)
    asp_circ, asp_sin, asp_cos = circular_mean_deg(aspect)
    return {
        "elevation_mean": float(np.mean(elev)),
        "elevation_median": float(np.median(elev)),
        "elevation_std": float(np.std(elev)),
        "slope_mean": float(np.mean(slope)),
        "slope_median": float(np.median(slope)),
        "slope_std": float(np.std(slope)),
        "slope_circular": slope_circ,
        "aspect_mean": float(np.mean(aspect)),
        "aspect_median": float(np.median(aspect)),
        "aspect_circular": asp_circ,
        "aspect_sin_mean": asp_sin,
        "aspect_cos_mean": asp_cos,
        "hillshade_mean": float(np.mean(hs)),
        "hillshade_median": float(np.median(hs)),
        "tpi_mean": float(np.mean(tpi)),
    }


def main() -> None:
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    TERRAIN_GRID_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)
    tiles90 = sorted({
        glo30_to_glo90_tile(t)
        for s in manifest["dem_tiles"].dropna()
        for t in str(s).split(";")
        if t
    })
    print(f"Downloading / verifying {len(tiles90)} Copernicus GLO-90 tiles...", flush=True)
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_tile, t) for t in tiles90]
        for f in as_completed(futs):
            _, status = f.result()
            counts[status] = counts.get(status, 0) + 1
    print(f"DEM tile status: {counts}", flush=True)
    bad = [k for k in counts if k.startswith("error")]
    if bad:
        raise RuntimeError(f"Failed DEM downloads: {counts}")

    manifest_idx = manifest.set_index("fire_id")
    out_rows: list[dict] = []

    for year in range(2020, 2027):
        pq_path = PARQUET_DIR / f"alberta-{year}-12h.parquet"
        df = pq.read_table(
            pq_path, columns=["fire_id", "season", "step", "label_new_cells"]
        ).to_pandas().sort_values(["fire_id", "step"], kind="mergesort")

        for fire_id, g in df.groupby("fire_id", sort=True):
            mrow = manifest_idx.loc[fire_id]
            grid_cache = TERRAIN_GRID_DIR / f"{fire_id}.npz"
            if grid_cache.exists():
                z = np.load(grid_cache)
                arrays = {k: z[k] for k in ("dem", "slope_deg", "aspect_deg", "hillshade", "tpi_m")}
            else:
                arrays = build_fire_dem(mrow)
                np.savez_compressed(grid_cache, **arrays)

            cum_cells: list[np.ndarray] = []
            cum_flat = np.empty(0, dtype=np.int64)
            n_pixels = arrays["dem"].size
            fallback_all = np.arange(n_pixels, dtype=np.int64)

            for r in g.itertuples(index=False):
                new_cells = np.asarray(r.label_new_cells, dtype=np.int64)
                if len(new_cells) > 0:
                    cum_cells.append(new_cells)
                    idx_use = new_cells
                    src_tag = "new_cells"
                else:
                    if cum_cells and len(cum_flat) < sum(len(a) for a in cum_cells):
                        cum_flat = np.unique(np.concatenate(cum_cells))
                    idx_use = cum_flat if len(cum_flat) > 0 else fallback_all
                    src_tag = "cumulative" if len(cum_flat) > 0 else "grid_fallback"

                stats = summarize_cells(arrays, idx_use)
                stats["fire_id"] = fire_id
                stats["season"] = int(r.season)
                stats["step"] = int(r.step)
                stats["terrain_source"] = src_tag
                out_rows.append(stats)

        print(f"Terrain extracted: {year} ({df['fire_id'].nunique()} fires, {len(df):,} steps)", flush=True)

    terrain_df = pd.DataFrame(out_rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    terrain_df.to_parquet(OUT_PATH, index=False)

    print(f"\nSaved: {OUT_PATH}")
    print(f"Shape: {terrain_df.shape}, NaNs: {int(terrain_df.isna().sum().sum())}")
    print(terrain_df[["elevation_mean", "slope_mean", "aspect_circular", "hillshade_mean", "tpi_mean"]].describe().round(2))


if __name__ == "__main__":
    main()
