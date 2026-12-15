"""Phase 2 (Step 3): Compute pixel-level (90m ESRI:102001) Landsat 8/9 C2 L2
burn severity (dNBR, RdNBR), multi-year post-fire vegetation recovery (NDVI
trajectories, recovery ratios, recovery slope), unburned internal fire refugia,
and distance-to-seed-source for all 314 Alberta fires (2020-2026).

Uses Microsoft Planetary Computer STAC + pure-HTTPS COG range reads (60m overview
resampled to our exact 90m ESRI:102001 fire grids).

Outputs:
- data/interim/landsat_grids/{fire_id}.npz
- data/interim/alberta_fires_landsat_ecology.csv
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path
import threading
import time
import warnings

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.warp import Resampling
import requests
from scipy.ndimage import distance_transform_edt

from cog_reader import read_cog_window_to_grid

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

PROJ = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
LANDSAT_GRID_DIR = PROJ / "data" / "interim" / "landsat_grids"
OUT_CSV = PROJ / "data" / "interim" / "alberta_fires_landsat_ecology.csv"

CRS = "ESRI:102001"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
# QA_PIXEL bits to exclude: Fill(0), DilatedCloud(1), Cirrus(2), Cloud(3), CloudShadow(4), Snow(5)
QA_EXCLUDE_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
QA_WATER_BIT = 1 << 7

_TL = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_TL, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "BDC-Alberta-Wildfire-Resilience/1.0"})
        _TL.s = s
    return s


def _get_catalog() -> pystac_client.Client:
    c = getattr(_TL, "cat", None)
    if c is None:
        c = pystac_client.Client.open(STAC_URL)
        _TL.cat = c
    return c


def search_scenes(bbox: list[float], start_date: str, end_date: str, max_cloud: int = 45) -> list:
    cat = _get_catalog()
    for attempt in range(4):
        try:
            search = cat.search(
                collections=["landsat-c2-l2"],
                bbox=bbox,
                datetime=f"{start_date}/{end_date}",
                query={
                    "eo:cloud_cover": {"lt": max_cloud},
                    "platform": {"in": ["landsat-8", "landsat-9"]},
                },
                max_items=60,
            )
            items = list(search.items())
            break
        except Exception:
            if attempt == 3:
                return []
            time.sleep(2.0 * (attempt + 1))

    # Group by WRS-2 (path, row) so large megafires get scenes across ALL intersecting footprints
    by_pr: dict[tuple, list] = defaultdict(list)
    for it in items:
        p = it.properties.get("landsat:wrs_path")
        r = it.properties.get("landsat:wrs_row")
        by_pr[(p, r)].append(it)

    selected = []
    # Round-robin pick lowest-cloud scenes from each path/row (up to 3 per path/row)
    for k in by_pr:
        by_pr[k].sort(key=lambda x: float(x.properties.get("eo:cloud_cover", 100.0)))
    for rank in range(3):
        for k in sorted(by_pr.keys(), key=lambda x: str(x)):
            if rank < len(by_pr[k]):
                selected.append(by_pr[k][rank])
    return selected


def composite_window(
    bbox: list[float],
    start_date: str,
    end_date: str,
    dst_shape: tuple[int, int],
    dst_transform,
    burned_mask: np.ndarray,
    need_nbr: bool = True,
    max_cloud: int = 45,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Build a cloud-masked median NDVI (and optionally NBR) composite on the 90m fire grid."""
    items = search_scenes(bbox, start_date, end_date, max_cloud=max_cloud)
    if not items and max_cloud < 75:
        items = search_scenes(bbox, start_date, end_date, max_cloud=75)
    if not items:
        nan_grid = np.full(dst_shape, np.nan, dtype=np.float32)
        return nan_grid, (nan_grid.copy() if need_nbr else None), 0

    sess = _get_session()
    ndvi_stack: list[np.ndarray] = []
    nbr_stack: list[np.ndarray] = []
    obs_count = np.zeros(dst_shape, dtype=np.int16)
    n_burned = max(int(burned_mask.sum()), 1)

    for item in items:
        signed = planetary_computer.sign(item)
        try:
            qa, ok = read_cog_window_to_grid(
                url=signed.assets["qa_pixel"].href,
                dst_shape=dst_shape,
                dst_transform=dst_transform,
                dst_crs=CRS,
                resampling=Resampling.nearest,
                src_nodata=1,
                dst_nodata=1,
                dst_dtype=np.uint16,
                overview_level=1,
                session=sess,
            )
            if not ok or qa is None:
                continue
            clear = (qa & QA_EXCLUDE_MASK) == 0
            # Skip scene if it adds almost no clear burned pixels
            if int((clear & burned_mask).sum()) < max(1, int(0.02 * n_burned)):
                continue

            nir_dn, ok_n = read_cog_window_to_grid(
                url=signed.assets["nir08"].href,
                dst_shape=dst_shape, dst_transform=dst_transform, dst_crs=CRS,
                resampling=Resampling.bilinear, src_nodata=0, dst_nodata=np.nan,
                dst_dtype=np.float32, overview_level=1, session=sess,
            )
            red_dn, ok_r = read_cog_window_to_grid(
                url=signed.assets["red"].href,
                dst_shape=dst_shape, dst_transform=dst_transform, dst_crs=CRS,
                resampling=Resampling.bilinear, src_nodata=0, dst_nodata=np.nan,
                dst_dtype=np.float32, overview_level=1, session=sess,
            )
            if not (ok_n and ok_r and nir_dn is not None and red_dn is not None):
                continue

            nir = nir_dn * 0.0000275 - 0.2
            red = red_dn * 0.0000275 - 0.2
            valid = clear & np.isfinite(nir) & np.isfinite(red) & (nir > -0.05) & (red > -0.05) & (nir < 1.2) & (red < 1.2)

            denom = nir + red
            valid_ndvi = valid & (np.abs(denom) > 1e-4)
            ndvi = np.full(dst_shape, np.nan, dtype=np.float32)
            ndvi[valid_ndvi] = np.clip((nir[valid_ndvi] - red[valid_ndvi]) / denom[valid_ndvi], -1.0, 1.0)
            ndvi_stack.append(ndvi)
            obs_count += valid_ndvi.astype(np.int16)

            if need_nbr:
                swir_dn, ok_s = read_cog_window_to_grid(
                    url=signed.assets["swir22"].href,
                    dst_shape=dst_shape, dst_transform=dst_transform, dst_crs=CRS,
                    resampling=Resampling.bilinear, src_nodata=0, dst_nodata=np.nan,
                    dst_dtype=np.float32, overview_level=1, session=sess,
                )
                if ok_s and swir_dn is not None:
                    swir = swir_dn * 0.0000275 - 0.2
                    valid_s = valid & np.isfinite(swir) & (swir > -0.05) & (swir < 1.2)
                    denom_nbr = nir + swir
                    valid_nbr = valid_s & (np.abs(denom_nbr) > 1e-4)
                    nbr = np.full(dst_shape, np.nan, dtype=np.float32)
                    nbr[valid_nbr] = np.clip((nir[valid_nbr] - swir[valid_nbr]) / denom_nbr[valid_nbr], -1.0, 1.0)
                    nbr_stack.append(nbr)
        except Exception:
            continue

        # Early stop once >=97% of burned scar has >=2 clear observations
        if len(ndvi_stack) >= 2 and float((obs_count[burned_mask] >= 2).mean()) >= 0.97:
            break

    if not ndvi_stack:
        nan_grid = np.full(dst_shape, np.nan, dtype=np.float32)
        return nan_grid, (nan_grid.copy() if need_nbr else None), 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ndvi_med = np.nanmedian(np.stack(ndvi_stack, axis=0), axis=0).astype(np.float32)
        if need_nbr:
            nbr_med = (
                np.nanmedian(np.stack(nbr_stack, axis=0), axis=0).astype(np.float32)
                if nbr_stack
                else np.full(dst_shape, np.nan, dtype=np.float32)
            )
        else:
            nbr_med = None
    return ndvi_med, nbr_med, len(ndvi_stack)


def summarize_fire(row: pd.Series, arrays: dict[str, np.ndarray], burned_mask: np.ndarray, n_post_years: int) -> dict:
    dnbr = arrays["dnbr"][burned_mask]
    rdnbr = arrays["rdnbr"][burned_mask]
    ndvi_pre = arrays["ndvi_pre"][burned_mask]
    ndvi_post1 = arrays["ndvi_post1"][burned_mask]
    ndvi_y2 = arrays["ndvi_y2"][burned_mask]
    ndvi_latest = arrays["ndvi_latest"][burned_mask]
    rec_y2 = arrays["recovery_ratio_y2"][burned_mask]
    rec_latest = arrays["recovery_ratio_latest"][burned_mask]
    slope = arrays["ndvi_recovery_slope"][burned_mask]
    refug = arrays["is_refugium"][burned_mask]
    dist_seed = arrays["dist_to_seed_source_m"][burned_mask]

    def safe_stat(a: np.ndarray, fn) -> float:
        fin = a[np.isfinite(a)]
        return float(fn(fin)) if len(fin) > 0 else float("nan")

    fin_dnbr = dnbr[np.isfinite(dnbr)]
    n_fin = max(len(fin_dnbr), 1)
    veg_mask = np.isfinite(ndvi_pre) & (ndvi_pre >= 0.30) & np.isfinite(dnbr)
    n_veg = max(int(veg_mask.sum()), 1)

    return {
        "fire_id": str(row["fire_id"]),
        "season": int(row["season"]),
        "n_post_fire_summers": int(n_post_years),
        "landsat_valid_frac": round(float(np.isfinite(dnbr).mean()), 4),
        "nbr_pre_mean": round(safe_stat(arrays["nbr_pre"][burned_mask], np.mean), 4),
        "nbr_post1_mean": round(safe_stat(arrays["nbr_post1"][burned_mask], np.mean), 4),
        "dnbr_mean": round(safe_stat(dnbr, np.mean), 4),
        "dnbr_median": round(safe_stat(dnbr, np.median), 4),
        "dnbr_p90": round(safe_stat(dnbr, lambda x: np.percentile(x, 90)), 4),
        "rdnbr_median": round(safe_stat(rdnbr, np.median), 4),
        # Standard USGS dNBR severity classes (on unscaled [-2, 2] range -> 0.10, 0.27, 0.44, 0.66)
        "sev_frac_unburned": round(float((fin_dnbr < 0.10).sum()) / n_fin, 4),
        "sev_frac_low": round(float(((fin_dnbr >= 0.10) & (fin_dnbr < 0.27)).sum()) / n_fin, 4),
        "sev_frac_mod_low": round(float(((fin_dnbr >= 0.27) & (fin_dnbr < 0.44)).sum()) / n_fin, 4),
        "sev_frac_mod_high": round(float(((fin_dnbr >= 0.44) & (fin_dnbr < 0.66)).sum()) / n_fin, 4),
        "sev_frac_high": round(float((fin_dnbr >= 0.66).sum()) / n_fin, 4),
        "ndvi_pre_mean": round(safe_stat(ndvi_pre, np.mean), 4),
        "ndvi_post1_mean": round(safe_stat(ndvi_post1, np.mean), 4),
        "ndvi_y2_mean": round(safe_stat(ndvi_y2, np.mean), 4),
        "ndvi_latest_mean": round(safe_stat(ndvi_latest, np.mean), 4),
        "ndvi_drop_mean": round(safe_stat(ndvi_pre - ndvi_post1, np.mean), 4),
        "recovery_ratio_y2_median": round(safe_stat(rec_y2, np.median), 4),
        "recovery_ratio_latest_median": round(safe_stat(rec_latest, np.median), 4),
        "ndvi_recovery_slope_mean": round(safe_stat(slope, np.mean), 5),
        "refugia_frac_of_vegetated": round(float(refug[veg_mask].sum()) / n_veg, 4),
        "refugia_area_ha": round(float(refug.sum()) * 0.81, 2),
        "dist_to_seed_source_mean_m": round(safe_stat(dist_seed, np.mean), 1),
        "dist_to_seed_source_p90_m": round(safe_stat(dist_seed, lambda x: np.percentile(x, 90)), 1),
    }


def process_fire(row: pd.Series) -> dict:
    fire_id = str(row["fire_id"])
    season = int(row["season"])
    grid_path = LANDSAT_GRID_DIR / f"{fire_id}.npz"

    rpath = Path(row["raster_path"])
    with rasterio.open(rpath if rpath.is_absolute() else PROJ / rpath) as src:
        burned_mask = src.read(1) > 0
        affine = src.transform
        h, w = burned_mask.shape
        cell_m = abs(float(affine.a))

    n_post_years = max(0, 2026 - season)

    if grid_path.exists():
        z = np.load(grid_path)
        arrays = {k: z[k] for k in z.files}
        return summarize_fire(row, arrays, burned_mask, n_post_years)

    bbox = [
        float(row["min_lon"]) - 0.02,
        float(row["min_lat"]) - 0.02,
        float(row["max_lon"]) + 0.02,
        float(row["max_lat"]) + 0.02,
    ]

    # 1) Pre-fire summer (Y-1, filling any remaining NaN pixels from Y-2)
    ndvi_pre, nbr_pre, _ = composite_window(
        bbox, f"{season - 1}-06-20", f"{season - 1}-09-10", (h, w), affine, burned_mask, need_nbr=True
    )
    if float(np.isfinite(nbr_pre[burned_mask]).mean()) < 0.92:
        ndvi_pre2, nbr_pre2, _ = composite_window(
            bbox, f"{season - 2}-06-20", f"{season - 2}-09-10", (h, w), affine, burned_mask, need_nbr=True
        )
        ndvi_pre = np.where(np.isfinite(ndvi_pre), ndvi_pre, ndvi_pre2)
        nbr_pre = np.where(np.isfinite(nbr_pre), nbr_pre, nbr_pre2)

    # 2) Post-fire Year +1 (extended assessment for 2020-2025; immediate late-2026 for 2026 provisional)
    if season <= 2025:
        ndvi_post1, nbr_post1, _ = composite_window(
            bbox, f"{season + 1}-06-20", f"{season + 1}-09-10", (h, w), affine, burned_mask, need_nbr=True
        )
    else:
        end_dt = pd.Timestamp(row["end_utc"]).tz_convert("UTC") + timedelta(days=2)
        start_str = max(end_dt, pd.Timestamp("2026-07-01", tz="UTC")).strftime("%Y-%m-%d")
        ndvi_post1, nbr_post1, _ = composite_window(
            bbox, start_str, "2026-10-25", (h, w), affine, burned_mask, need_nbr=True, max_cloud=60
        )

    # 3) Multi-year post-fire NDVI trajectories (Y+2 .. 2026)
    post_ndvi_by_offset: dict[int, np.ndarray] = {}
    if season <= 2025:
        post_ndvi_by_offset[1] = ndvi_post1
        for yr in range(season + 2, 2027):
            ndvi_yr, _, _ = composite_window(
                bbox, f"{yr}-06-20", f"{yr}-09-10", (h, w), affine, burned_mask, need_nbr=False
            )
            post_ndvi_by_offset[yr - season] = ndvi_yr

    # Burn severity
    dnbr = (nbr_pre - nbr_post1).astype(np.float32)
    rdnbr = np.full((h, w), np.nan, dtype=np.float32)
    valid_rd = np.isfinite(dnbr) & np.isfinite(nbr_pre)
    rdnbr[valid_rd] = dnbr[valid_rd] / np.sqrt(np.maximum(np.abs(nbr_pre[valid_rd]), 0.001))

    # Recovery metrics
    ndvi_drop = ndvi_pre - ndvi_post1
    ndvi_y2 = post_ndvi_by_offset.get(2, np.full((h, w), np.nan, dtype=np.float32))
    latest_off = max(post_ndvi_by_offset.keys()) if post_ndvi_by_offset else 0
    ndvi_latest = post_ndvi_by_offset.get(latest_off, ndvi_post1)

    rec_y2 = np.full((h, w), np.nan, dtype=np.float32)
    valid_rec2 = np.isfinite(ndvi_y2) & np.isfinite(ndvi_post1) & np.isfinite(ndvi_drop) & (ndvi_drop >= 0.05)
    rec_y2[valid_rec2] = np.clip((ndvi_y2[valid_rec2] - ndvi_post1[valid_rec2]) / ndvi_drop[valid_rec2], -1.0, 2.5)

    rec_latest = np.full((h, w), np.nan, dtype=np.float32)
    if latest_off >= 2:
        valid_recl = np.isfinite(ndvi_latest) & np.isfinite(ndvi_post1) & np.isfinite(ndvi_drop) & (ndvi_drop >= 0.05)
        rec_latest[valid_recl] = np.clip((ndvi_latest[valid_recl] - ndvi_post1[valid_recl]) / ndvi_drop[valid_recl], -1.0, 2.5)

    # Pixel-wise OLS slope of post-fire NDVI over years [1 .. latest_off] (when >=2 post-fire summers)
    ndvi_slope = np.full((h, w), np.nan, dtype=np.float32)
    if len(post_ndvi_by_offset) >= 2:
        offs = sorted(post_ndvi_by_offset.keys())
        t_vec = np.array(offs, dtype=np.float32)[:, None, None]  # (K, 1, 1)
        y_stack = np.stack([post_ndvi_by_offset[k] for k in offs], axis=0)  # (K, H, W)
        valid_mask = np.isfinite(y_stack)
        n_obs = valid_mask.sum(axis=0)
        y_zero = np.where(valid_mask, y_stack, 0.0)
        t_zero = np.where(valid_mask, t_vec, 0.0)
        sum_t = t_zero.sum(axis=0)
        sum_y = y_zero.sum(axis=0)
        sum_tt = (t_zero * t_zero).sum(axis=0)
        sum_ty = (t_zero * y_zero).sum(axis=0)
        denom = n_obs * sum_tt - sum_t * sum_t
        good = (n_obs >= 2) & (denom > 1e-6)
        ndvi_slope[good] = ((n_obs[good] * sum_ty[good] - sum_t[good] * sum_y[good]) / denom[good]).astype(np.float32)

    # Unburned internal fire refugia: inside scar, pre-fire vegetated, low dNBR, still green post-fire
    is_refugium = (
        burned_mask
        & np.isfinite(dnbr) & (dnbr < 0.10)
        & np.isfinite(ndvi_pre) & (ndvi_pre >= 0.30)
        & np.isfinite(ndvi_post1) & (ndvi_post1 >= 0.30)
    ).astype(np.uint8)

    # Distance to nearest live seed source (outside burned scar OR internal unburned refugium)
    seed_source = (~burned_mask) | (is_refugium == 1)
    # Pad by 1 pixel of unburned outside the bounding box so edge-touching scar pixels have true boundary distance
    seed_padded = np.pad(seed_source, 1, mode="constant", constant_values=True)
    dist_seed_m = (distance_transform_edt(~seed_padded)[1:-1, 1:-1] * cell_m).astype(np.float32)

    arrays = {
        "nbr_pre": nbr_pre.astype(np.float32),
        "nbr_post1": nbr_post1.astype(np.float32),
        "dnbr": dnbr,
        "rdnbr": rdnbr,
        "ndvi_pre": ndvi_pre.astype(np.float32),
        "ndvi_post1": ndvi_post1.astype(np.float32),
        "ndvi_y2": ndvi_y2.astype(np.float32),
        "ndvi_latest": ndvi_latest.astype(np.float32),
        "recovery_ratio_y2": rec_y2,
        "recovery_ratio_latest": rec_latest,
        "ndvi_recovery_slope": ndvi_slope,
        "is_refugium": is_refugium,
        "dist_to_seed_source_m": dist_seed_m,
    }
    np.savez_compressed(grid_path, **arrays)
    return summarize_fire(row, arrays, burned_mask, n_post_years)


def main() -> None:
    LANDSAT_GRID_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    rows_in = [r for _, r in manifest.iterrows()]
    results = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(process_fire, r): r["fire_id"] for r in rows_in}
        for idx, fut in enumerate(as_completed(futs), 1):
            fid = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"  [ERROR] {fid}: {exc}", flush=True)
            if idx % 15 == 0 or idx == len(rows_in):
                print(f"Landsat progress: {idx}/{len(rows_in)} fires ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(results).sort_values(["season", "fire_id"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved: {OUT_CSV} ({len(df)} fires)")
    print(df[["landsat_valid_frac", "dnbr_median", "sev_frac_high", "recovery_ratio_y2_median", "refugia_frac_of_vegetated"]].describe().round(3))


if __name__ == "__main__":
    main()
