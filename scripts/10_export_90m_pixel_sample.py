"""Phase 2 Bonus (Student Handover Ready): Build a lightweight, stratified
90m burned-pixel dataset across all 314 Alberta fires (2020-2026) fusing:
  - 12-hour arrival step (step_12h) from data/spine/alberta-12h-2020-2026/
  - Terrain (elevation, slope, northness, eastness, TPI)
  - Pre-fire NRCan 2020 Land Cover class
  - Landsat 8/9 dNBR, RdNBR, pre/post NDVI, multi-year recovery, refugium flag, seed distance
  - Biodiversity masks (Boreal Caribou, 2020 industrial footprint, CPCAD Parks, SARA CritHab, Natural Region)

This compact Parquet (~7-9 MB) sits directly in data/processed/ so students who
clone the GitHub repository can immediately run Phase 3 (1-line join of decoded
HMM states on [fire_id, step_12h]) and Phase 4 (GroupKFold XGBoost + SHAP + BRPI)
without needing to download the 1.2 GB raw satellite/DEM caches.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJ = Path(__file__).resolve().parents[1]
SPINE_12H = PROJ / "data" / "spine" / "alberta-12h-2020-2026"
INTERIM = PROJ / "data" / "interim"
OUT_PARQUET = PROJ / "data" / "processed" / "alberta_90m_pixel_sample_2020_2026.parquet"

TARGET_TOTAL_PIXELS = 250_000
MIN_PER_FIRE = 150
MAX_PER_FIRE = 3_500
SEED = 2026


def main() -> None:
    rng = np.random.default_rng(SEED)
    manifest = pd.read_csv(INTERIM / "alberta_fires_manifest.csv").set_index("fire_id")

    # Allocate stratified sample size proportional to sqrt(burned_area) so every
    # fire (from small foothills fires to 300k-ha boreal megafires) is well represented
    weights = np.sqrt(np.maximum(manifest["grid_final_area_ha"].to_numpy(dtype=float), 1.0))
    raw_quota = TARGET_TOTAL_PIXELS * (weights / weights.sum())
    quotas = np.clip(np.round(raw_quota).astype(int), MIN_PER_FIRE, MAX_PER_FIRE)
    quota_by_fire = dict(zip(manifest.index, quotas))

    chunks: list[pd.DataFrame] = []
    for year in range(2020, 2027):
        df12 = pq.read_table(
            SPINE_12H / f"alberta-{year}-12h.parquet",
            columns=["fire_id", "season", "step", "grid_width", "grid_height", "label_new_cells"],
        ).to_pandas().sort_values(["fire_id", "step"], kind="mergesort")

        for fire_id, g in df12.groupby("fire_id", sort=True):
            h = int(g["grid_height"].iloc[0])
            w = int(g["grid_width"].iloc[0])
            n_tot = h * w

            # Build arrival step lookup (-1 = unburned)
            arrival_step = np.full(n_tot, -1, dtype=np.int16)
            for r in g.itertuples(index=False):
                cells = np.asarray(r.label_new_cells, dtype=np.int64)
                if len(cells) > 0:
                    fresh = arrival_step[cells] < 0
                    arrival_step[cells[fresh]] = int(r.step)

            burned_flat = np.flatnonzero(arrival_step >= 0)
            if len(burned_flat) == 0:
                continue

            q = min(int(quota_by_fire.get(fire_id, 500)), len(burned_flat))
            chosen = np.sort(rng.choice(burned_flat, size=q, replace=False)) if q < len(burned_flat) else burned_flat
            pixel_weight = float(len(burned_flat)) / float(len(chosen))

            terr = np.load(INTERIM / "terrain_grids" / f"{fire_id}.npz")
            lc = np.load(INTERIM / "landcover_grids" / f"{fire_id}.npz")["landcover"].ravel()
            ls = np.load(INTERIM / "landsat_grids" / f"{fire_id}.npz")
            bio = np.load(INTERIM / "biodiversity_grids" / f"{fire_id}.npz")

            asp_rad = np.radians(terr["aspect_deg"].ravel()[chosen].astype(np.float32))
            rows_idx = (chosen // w).astype(np.int16)
            cols_idx = (chosen % w).astype(np.int16)

            chunks.append(pd.DataFrame({
                "fire_id": fire_id,
                "season": np.int16(year),
                "step": arrival_step[chosen],
                "row": rows_idx,
                "col": cols_idx,
                "sample_weight_pixels": np.float32(pixel_weight),
                "elevation_m": terr["dem"].ravel()[chosen].astype(np.float32),
                "slope_deg": terr["slope_deg"].ravel()[chosen].astype(np.float32),
                "northness": np.cos(asp_rad).astype(np.float32),
                "eastness": np.sin(asp_rad).astype(np.float32),
                "tpi_m": terr["tpi_m"].ravel()[chosen].astype(np.float32),
                "landcover_2020": lc[chosen].astype(np.uint8),
                "ndvi_pre": ls["ndvi_pre"].ravel()[chosen].astype(np.float32),
                "dnbr": ls["dnbr"].ravel()[chosen].astype(np.float32),
                "rdnbr": ls["rdnbr"].ravel()[chosen].astype(np.float32),
                "ndvi_post1": ls["ndvi_post1"].ravel()[chosen].astype(np.float32),
                "ndvi_y2": ls["ndvi_y2"].ravel()[chosen].astype(np.float32),
                "ndvi_latest": ls["ndvi_latest"].ravel()[chosen].astype(np.float32),
                "recovery_ratio_y2": ls["recovery_ratio_y2"].ravel()[chosen].astype(np.float32),
                "recovery_ratio_latest": ls["recovery_ratio_latest"].ravel()[chosen].astype(np.float32),
                "ndvi_recovery_slope": ls["ndvi_recovery_slope"].ravel()[chosen].astype(np.float32),
                "is_refugium": ls["is_refugium"].ravel()[chosen].astype(np.uint8),
                "dist_to_seed_source_m": ls["dist_to_seed_source_m"].ravel()[chosen].astype(np.float32),
                "caribou_mask": bio["caribou_mask"].ravel()[chosen].astype(np.uint8),
                "caribou_anthro2020_mask": bio["caribou_anthro2020_mask"].ravel()[chosen].astype(np.uint8),
                "protected_mask": bio["protected_mask"].ravel()[chosen].astype(np.uint8),
                "sara_crithab_mask": bio["sara_crithab_mask"].ravel()[chosen].astype(np.uint8),
                "nat_region_id": bio["nat_region_id"].ravel()[chosen].astype(np.uint8),
            }))

    out_df = pd.concat(chunks, ignore_index=True)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False, compression="zstd")
    size_mb = OUT_PARQUET.stat().st_size / 1e6
    print(f"Saved stratified 90m pixel sample: {OUT_PARQUET.name}")
    print(f"  Rows: {len(out_df):,} across {out_df['fire_id'].nunique()} fires | Size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
