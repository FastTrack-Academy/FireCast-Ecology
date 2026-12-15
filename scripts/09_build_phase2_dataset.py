"""Phase 2 (Step 5): Merge fire manifest + NRCan 2020 Land Cover + Landsat 8/9
burn severity / multi-year NDVI recovery / fire refugia + ECCC/Alberta
biodiversity overlays into the master Phase 2 ecological & biodiversity dataset,
and produce a complete Phase 2 data quality report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
INTERIM = PROJ / "data" / "interim"
PROCESSED = PROJ / "data" / "processed"

MANIFEST_PATH = INTERIM / "alberta_fires_manifest.csv"
LC_PATH = INTERIM / "alberta_fires_landcover.csv"
LS_PATH = INTERIM / "alberta_fires_landsat_ecology.csv"
BIO_PATH = INTERIM / "alberta_fires_biodiversity.csv"
HERD_PATH = PROCESSED / "alberta_caribou_herd_disturbance_2020_2026.csv"

OUT_PARQUET = PROCESSED / "alberta_fires_ecology_biodiversity_2020_2026.parquet"
OUT_CSV = PROCESSED / "alberta_fires_ecology_biodiversity_2020_2026.csv"
OUT_REPORT = PROCESSED / "phase2_ecology_report.json"


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    lc = pd.read_csv(LC_PATH)
    ls = pd.read_csv(LS_PATH)
    bio = pd.read_csv(BIO_PATH)
    herds = pd.read_csv(HERD_PATH)

    assert len(manifest) == len(lc) == len(ls) == len(bio), (
        f"Row count mismatch: manifest={len(manifest)}, lc={len(lc)}, ls={len(ls)}, bio={len(bio)}"
    )

    df = (
        manifest.drop(columns=["dem_tiles", "raster_path"])
        .merge(lc.drop(columns=["season"]), on="fire_id", how="inner", validate="1:1")
        .merge(ls.drop(columns=["season"]), on="fire_id", how="inner", validate="1:1")
        .merge(bio.drop(columns=["season"]), on="fire_id", how="inner", validate="1:1")
        .sort_values(["season", "fire_id"])
        .reset_index(drop=True)
    )

    # Preliminary Fire-Level Ecological Value Score (0-1) for biodiversity triage:
    # Weights: Caribou range (0.35), SARA Critical Habitat (0.30), Protected Area (0.20),
    # Boreal Forest + Peatland/Wetland ecological cover (0.15)
    df["eco_value_score"] = (
        0.35 * df["caribou_overlap_frac"].fillna(0.0)
        + 0.30 * df["sara_crithab_overlap_frac"].fillna(0.0)
        + 0.20 * df["protected_overlap_frac"].fillna(0.0)
        + 0.15 * (df["lc_frac_conifer"].fillna(0.0) + df["lc_frac_wetland"].fillna(0.0)).clip(0.0, 1.0)
    ).round(4)

    # Check pixel grid caches exist for all 314 fires across all 3 spatial modalities
    n_lc_grids = sum((INTERIM / "landcover_grids" / f"{fid}.npz").exists() for fid in df["fire_id"])
    n_ls_grids = sum((INTERIM / "landsat_grids" / f"{fid}.npz").exists() for fid in df["fire_id"])
    n_bio_grids = sum((INTERIM / "biodiversity_grids" / f"{fid}.npz").exists() for fid in df["fire_id"])
    assert n_lc_grids == n_ls_grids == n_bio_grids == len(df), (
        f"Missing pixel grids: lc={n_lc_grids}, ls={n_ls_grids}, bio={n_bio_grids}"
    )

    df.to_parquet(OUT_PARQUET, index=False)
    df.to_csv(OUT_CSV, index=False)

    # Summary statistics for 2020-2024 multi-year recovery cohort vs full 2020-2026 cohort
    rec_cohort = df[df["season"] <= 2024]
    w_all = df["grid_final_area_ha"].to_numpy(dtype=float)

    def wmean(sub: pd.DataFrame, col: str) -> float:
        m = sub[col].notna()
        if not m.any():
            return float("nan")
        return round(float(np.average(sub.loc[m, col], weights=sub.loc[m, "grid_final_area_ha"])), 4)

    report = {
        "status": "PASSED",
        "total_fires": int(len(df)),
        "total_columns": int(df.shape[1]),
        "pixel_grids_verified": {"landcover": n_lc_grids, "landsat": n_ls_grids, "biodiversity": n_bio_grids},
        "total_burned_area_ha": round(float(w_all.sum()), 1),
        "landsat_coverage": {
            "mean_valid_pixel_frac": round(float(df["landsat_valid_frac"].mean()), 4),
            "fires_with_gt90pct_valid": int((df["landsat_valid_frac"] >= 0.90).sum()),
            "area_weighted_dnbr_median": wmean(df, "dnbr_median"),
            "area_weighted_high_or_modhigh_sev_frac": round(
                wmean(df, "sev_frac_high") + wmean(df, "sev_frac_mod_high"), 4
            ),
            "area_weighted_refugia_frac": wmean(df, "refugia_frac_of_vegetated"),
            "total_refugia_area_ha": round(float(df["refugia_area_ha"].sum()), 1),
        },
        "multi_year_recovery_cohort_2020_2024": {
            "n_fires": int(len(rec_cohort)),
            "total_area_ha": round(float(rec_cohort["grid_final_area_ha"].sum()), 1),
            "area_weighted_y2_recovery_ratio": wmean(rec_cohort, "recovery_ratio_y2_median"),
            "area_weighted_latest_recovery_ratio": wmean(rec_cohort, "recovery_ratio_latest_median"),
            "area_weighted_ndvi_slope_per_yr": wmean(rec_cohort, "ndvi_recovery_slope_mean"),
        },
        "biodiversity_totals_2020_2026": {
            "caribou_range_burned_ha": round(float(df["caribou_overlap_ha"].sum()), 1),
            "fires_in_caribou_range": int((df["caribou_overlap_ha"] > 0).sum()),
            "protected_area_burned_ha": round(float(df["protected_overlap_ha"].sum()), 1),
            "fires_in_protected_areas": int((df["protected_overlap_ha"] > 0).sum()),
            "sara_critical_habitat_burned_ha": round(float(df["sara_crithab_overlap_ha"].sum()), 1),
            "fires_in_sara_crithab": int((df["sara_crithab_overlap_ha"] > 0).sum()),
            "alberta_caribou_herds_audited": int(len(herds)),
            "herds_exceeding_35pct_2020": int(herds["exceeds_sara_35pct_2020"].sum()),
            "herds_exceeding_35pct_2026": int(herds["exceeds_sara_35pct_2026"].sum()),
            "herds_burned_gt_10000ha_2020_2026": int((herds["burned_2020_2026_ha"] >= 10000).sum()),
        },
        "outputs": {
            "fire_ecology_parquet": OUT_PARQUET.relative_to(PROJ).as_posix(),
            "fire_ecology_csv": OUT_CSV.relative_to(PROJ).as_posix(),
            "caribou_herd_audit_csv": HERD_PATH.relative_to(PROJ).as_posix(),
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 2 VALIDATION PASSED ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
