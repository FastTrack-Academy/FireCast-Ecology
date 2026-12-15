"""Phase 1 (Step 4): Merge geometry, terrain, and weather tables into the final
Phase 1 HMM-ready Alberta 2020-2026 datasets (both 12-hour primary and daily
comparison tables) and run strict data-integrity checks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
INTERIM = PROJ / "data" / "interim"
PROCESSED = PROJ / "data" / "processed"

GEOM_PATH = INTERIM / "alberta_12h_geometry.parquet"
TERRAIN_PATH = INTERIM / "alberta_12h_terrain.parquet"
WEATHER_PATH = INTERIM / "alberta_12h_weather.parquet"
MANIFEST_PATH = INTERIM / "alberta_fires_manifest.csv"

OUT_12H_PARQUET = PROCESSED / "alberta_12h_hmm_ready_2020_2026.parquet"
OUT_12H_CSV = PROCESSED / "alberta_12h_hmm_ready_2020_2026.csv"
OUT_DAILY_PARQUET = PROCESSED / "alberta_daily_hmm_ready_2020_2026.parquet"
OUT_REPORT = PROCESSED / "phase1_data_report.json"

# Original 24 FireCast HMM feature columns (exact names preserved for continuity)
LEGACY_24_FEATURES = [
    "slope_mean", "slope_median", "slope_circular",
    "aspect_mean", "aspect_median", "aspect_circular",
    "hillshade_mean", "hillshade_median",
    "delta_area", "delta_perimeter", "delta_cx", "delta_cy", "centroid_shift_m",
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration",
]

# Upgraded 12-hour fire-ecology HMM feature set (continuous vectors + drought + diurnal)
ENHANCED_12H_FEATURES = [
    "log1p_delta_area_ha", "relative_growth_rate", "delta_perimeter",
    "centroid_shift_m", "front_advance_m", "shape_complexity",
    "hotspot_count", "is_daytime_ab",
    "elevation_mean", "slope_mean", "aspect_sin_mean", "aspect_cos_mean",
    "hillshade_mean", "tpi_mean",
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "rh_min", "vpd_max", "vpd_mean", "soil_moisture_mean",
    "precipitation_sum", "wind_speed_10m_max", "wind_gusts_10m_max",
    "wind_u_mean", "wind_v_mean", "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "precip_prev_24h", "precip_prev_7d", "vpd_prev_72h_mean",
]


def build_daily_table(df12: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 12-hour Alberta records into Alberta-local daily records (MDT = UTC-6)."""
    work = df12.copy()
    work["local_date"] = (
        pd.to_datetime(work["step_start_utc"], utc=True)
        .dt.tz_convert("America/Edmonton")
        .dt.date
    )

    agg = work.groupby(["fire_id", "season", "local_date"], sort=True, as_index=False).agg(
        n_12h_steps=("step", "count"),
        area_m2=("area_m2", "max"),
        area_ha=("area_ha", "max"),
        delta_area=("delta_area", "sum"),
        delta_area_ha=("delta_area_ha", "sum"),
        perimeter_m=("perimeter_m", "last"),
        delta_perimeter=("delta_perimeter", "sum"),
        shape_complexity=("shape_complexity", "last"),
        centroid_x=("centroid_x", "last"),
        centroid_y=("centroid_y", "last"),
        centroid_lon=("centroid_lon", "last"),
        centroid_lat=("centroid_lat", "last"),
        delta_cx=("delta_cx", "sum"),
        delta_cy=("delta_cy", "sum"),
        centroid_shift_m=("centroid_shift_m", "sum"),
        hotspot_count=("hotspot_count", "sum"),
        hotspot_count_modis=("hotspot_count_modis", "sum"),
        hotspot_count_viirs=("hotspot_count_viirs", "sum"),
        has_hotspot=("has_hotspot", "max"),
        elevation_mean=("elevation_mean", "mean"),
        slope_mean=("slope_mean", "mean"),
        slope_median=("slope_median", "median"),
        slope_circular=("slope_circular", "mean"),
        aspect_mean=("aspect_mean", "mean"),
        aspect_median=("aspect_median", "median"),
        aspect_sin_mean=("aspect_sin_mean", "mean"),
        aspect_cos_mean=("aspect_cos_mean", "mean"),
        hillshade_mean=("hillshade_mean", "mean"),
        hillshade_median=("hillshade_median", "median"),
        tpi_mean=("tpi_mean", "mean"),
        temperature_2m_max=("temperature_2m_max", "max"),
        temperature_2m_min=("temperature_2m_min", "min"),
        temperature_2m_mean=("temperature_2m_mean", "mean"),
        rh_min=("rh_min", "min"),
        rh_mean=("rh_mean", "mean"),
        vpd_max=("vpd_max", "max"),
        vpd_mean=("vpd_mean", "mean"),
        soil_moisture_mean=("soil_moisture_mean", "mean"),
        precipitation_sum=("precipitation_sum", "sum"),
        rain_sum=("rain_sum", "sum"),
        snowfall_sum=("snowfall_sum", "sum"),
        wind_speed_10m_max=("wind_speed_10m_max", "max"),
        wind_gusts_10m_max=("wind_gusts_10m_max", "max"),
        wind_u_mean=("wind_u_mean", "mean"),
        wind_v_mean=("wind_v_mean", "mean"),
        shortwave_radiation_sum=("shortwave_radiation_sum", "sum"),
        et0_fao_evapotranspiration=("et0_fao_evapotranspiration", "sum"),
        precip_prev_7d=("precip_prev_7d", "first"),
        vpd_prev_72h_mean=("vpd_prev_72h_mean", "first"),
    )
    agg["log1p_delta_area_ha"] = np.log1p(np.maximum(agg["delta_area_ha"], 0.0))
    agg["aspect_circular"] = (np.degrees(np.arctan2(agg["aspect_sin_mean"], agg["aspect_cos_mean"])) + 360.0) % 360.0
    agg["wind_direction_10m_dominant"] = (np.degrees(np.arctan2(-agg["wind_u_mean"], -agg["wind_v_mean"])) + 360.0) % 360.0
    agg["day_of_year"] = pd.to_datetime(agg["local_date"]).dt.day_of_year
    agg["day_step"] = agg.groupby("fire_id").cumcount()
    return agg


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    geom = pd.read_parquet(GEOM_PATH)
    terrain = pd.read_parquet(TERRAIN_PATH)
    weather = pd.read_parquet(WEATHER_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    assert len(geom) == len(terrain) == len(weather), (
        f"Row mismatch: geom={len(geom)}, terrain={len(terrain)}, weather={len(weather)}"
    )

    df = (
        geom.merge(terrain, on=["fire_id", "season", "step"], how="inner", validate="1:1")
        .merge(weather, on=["fire_id", "season", "step"], how="inner", validate="1:1")
        .sort_values(["season", "fire_id", "step"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Strict integrity checks
    assert len(df) == len(geom), f"Merge dropped rows: {len(df)} != {len(geom)}"
    assert df["fire_id"].nunique() == len(manifest), "Fire count mismatch with manifest"
    assert not df.duplicated(subset=["fire_id", "step"]).any(), "Duplicate (fire_id, step) found"

    # Check strictly increasing timestamps within every fire
    bad_order = 0
    for _, g in df.groupby("fire_id", sort=False):
        diffs = g["step_start_utc"].diff().dropna()
        if not (diffs == pd.Timedelta(hours=12)).all():
            bad_order += 1
    assert bad_order == 0, f"{bad_order} fires have non-12h step gaps!"

    # Check zero NaN/Inf across all modeling features
    all_model_cols = sorted(set(LEGACY_24_FEATURES + ENHANCED_12H_FEATURES))
    nan_counts = {c: int(df[c].isna().sum()) for c in all_model_cols if df[c].isna().any()}
    inf_counts = {c: int(np.isinf(df[c].to_numpy(dtype=float)).sum()) for c in all_model_cols if np.isinf(df[c].to_numpy(dtype=float)).any()}
    assert not nan_counts and not inf_counts, f"NaNs={nan_counts}, Infs={inf_counts}"

    # Save 12-hour primary dataset
    df.to_parquet(OUT_12H_PARQUET, index=False)
    df.to_csv(OUT_12H_CSV, index=False)

    # Build and save daily comparison dataset
    daily = build_daily_table(df)
    daily.to_parquet(OUT_DAILY_PARQUET, index=False)

    # Compute diurnal & seasonal sanity stats
    day_growth = float(df.loc[df["is_daytime_ab"] == 1, "delta_area_ha"].mean())
    night_growth = float(df.loc[df["is_daytime_ab"] == 0, "delta_area_ha"].mean())
    day_vpd = float(df.loc[df["is_daytime_ab"] == 1, "vpd_max"].mean())
    night_vpd = float(df.loc[df["is_daytime_ab"] == 0, "vpd_max"].mean())

    season_summary = (
        df.groupby("season")
        .agg(
            fires=("fire_id", "nunique"),
            steps_12h=("step", "count"),
            burned_ha=("delta_area_ha", "sum"),
            mean_vpd_max=("vpd_max", "mean"),
            mean_temp_max=("temperature_2m_max", "mean"),
            mean_wind_gust=("wind_gusts_10m_max", "mean"),
            mean_slope_deg=("slope_mean", "mean"),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    report = {
        "status": "PASSED",
        "total_fires": int(df["fire_id"].nunique()),
        "total_12h_rows": int(len(df)),
        "total_daily_rows": int(len(daily)),
        "total_columns_12h": int(df.shape[1]),
        "total_burned_area_ha": round(float(df["delta_area_ha"].sum()), 2),
        "legacy_24_features_complete": True,
        "enhanced_12h_features_count": len(ENHANCED_12H_FEATURES),
        "zero_nans_and_infs": True,
        "strict_12h_cadence_verified": True,
        "diurnal_check_alberta": {
            "daytime_mean_growth_ha": round(day_growth, 2),
            "nighttime_mean_growth_ha": round(night_growth, 2),
            "daytime_mean_vpd_max_kpa": round(day_vpd, 3),
            "nighttime_mean_vpd_max_kpa": round(night_vpd, 3),
        },
        "seasons": season_summary,
        "outputs": {
            "12h_parquet": OUT_12H_PARQUET.relative_to(PROJ).as_posix(),
            "12h_csv": OUT_12H_CSV.relative_to(PROJ).as_posix(),
            "daily_parquet": OUT_DAILY_PARQUET.relative_to(PROJ).as_posix(),
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 1 VALIDATION PASSED ===")
    print(f"12-hour dataset: {df.shape[0]:,} rows x {df.shape[1]} cols ({df['fire_id'].nunique()} fires)")
    print(f"Daily dataset:   {daily.shape[0]:,} rows x {daily.shape[1]} cols")
    print(f"Total modeled burned area: {report['total_burned_area_ha']:,.1f} ha")
    print(f"Diurnal physics check -> Daytime (06-18 MDT): avg VPD_max={day_vpd:.2f} kPa, growth={day_growth:.1f} ha/12h | "
          f"Nighttime (18-06 MDT): avg VPD_max={night_vpd:.2f} kPa, growth={night_growth:.1f} ha/12h")
    print("\nSeason summary:")
    print(pd.DataFrame(season_summary).to_string(index=False))


if __name__ == "__main__":
    main()
