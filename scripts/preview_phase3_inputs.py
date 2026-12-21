"""Offline loading example. Returns audited views in memory, without fitting or editing data."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs/phase12-audit"
PROC = ROOT / "data/processed"
KEY = ["fire_id", "season", "step"]
GRID = ["fire_id", "row", "col"]


def load_inputs():
    steps = pd.read_parquet(PROC / "alberta_12h_hmm_ready_2020_2026.parquet")
    fires = pd.read_parquet(PROC / "alberta_fires_ecology_biodiversity_2020_2026.parquet")
    pixels = pd.read_parquet(PROC / "alberta_90m_pixel_sample_2020_2026.parquet")
    weather = pd.read_parquet(AUDIT / "weather_hour_ending.parquet")
    regions = pd.read_parquet(AUDIT / "region_check.parquet")
    assert len(steps) == len(weather) and len(pixels) == len(regions)
    adjusted = weather.columns.difference(KEY)
    steps = steps.drop(columns=adjusted).merge(weather, on=KEY, validate="1:1", how="left")
    steps = steps.sort_values(["season", "fire_id", "step"]).reset_index(drop=True)
    assert not steps.isna().any().any()
    pixels = pixels.merge(regions, on=GRID + ["nat_region_id"], how="left", validate="1:1")
    assert pixels.region_checked.notna().all() and not pixels.duplicated(GRID).any()
    pixels["region_checked"] = pixels.region_checked.astype("category")  # 0 stays unknown
    pixels["landcover_2020"] = pixels.landcover_2020.astype("category")
    # Add only the fields needed. Fire-level outcomes would leak into pixel models.
    pixels = pixels.merge(fires[["fire_id", "season", "grid_west_m", "grid_north_m"]],
                          on=["fire_id", "season"], how="left", validate="m:1")
    pixels["east_m"] = pixels.grid_west_m + (pixels.col + .5)*90
    pixels["north_m"] = pixels.grid_north_m - (pixels.row + .5)*90
    pixels = pixels.merge(steps[KEY + ["vpd_max"]], on=KEY, how="left", validate="m:1")
    assert pixels[["vpd_max", "east_m", "north_m"]].notna().all().all()
    pixels["use_dnbr"] = pixels.dnbr.notna() & (pixels.season <= 2025)
    pixels["use_refugia"] = pixels.use_dnbr & (pixels.ndvi_pre >= .30) & pixels.ndvi_post1.notna()
    pixels["use_y2_ratio"] = (pixels.season <= 2024) & pixels.recovery_ratio_y2.notna()
    features = runpy.run_path(str(next((ROOT / "scripts").glob("04_*.py"))))["ENHANCED_12H_FEATURES"]
    return steps, pixels, features


if __name__ == "__main__":
    steps, pixels, features = load_inputs()
    for label, part in [("fit", steps[steps.season <= 2023]), ("holdout", steps[steps.season >= 2024])]:
        lengths = part.groupby("fire_id", sort=False).size().to_numpy()
        X = part[features].to_numpy(dtype=float)
        assert lengths.sum() == len(X) and np.isfinite(X).all()
        print(label, len(lengths), "sequences", X.shape, "matrix", len(X) - len(lengths), "next-step pairs")
    for mask in ("use_dnbr", "use_refugia", "use_y2_ratio"):
        usable = pixels[pixels[mask]]
        print(mask, len(usable), "pixels from", usable.fire_id.nunique(), "fires")
    locations = pd.MultiIndex.from_frame(pixels[["east_m", "north_m"]])
    print("Repeated sample rows by location", locations.duplicated().sum())
    print("Locations shared across time split",
          len(locations[pixels.season <= 2023].intersection(locations[pixels.season >= 2024])))

