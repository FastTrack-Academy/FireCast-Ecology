"""Input contracts and fold-local preprocessing. All operations use whole fires."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/processed/alberta_12h_hmm_ready_2020_2026.parquet"
WEATHER = ROOT / "docs/phase12-audit/weather_hour_ending.parquet"
OUT = ROOT / "reports/phase3_hmm"
DEV = (2020, 2021, 2022, 2023)
TEST = (2024, 2025, 2026)
KEY = ["season", "fire_id", "step"]
FIELDS = KEY + [
    "step_start_utc", "step_end_utc", "method", "provisional", "n_new_cells",
    "n_cum_cells", "delta_area_ha", "centroid_shift_m", "hotspot_count",
    "terrain_source", "slope_mean", "vpd_max", "wind_gusts_10m_max",
    "temperature_2m_max", "hotspot_count_nrt",
]
CORRECTED = ["precip_prev_7d", "precipitation_sum"]
FEATURES = ["area", "shift", "hotspots", "vpd", "gust", "rain7", "slope"]
DESCRIPTIONS = [
    "Newly assigned area (ha)", "Centroid displacement (90 m cells)",
    "Matched detections (count)", "Peak vapour pressure deficit (kPa)",
    "Peak gust (km/h)", "Precipitation in preceding 168 hours (mm)",
    "Mean slope (degrees)",
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_rows(g):
    """Reject broken sequences. Missing inputs are handled separately from keys."""
    need(not g.empty, "Empty selection")
    need(not g[KEY + ["step_start_utc", "step_end_utc"]].isna().any().any(), "Null sequence key")
    need(g.fire_id.nunique() == g[["fire_id", "season"]].drop_duplicates().shape[0],
         "A fire ID spans multiple seasons")
    need(not g.duplicated(["fire_id", "step"]).any(), "Repeated step")
    need(g[KEY].reset_index(drop=True).equals(g[KEY].sort_values(KEY).reset_index(drop=True)),
         "Rows must be ordered by season, fire and step")
    events = g.groupby("fire_id", sort=False)
    need(g.step.eq(events.cumcount()).all(), "Non-contiguous step index")
    dt = pd.Timedelta(hours=12)
    need((g.step_end_utc - g.step_start_utc).eq(dt).all(), "Wrong step duration")
    need(events.step_start_utc.diff().dropna().eq(dt).all(), "Broken UTC cadence")
    need(g.step_start_utc.dt.year.eq(g.season).all(), "Start year differs from fire season")
    need(g.terrain_source.isin(["grid_fallback", "cumulative", "new_cells"]).all(), "Terrain provenance")
    need(events.n_new_cells.cumsum().eq(g.n_cum_cells).all(), "Cumulative cells inconsistent")
    need(np.allclose(g.n_new_cells * 0.81, g.delta_area_ha, rtol=0, atol=1e-6), "Area inconsistency")
    need(g.provisional.eq(g.season.eq(2026)).all(), "Unexpected provisional flag")


def read_years(years):
    """The split is applied to both Parquets before any joins or learned transforms."""
    years = tuple(years)
    need(set(years) <= set(DEV) or set(years) <= set(TEST), "No mixing of partitions")
    filt = [("season", "in", list(years))]
    steps = pd.read_parquet(SOURCE, columns=FIELDS, filters=filt)
    weather = pd.read_parquet(WEATHER, columns=KEY + CORRECTED, filters=filt)
    data = steps.merge(weather, on=KEY, how="outer", indicator=True, validate="1:1")
    need(data["_merge"].eq("both").all(), "Missing or extra corrected weather keys")
    data = data.drop(columns="_merge").sort_values(KEY).reset_index(drop=True)
    need(set(data.season) == set(years), "Unexpected seasons")
    check_rows(data)
    return data


def separate(train, validation):
    need(not set(train.fire_id) & set(validation.fire_id), "A fire crosses the split")
    need(train.step_end_utc.max() <= validation.step_start_utc.min() - pd.Timedelta(days=7),
         "Training touches the validation weather lookback")


def physical(g):
    """No future shift, centering by event or backfill. One row per original half day."""
    no_previous_area = g.n_cum_cells.eq(g.n_new_cells)
    raw = pd.DataFrame({
        "area": g.delta_area_ha,
        "shift": g.centroid_shift_m.mask(no_previous_area, 0.0) / 90.0,
        "hotspots": g.hotspot_count,
        "vpd": g.vpd_max,
        "gust": g.wind_gusts_10m_max,
        "rain7": g.precip_prev_7d,
        "slope": g.slope_mean.mask(g.terrain_source.eq("grid_fallback")),
    }, dtype="float64").replace([np.inf, -np.inf], np.nan)
    need(list(raw) == FEATURES and not raw.lt(0).any().any(), "Invalid sign or feature order")
    return raw


def fit_preprocessor(train):
    need(set(train.season) <= set(DEV), "Refusing to fit on test years")
    x = np.log1p(physical(train))
    need(x.notna().any().all(), "All-missing training column")
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(x)
    need(np.all(prep[-1].var_ > 0), "Constant training column")
    return prep


@dataclass
class Batch:
    X: np.ndarray
    lengths: np.ndarray
    ids: np.ndarray

    @property
    def starts(self):
        return np.r_[0, np.cumsum(self.lengths)[:-1]]


def batch(data, prep):
    check_rows(data)
    x = np.ascontiguousarray(prep.transform(np.log1p(physical(data))), dtype=np.float64)
    sizes = data.groupby("fire_id", sort=False).size()
    need(np.isfinite(x).all() and sizes.sum() == len(x), "Invalid matrix")
    need(np.array_equal(np.repeat(sizes.index.to_numpy(), sizes.to_numpy()), data.fire_id),
         "An event is split or out of order")
    return Batch(x, sizes.to_numpy(dtype=int), sizes.index.to_numpy(dtype=str))


def scale_table(train, prep):
    raw = physical(train)
    return pd.DataFrame({
        "input": FEATURES, "definition": DESCRIPTIONS, "before_imputation_missing": raw.isna().sum().to_numpy(),
        "zero_rows": raw.eq(0).sum().to_numpy(), "log_median": prep[0].statistics_,
        "log_mean": prep[-1].mean_, "log_sd": prep[-1].scale_,
    })
