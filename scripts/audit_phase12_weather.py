"""Compare archive hour-ending sums with the released hour-start grouping, offline."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "docs/phase12-audit"
out.mkdir(parents=True, exist_ok=True)
steps = pd.read_parquet(next((root / "data/processed").glob("alberta_12h*.parquet")))
rules = {
    "precipitation_sum": ("precipitation", 0, 12),
    "rain_sum": ("rain", 0, 12),
    "snowfall_sum": ("snowfall", 0, 12),
    "shortwave_radiation_sum": ("shortwave_radiation", 0, 12),
    "et0_fao_evapotranspiration": ("et0_fao_evapotranspiration", 0, 12),
    "precip_prev_24h": ("precipitation", -24, 0),
    "precip_prev_7d": ("precipitation", -168, 0),
}
parts = []
keys = ["fire_id", "season", "step"]
for fid, g in steps.groupby("fire_id", sort=False):
    payload = json.loads((root / "data/raw/open_meteo_hourly" / (fid + ".json")).read_bytes())
    hourly = pd.DataFrame(payload["hourly"])
    idx = pd.DatetimeIndex(pd.to_datetime(hourly.time, utc=True))
    assert idx.is_unique and (np.diff(idx) == np.timedelta64(1, "h")).all()
    start = idx.get_indexer(g.step_start_utc)
    assert start.min() >= 168 and start.max()+12 < len(idx)
    frame = g[keys].copy()
    for target, (src, lo, hi) in rules.items():
        # For a total covering [a,b), the first hour ends at a+1 and the last at b.
        values = hourly[src].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        old = start[:, None] + np.arange(lo, hi)
        scale = .0036 if src == "shortwave_radiation" else 1.
        np.testing.assert_allclose(values[old].sum(axis=1)*scale, g[target], atol=1e-8)
        frame[target] = values[old + 1].sum(axis=1)*scale
    parts.append(frame)

checked = pd.concat(parts, ignore_index=True)
assert checked[keys].equals(steps[keys]) and not checked.duplicated(keys).any()
audit = []
for name in rules:
    delta = checked[name] - steps[name]
    audit.append(dict(field=name, changed_steps=(delta.abs() > 1e-7).sum(),
                      max_absolute_change=delta.abs().max(), mean_absolute_change=delta.abs().mean()))
pd.DataFrame(audit).to_csv(out / "weather_changes.csv", index=False)
checked.to_parquet(out / "weather_hour_ending.parquet", index=False, compression="zstd")

