"""Phase 1 (Step 3): Fetch hourly ERA5 historical weather from Open-Meteo Archive
for all 314 Alberta 2020-2026 fires, cache raw JSONs, and aggregate to exact
12-hour UTC bins matching alberta-YYYY-12h.parquet (plus strictly causal
antecedent drought/moisture features).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import requests

PROJ = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
GEOM_PATH = PROJ / "data" / "interim" / "alberta_12h_geometry.parquet"
WEATHER_RAW_DIR = PROJ / "data" / "raw" / "open_meteo_hourly"
OUT_PATH = PROJ / "data" / "interim" / "alberta_12h_weather.parquet"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "vapour_pressure_deficit",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "et0_fao_evapotranspiration",
    "soil_moisture_0_to_7cm",
]


def fetch_fire_hourly(session: requests.Session, row: pd.Series) -> dict:
    fire_id = str(row["fire_id"])
    cache_path = WEATHER_RAW_DIR / f"{fire_id}.json"
    if cache_path.exists() and cache_path.stat().st_size > 200:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    start_dt = pd.Timestamp(row["start_utc"]).tz_convert("UTC") - timedelta(days=7)
    end_dt = pd.Timestamp(row["end_utc"]).tz_convert("UTC") + timedelta(days=1)
    max_safe = pd.Timestamp("2026-12-01", tz="UTC")
    if end_dt > max_safe:
        end_dt = max_safe

    params = {
        "latitude": round(float(row["centroid_lat"]), 4),
        "longitude": round(float(row["centroid_lon"]), 4),
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
    }

    for attempt in range(10):
        try:
            resp = session.get(ARCHIVE_URL, params=params, timeout=45)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else min(65.0, 5.0 * (attempt + 1))
                print(f"  [429 rate-limit] {fire_id}: sleeping {wait:.1f}s...", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise ValueError(f"Malformed Open-Meteo response for {fire_id}")
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(cache_path)
            time.sleep(1.0)  # polite pacing within Open-Meteo per-minute budget
            return payload
        except Exception as exc:
            if attempt == 9:
                raise RuntimeError(f"Open-Meteo failed for {fire_id}: {exc}") from exc
            time.sleep(3.0 * (attempt + 1))

    raise RuntimeError(f"Open-Meteo exhausted retries for {fire_id}")


def aggregate_fire_weather(fire_id: str, steps_df: pd.DataFrame, payload: dict) -> list[dict]:
    hourly = payload["hourly"]
    hdf = pd.DataFrame(hourly)
    hdf["time"] = pd.to_datetime(hdf["time"], utc=True)
    for col in HOURLY_VARS:
        hdf[col] = pd.to_numeric(hdf[col], errors="coerce")
    # Forward/backward fill rare single-hour ERA5 gaps so aggregations are clean
    hdf[HOURLY_VARS] = hdf[HOURLY_VARS].ffill().bfill()
    hdf = hdf.set_index("time").sort_index()

    # Precompute wind vector components (meteorological blowing-from convention)
    rad = np.radians(hdf["wind_direction_10m"].to_numpy(dtype=float))
    spd = hdf["wind_speed_10m"].to_numpy(dtype=float)
    hdf["wind_u"] = -spd * np.sin(rad)
    hdf["wind_v"] = -spd * np.cos(rad)

    w_lat = float(payload.get("latitude", np.nan))
    w_lon = float(payload.get("longitude", np.nan))

    rows = []
    for r in steps_df.itertuples(index=False):
        t0 = pd.Timestamp(r.step_start_utc).tz_convert("UTC")
        t1 = pd.Timestamp(r.step_end_utc).tz_convert("UTC")

        # Exact half-open 12h window [t0, t1) -> 12 hourly records
        win = hdf.loc[(hdf.index >= t0) & (hdf.index < t1)]
        if win.empty:
            # Fallback to nearest available hour if provisional timestamp is slightly beyond archive
            nearest_idx = hdf.index.get_indexer([t0], method="nearest")[0]
            win = hdf.iloc[max(0, nearest_idx - 11): nearest_idx + 1]

        # Strictly causal antecedent windows ending before t0
        prev24 = hdf.loc[(hdf.index >= t0 - timedelta(hours=24)) & (hdf.index < t0)]
        prev72 = hdf.loc[(hdf.index >= t0 - timedelta(hours=72)) & (hdf.index < t0)]
        prev7d = hdf.loc[(hdf.index >= t0 - timedelta(days=7)) & (hdf.index < t0)]

        u_mean = float(win["wind_u"].mean())
        v_mean = float(win["wind_v"].mean())
        dom_dir = float((math.degrees(math.atan2(-u_mean, -v_mean)) + 360.0) % 360.0)

        rows.append({
            "fire_id": fire_id,
            "season": int(r.season),
            "step": int(r.step),
            "weather_lat": w_lat,
            "weather_lon": w_lon,
            "temperature_2m_max": float(win["temperature_2m"].max()),
            "temperature_2m_min": float(win["temperature_2m"].min()),
            "temperature_2m_mean": float(win["temperature_2m"].mean()),
            "rh_min": float(win["relative_humidity_2m"].min()),
            "rh_mean": float(win["relative_humidity_2m"].mean()),
            "vpd_max": float(win["vapour_pressure_deficit"].max()),
            "vpd_mean": float(win["vapour_pressure_deficit"].mean()),
            "precipitation_sum": float(win["precipitation"].sum()),
            "rain_sum": float(win["rain"].sum()),
            "snowfall_sum": float(win["snowfall"].sum()),
            "wind_speed_10m_max": float(win["wind_speed_10m"].max()),
            "wind_speed_10m_mean": float(win["wind_speed_10m"].mean()),
            "wind_gusts_10m_max": float(win["wind_gusts_10m"].max()),
            "wind_direction_10m_dominant": dom_dir,
            "wind_u_mean": u_mean,
            "wind_v_mean": v_mean,
            # Convert W/m^2 hourly mean -> MJ/m^2 12-hour integrated sum
            "shortwave_radiation_sum": float(win["shortwave_radiation"].sum() * 0.0036),
            "et0_fao_evapotranspiration": float(win["et0_fao_evapotranspiration"].sum()),
            "soil_moisture_mean": float(win["soil_moisture_0_to_7cm"].mean()),
            # Strictly causal antecedent fire-weather memory
            "precip_prev_24h": float(prev24["precipitation"].sum()) if not prev24.empty else 0.0,
            "precip_prev_7d": float(prev7d["precipitation"].sum()) if not prev7d.empty else 0.0,
            "vpd_prev_72h_mean": float(prev72["vapour_pressure_deficit"].mean()) if not prev72.empty else float(win["vapour_pressure_deficit"].mean()),
            "temp_prev_72h_max": float(prev72["temperature_2m"].max()) if not prev72.empty else float(win["temperature_2m"].max()),
        })
    return rows


_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "BDC-Alberta-Wildfire-Resilience/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def main() -> None:
    WEATHER_RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST_PATH).sort_values(["season", "fire_id"]).reset_index(drop=True)
    geom = pd.read_parquet(GEOM_PATH, columns=["fire_id", "season", "step", "step_start_utc", "step_end_utc"])
    geom_by_fire = {fid: g.sort_values("step") for fid, g in geom.groupby("fire_id", sort=False)}

    n_total = len(manifest)
    t_start = time.time()
    results_by_fire: dict[str, list[dict]] = {}

    def worker(row: pd.Series) -> tuple[str, list[dict]]:
        fid = str(row["fire_id"])
        payload = fetch_fire_hourly(_get_session(), row)
        return fid, aggregate_fire_weather(fid, geom_by_fire[fid], payload)

    rows_list = [row for _, row in manifest.iterrows()]
    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(worker, r) for r in rows_list]
        for fut in as_completed(futs):
            fid, fire_rows = fut.result()
            results_by_fire[fid] = fire_rows
            done += 1
            if done % 25 == 0 or done == n_total:
                elapsed = time.time() - t_start
                print(f"Weather progress: {done}/{n_total} fires ({elapsed:.1f}s)", flush=True)

    all_rows: list[dict] = []
    for r in rows_list:
        all_rows.extend(results_by_fire[str(r["fire_id"])])

    weather_df = pd.DataFrame(all_rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_parquet(OUT_PATH, index=False)

    print(f"\nSaved: {OUT_PATH}")
    print(f"Shape: {weather_df.shape}, NaNs: {int(weather_df.isna().sum().sum())}")
    print(weather_df[["temperature_2m_max", "vpd_max", "rh_min", "wind_gusts_10m_max", "precipitation_sum", "soil_moisture_mean"]].describe().round(2))


if __name__ == "__main__":
    main()
