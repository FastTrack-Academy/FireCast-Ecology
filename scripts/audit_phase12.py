"""Read original data, write independent checks and lookup tables only under docs/phase12-audit."""
import json
import runpy
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/phase12-audit"
RAW, INTER, PROC, SPINE = [ROOT / "data" / k for k in ("raw", "interim", "processed", "spine")]
KEY = ["fire_id", "season", "step"]
PIX = ["fire_id", "row", "col"]


def read_one(folder, pattern):
    p, = folder.glob(pattern)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def module(n):
    return runpy.run_path(str(next((ROOT / "scripts").glob(n + "_*.py"))))


def compare(a, b, key):
    assert not a.duplicated(key).any() and not b.duplicated(key).any()
    a = a.sort_values(key).reset_index(drop=True)
    b = b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, check_exact=False, atol=1e-7, rtol=1e-8)


def check_tables():
    t, d, f, x = [read_one(PROC, pat + "*.parquet") for pat in
                  ("alberta_12h", "alberta_daily", "alberta_fires", "alberta_90m")]
    h = read_one(PROC, "*herd*.csv")
    m = read_one(INTER, "*manifest.csv")
    s = pd.concat([pd.read_parquet(p) for p in sorted(SPINE.glob("*/*.parquet"))], ignore_index=True)
    assert len(s) == len(t) == 14245 and len(d) == 7272 and len(x) == 235307 and len(f) == 314
    assert h.code.nunique() == h.herd.nunique() == len(h) == 12
    np.testing.assert_allclose(h.total_dist_2020_ha + h.net_new_disturbance_2020_2026_ha,
                               h.updated_total_dist_2026_ha, atol=.11)
    np.testing.assert_allclose(h.updated_total_dist_2026_ha * 100 / h.ab_range_area_ha,
                               h.updated_total_dist_2026_pct, atol=.006)
    assert not t.isna().any().any() and not d.isna().any().any()
    for df in (t, d, f, x, h):
        assert not np.isinf(df.select_dtypes("number").to_numpy()).any()
    assert not x.duplicated(PIX).any() and x.merge(t[KEY], on=KEY, validate="m:1").shape == x.shape
    assert set(t.fire_id) == set(x.fire_id) == set(m.fire_id) == set(f.fire_id)
    assert t.groupby("fire_id").season.nunique().eq(1).all()
    assert not t.duplicated(["fire_id", "step"]).any()
    assert t.step.eq(t.groupby("fire_id").cumcount()).all()
    assert (t.step_end_utc - t.step_start_utc).eq(pd.Timedelta(hours=12)).all()
    assert t.groupby("fire_id").step_start_utc.diff().dropna().eq(pd.Timedelta(hours=12)).all()
    assert t.provisional.eq(t.season.eq(2026)).all()
    assert s.grid_crs.eq("ESRI:102001").all() and s.cell_size_m.eq(90).all()
    compare(t, s[t.columns.intersection(s.columns)].assign(has_hotspot=s.has_hotspot.astype(int)), KEY)
    for p in INTER.glob("*.parquet"):
        compare(t, pd.read_parquet(p), KEY)
    for p in INTER.glob("*.csv"):
        compare(f, pd.read_csv(p).drop(columns=["raster_path", "dem_tiles"], errors="ignore"), ["fire_id"])
    for df, name, key in [(t, "*12h*.csv", KEY), (f, "*ecology*.csv", ["fire_id"])]:
        copy = read_one(PROC, name)
        for col in ("step_start_utc", "step_end_utc"):
            if col in copy:
                copy[col] = pd.to_datetime(copy[col], utc=True).astype(df[col].dtype)
        compare(df, copy, key)
    step4 = module("04")
    compare(d, step4["build_daily_table"](t), ["fire_id", "local_date"])
    assert len(step4["ENHANCED_12H_FEATURES"]) == 31
    assert np.isfinite(t[step4["ENHANCED_12H_FEATURES"]]).all().all()
    for names, area in [("caribou_herds", "caribou_overlap_ha"), ("sara_species_list", "sara_crithab_overlap_ha"),
                        ("protected_area_names", "protected_overlap_ha")]:
        assert f[names].isna().equals(f[area].eq(0))
    print("Tables aligned", [(a.shape, a.isna().sum().sum()) for a in (t, d, f, x, h)])
    return t, d, f, x, h, m, s


def weather(r, t):
    payload = json.loads((RAW / "open_meteo_hourly" / (r.fire_id + ".json")).read_bytes())
    w = pd.DataFrame(payload["hourly"])
    idx = pd.DatetimeIndex(pd.to_datetime(w.pop("time"), utc=True))
    assert idx.is_unique and idx.is_monotonic_increasing
    assert (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all()
    starts = idx.get_indexer(t.step_start_utc)
    assert starts.min() >= 168 and starts.max() + 12 < len(w)
    a = w.ffill().bfill()
    assert a.shape[1] == 12 and not a.isna().any().any()
    def sums(col, start, end):
        c = np.r_[0., a[col].to_numpy().cumsum()]
        return c[starts + end] - c[starts + start]
    np.testing.assert_allclose(t.precip_prev_7d, sums("precipitation", -168, 0), atol=1e-6)
    np.testing.assert_allclose(t.vpd_max, a.vapour_pressure_deficit.to_numpy()[starts[:, None]+np.arange(12)].max(1))
    result = dict(hourly_rows=len(w), hourly_nulls=w.isna().sum().sum())
    for col, target, scale in [("precipitation", "precipitation_sum", 1),
                               ("shortwave_radiation", "shortwave_radiation_sum", .0036),
                               ("et0_fao_evapotranspiration", "et0_fao_evapotranspiration", 1)]:
        np.testing.assert_allclose(t[target], sums(col, 0, 12) * scale, atol=1e-6)
        result[col + "_changed_windows"] = (~np.isclose(t[target], sums(col, 1, 13) * scale, atol=1e-6)).sum()
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    t, d, f, x, h, m, s = check_tables()
    bio = module("08")
    layers = bio["load_projected_features"](RAW / "biodiversity_gis/alberta_natural_subregions.geojson")
    tree = STRtree([box(*g.bounds) for g, _ in layers])
    code = dict(bio["NAT_REGION_CODE"], Boreal=1)
    lookup, checks, global_cells = [], [], []
    counts = Counter()
    tg, xg, sg = [z.groupby("fire_id") for z in (t, x, s)]
    eco = f.set_index("fire_id")
    for r in m.itertuples(index=False):
        fid = r.fire_id
        ft, px, seq = [g.get_group(fid) for g in (tg, xg, sg)]
        e = eco.loc[fid]
        with rasterio.open(ROOT / r.raster_path) as src:
            assert src.shape == (r.grid_height, r.grid_width)
            assert src.crs == rasterio.crs.CRS.from_string("ESRI:102001")
            assert tuple(src.transform)[:6] == (90, 0, r.grid_west_m, 0, -90, r.grid_north_m)
            days = src.read(1)
            assert days.max() <= 366 and src.nodata == 0
            mask = days > 0
            ids = tree.query(box(*src.bounds), predicate="intersects")
            regions = rasterize([(layers[i][0], code[layers[i][1]["NRNAME"].strip()]) for i in ids],
                                out_shape=mask.shape, transform=src.transform, fill=0, dtype="uint8")
        assert seq.shape[0] == r.n_steps_12h
        for field in ["grid_width", "grid_height", "grid_west_m", "grid_north_m"]:
            assert seq[field].eq(getattr(r, field)).all()
        cells = np.concatenate(seq.label_new_cells.to_list()).astype(np.int64)
        sizes = seq.label_new_cells.map(len).to_numpy()
        assert np.array_equal(np.sort(cells), np.flatnonzero(mask))
        assert np.array_equal(ft.n_new_cells, sizes)
        np.testing.assert_allclose(ft.delta_area_ha, sizes * .81)
        np.testing.assert_allclose(ft.area_ha, seq.label_cumulative_area_ha, atol=.01)
        assert len(cells) == e.burned_pixels_90m and np.isclose(len(cells)*.81, r.grid_final_area_ha)
        assert r.grid_west_m % 90 == r.grid_north_m % 90 == 0
        rr, cc = np.nonzero(mask)
        global_cells.append((r.grid_north_m//90 - rr)*1_000_000 + r.grid_west_m//90 + cc)
        arrival = np.full(mask.size, -1)
        arrival[cells] = np.repeat(seq.step.to_numpy(), sizes)
        rc = (px.row.to_numpy(), px.col.to_numpy())
        assert (px.row.between(0, r.grid_height - 1) & px.col.between(0, r.grid_width - 1)).all()
        assert np.array_equal(px.step, arrival.reshape(mask.shape)[rc])
        np.testing.assert_allclose(px.sample_weight_pixels, len(cells)/len(px), rtol=1e-6)
        grids = {}
        for group, n in [("terrain", 5), ("landcover", 1), ("landsat", 13), ("biodiversity", 5)]:
            with np.load(INTER / (group + "_grids") / (fid + ".npz"), allow_pickle=False) as pack:
                assert len(pack.files) == n
                for k, a in pack.items():
                    assert a.shape == mask.shape and not np.isinf(a).any()
                    grids[k] = a
        asp = np.radians(grids["aspect_deg"][rc])
        for k in px.columns[6:]:
            if k in ("northness", "eastness"):
                got = np.cos(asp) if k == "northness" else np.sin(asp)
            else:
                got = grids[{"landcover_2020":"landcover", "elevation_m":"dem"}.get(k, k)][rc]
            np.testing.assert_allclose(px[k], got, atol=1e-6, equal_nan=True)
        assert np.array_equal(np.where(regions == 1, 0, regions)[mask], grids["nat_region_id"][mask])
        item = px[PIX + ["nat_region_id"]].copy()
        item["region_checked"] = regions[rc]
        lookup.append(item)
        a = {k: v[mask] for k, v in grids.items()}
        for k in ("dem", "slope_deg", "aspect_deg", "hillshade", "tpi_m"):
            assert np.isfinite(a[k]).all()
        assert (a["landcover"] > 0).all()
        for k in ("caribou", "sara_crithab", "protected"):
            assert np.isclose(a[k+"_mask"].sum() * .81, e[k+"_overlap_ha"], atol=.001)
        np.testing.assert_allclose(a["nbr_pre"] - a["nbr_post1"], a["dnbr"], equal_nan=True)
        veg = (a["ndvi_pre"] >= .30) & np.isfinite(a["dnbr"])
        ref = veg & (a["dnbr"] < .10) & (a["ndvi_post1"] >= .30)
        assert np.array_equal(ref, a["is_refugium"])
        drop = a["ndvi_pre"] - a["ndvi_post1"]
        valid = (drop >= .05) & np.isfinite(a["ndvi_y2"])
        assert np.array_equal(valid, np.isfinite(a["recovery_ratio_y2"]))
        np.testing.assert_allclose(a["recovery_ratio_y2"][valid],
            np.clip((a["ndvi_y2"][valid] - a["ndvi_post1"][valid]) / drop[valid], -1, 2.5))
        assert np.isclose(np.isfinite(a["dnbr"]).mean(), e.landsat_valid_frac, atol=.000051)
        assert np.isclose(ref.sum()*.81, e.refugia_area_ha)
        if valid.any():
            assert np.isclose(np.median(a["recovery_ratio_y2"][valid]), e.recovery_ratio_y2_median, atol=.000051)
        else:
            assert pd.isna(e.recovery_ratio_y2_median)
        counts.update(map(int, a["landcover"]))
        checks.append(dict(fire_id=fid, season=r.season, steps=len(seq), full_pixels=len(cells), sample_pixels=len(px),
            full_valid_dnbr=np.isfinite(a["dnbr"]).sum(), sample_valid_dnbr=px.dnbr.count(),
            full_valid_recovery=valid.sum(), sample_valid_recovery=px.recovery_ratio_y2.count(),
            full_vegetated=veg.sum(), full_refugia=ref.sum(), full_boreal=(regions[mask]==1).sum(),
            full_still_unknown=(regions[mask]==0).sum(), sample_boreal=(regions[rc]==1).sum(),
            sample_still_unknown=(regions[rc]==0).sum(), **weather(r, ft)))
    audit = pd.DataFrame(checks)
    audit.to_csv(OUT / "by_fire.csv", index=False)
    print(audit.sum(numeric_only=True), counts)
    print("Unique grid positions", len(np.unique(np.concatenate(global_cells))))
    labels = pd.concat(lookup, ignore_index=True)
    print(pd.crosstab(labels.nat_region_id, labels.region_checked))
    labels.to_parquet(OUT / "region_check.parquet", compression="zstd", index=False)


if __name__ == "__main__":
    run()

