"""Offline inventory and source checks. Run from the BDC checkout with the project Python."""
import hashlib
import json
from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/phase12-audit"
DATA = ROOT / "data"
OTHER = ROOT.parent / "wildfire-progression/results"


def digest(p):
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tracked = set(subprocess.check_output(["git", "ls-files", "data"], cwd=ROOT, text=True).splitlines())
    sources = [f for f in DATA.rglob("*") if f.is_file()]
    extras = [p for folder in OTHER.glob("alberta*") if folder.is_dir()
              for p in folder.rglob("*") if p.is_file()]
    rows = []
    for f in sorted(sources + extras):
        local = f.is_relative_to(ROOT)
        path = f.relative_to(ROOT).as_posix() if local else "../" + f.relative_to(ROOT.parent).as_posix()
        rows.append(dict(path_from_project=path, location=("tracked" if path in tracked else "local cache")
                         if local else "sibling release", bytes=f.stat().st_size, sha256=digest(f)))
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "inventory.csv", index=False)
    print(inv.groupby("location").bytes.agg(["size", "sum"]))
    signatures = inv.set_index("path_from_project").sha256
    for f in (DATA / "spine").rglob("*"):
        if f.suffix in [".parquet", ".csv", ".tif"]:
            rel = f.relative_to(DATA / "spine").as_posix()
            assert signatures["data/spine/" + rel] == signatures["../wildfire-progression/results/" + rel], rel
    raw = DATA / "raw"
    gis = raw / "biodiversity_gis"
    for item in json.loads((gis / "biodiversity_layers_summary.json").read_bytes()):
        doc = json.loads((gis / (item["name"] + ".geojson")).read_bytes())
        features = doc["features"]
        assert len(features) == item["features"] and all(f.get("geometry") for f in features)
        print(item["name"], len(features), list(features[0]["properties"]))
        if "cpcad" in item["name"]:
            print(pd.Series([str(f["properties"]["IPCA"]) for f in features]).value_counts())
        del features, doc
    manifest = pd.read_csv(DATA / "interim/alberta_fires_manifest.csv")
    tiles = {t.replace("_COG_10_", "_COG_30_") for s in manifest.dem_tiles for t in s.split(";")}
    assert tiles == {f.stem for f in (raw / "cop_dem_glo90").glob("*.tif")}
    for tile in tiles:
        with rasterio.open(raw / "cop_dem_glo90" / (tile + ".tif")) as src:
            assert src.crs and src.count == 1 and src.read(1, masked=True).count() > 0
    annual = []
    for year in range(2020, 2027):
        d = OTHER / "alberta-2020-2026" / str(year)
        cat = pd.read_csv(d / f"alberta-fire-catalog-{year}.csv")
        scars = json.loads((d / f"alberta-mapped-fire-scars-{year}.geojson").read_bytes())["features"]
        assert set(cat.fire_id) == {s["properties"]["fire_id"] for s in scars if s["geometry"]}
        modeled = set(cat.loc[cat.status == "modeled", "fire_id"])
        assert modeled == set(manifest.loc[manifest.season == year, "fire_id"])
        points = pd.read_csv(d / f"alberta-hotspots-{year}.csv", low_memory=False)
        assert points.timestamp.notna().all()
        annual.append(dict(season=year, mapped_scars=len(cat), modeled=len(modeled),
                           provincial_hotspots=len(points), nrt_points=(points.quality == "nrt").sum()))
    pd.DataFrame(annual).to_csv(OUT / "source_counts.csv", index=False)
    print(annual)


if __name__ == "__main__":
    main()

