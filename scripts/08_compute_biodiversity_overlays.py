"""Phase 2 (Step 4): Compute exact spatial overlays of all 314 Alberta 2020-2026
wildfires with ECCC Boreal Caribou ranges, 2020 Caribou disturbance footprints,
CPCAD Protected Areas, SARA Critical Habitat, and Alberta Natural Subregions.

Uses fast 90m ESRI:102001 scanline rasterization (GDAL/rasterio) for giant
multi-million-vertex disturbance polygons instead of slow GEOS vector unions.

Outputs:
- data/interim/biodiversity_grids/{fire_id}.npz  (90m ESRI:102001 habitat masks)
- data/interim/alberta_fires_biodiversity.csv    (fire-level biodiversity metrics)
- data/processed/alberta_caribou_herd_disturbance_2020_2026.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from affine import Affine
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from shapely import make_valid, transform as shp_transform
from shapely.geometry import box, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
PROJ = Path(__file__).resolve().parents[1]
RAW_BIO_DIR = PROJ / "data" / "raw" / "biodiversity_gis"
MANIFEST_PATH = PROJ / "data" / "interim" / "alberta_fires_manifest.csv"
DAILY_DIR = PROJ / "data" / "spine" / "alberta-2020-2026"
FALLBACK_SCARS_DIR = ROOT / "wildfire-progression" / "results" / "alberta-2020-2026"
BIO_GRID_DIR = PROJ / "data" / "interim" / "biodiversity_grids"
OUT_FIRE_CSV = PROJ / "data" / "interim" / "alberta_fires_biodiversity.csv"
OUT_HERD_CSV = PROJ / "data" / "processed" / "alberta_caribou_herd_disturbance_2020_2026.csv"

CRS = "ESRI:102001"
CELL_M = 90.0
CELL_HA = (CELL_M * CELL_M) / 10_000.0
TO_GRID = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform

NAT_REGION_CODE = {
    "Boreal Forest": 1,
    "Foothills": 2,
    "Rocky Mountain": 3,
    "Canadian Shield": 4,
    "Parkland": 5,
    "Grassland": 6,
}


def load_projected_features(path: Path, validate: bool = False) -> list[tuple[object, dict]]:
    t0 = time.time()
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for feat in doc.get("features", []):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        g = shape(geom_raw)
        if g.is_empty:
            continue
        gp = shp_transform(g, TO_GRID, interleaved=False)
        if validate and not gp.is_valid:
            gp = make_valid(gp)
        if not gp.is_empty:
            out.append((gp, feat.get("properties") or {}))
    print(f"  Loaded {path.name}: {len(out)} features in {time.time() - t0:.1f}s", flush=True)
    return out


def load_all_modeled_scars(manifest: pd.DataFrame) -> dict[str, tuple[object, int]]:
    wanted = set(manifest["fire_id"])
    scars: dict[str, tuple[object, int]] = {}
    for year in range(2020, 2027):
        p = DAILY_DIR / str(year) / f"alberta-mapped-fire-scars-{year}.geojson"
        if not p.exists():
            p = FALLBACK_SCARS_DIR / str(year) / f"alberta-mapped-fire-scars-{year}.geojson"
        doc = json.loads(p.read_text(encoding="utf-8"))
        for feat in doc.get("features", []):
            props = feat.get("properties") or {}
            fid = str(props.get("fire_id", ""))
            if fid not in wanted or not feat.get("geometry"):
                continue
            g = shp_transform(shape(feat["geometry"]), TO_GRID, interleaved=False)
            if not g.is_empty:
                scars[fid] = (g, year)
    return scars


def build_caribou_herd_audit_raster(
    caribou_ranges: list[tuple[object, dict]],
    anthro_2020: list[tuple[object, dict]],
    total_2020: list[tuple[object, dict]],
    scars: dict[str, tuple[object, int]],
    nat_sub_geoms: list[object],
) -> pd.DataFrame:
    """Fast, exact 90m raster-based Caribou herd disturbance audit (2020 federal baseline vs 2026)."""
    anthro_by_herd: dict[str, list] = {}
    for g, p in anthro_2020:
        anthro_by_herd.setdefault(str(p.get("HERD", "")).strip(), []).append(g)

    total_by_herd: dict[str, list] = {}
    for g, p in total_2020:
        total_by_herd.setdefault(str(p.get("HERD", "")).strip(), []).append(g)

    scar_items = list(scars.items())
    scar_boxes = [box(*v[0].bounds) for _, v in scar_items]
    scar_tree = STRtree(scar_boxes)
    ab_tree = STRtree([box(*g.bounds) for g in nat_sub_geoms])

    herd_rows = []
    for r_geom, r_props in caribou_ranges:
        herd = str(r_props.get("HERD", "Unknown")).strip()
        code = str(r_props.get("CODE", "")).strip()

        minx, miny, maxx, maxy = r_geom.bounds
        w = int(math.ceil((maxx - minx) / CELL_M)) + 2
        h = int(math.ceil((maxy - miny) / CELL_M)) + 2
        west = math.floor(minx / CELL_M) * CELL_M
        north = math.ceil(maxy / CELL_M) * CELL_M
        affine = Affine(CELL_M, 0.0, west, 0.0, -CELL_M, north)

        range_mask = rasterize([(r_geom, 1)], out_shape=(h, w), transform=affine, fill=0, dtype="uint8") > 0

        # Clip to Alberta Natural Subregions so border-straddling ranges reflect Alberta
        ab_hits = ab_tree.query(box(minx, miny, maxx, maxy), predicate="intersects")
        if len(ab_hits) == 0:
            continue
        ab_mask = rasterize(
            [(nat_sub_geoms[int(i)], 1) for i in ab_hits],
            out_shape=(h, w), transform=affine, fill=0, dtype="uint8",
        ) > 0
        ab_range_mask = range_mask & ab_mask
        n_range = int(ab_range_mask.sum())
        if n_range < 120:  # skip tiny <100 ha border slivers outside Alberta
            continue

        # 2020 federal anthropogenic 500m buffered footprint
        a_list = anthro_by_herd.get(herd, [])
        if a_list:
            anthro_mask = (rasterize([(g, 1) for g in a_list], out_shape=(h, w), transform=affine, fill=0, dtype="uint8") > 0) & ab_range_mask
        else:
            anthro_mask = np.zeros((h, w), dtype=bool)

        # 2020 federal total disturbance (anthro + 40yr fire)
        t_list = total_by_herd.get(herd, [])
        if t_list:
            total20_mask = (rasterize([(g, 1) for g in t_list], out_shape=(h, w), transform=affine, fill=0, dtype="uint8") > 0) & ab_range_mask
        else:
            total20_mask = anthro_mask.copy()

        # Intersecting 2020-2026 wildfires
        hit_idx = scar_tree.query(box(minx, miny, maxx, maxy), predicate="intersects")
        fires_all_mask = np.zeros((h, w), dtype=bool)
        by_year_masks = {y: np.zeros((h, w), dtype=bool) for y in (2023, 2024, 2025)}
        n_fires_hit = 0
        for idx in hit_idx:
            _, (sg, yr) = scar_items[int(idx)]
            fm = (rasterize([(sg, 1)], out_shape=(h, w), transform=affine, fill=0, dtype="uint8") > 0) & ab_range_mask
            if fm.any():
                n_fires_hit += 1
                fires_all_mask |= fm
                if yr in by_year_masks:
                    by_year_masks[yr] |= fm

        updated_total_mask = total20_mask | fires_all_mask
        net_new_mask = fires_all_mask & (~total20_mask)

        range_ha = n_range * CELL_HA
        anthro_ha = int(anthro_mask.sum()) * CELL_HA
        total20_ha = int(total20_mask.sum()) * CELL_HA
        burned_ha = int(fires_all_mask.sum()) * CELL_HA
        net_new_ha = int(net_new_mask.sum()) * CELL_HA
        updated_ha = int(updated_total_mask.sum()) * CELL_HA

        pct_anthro20 = 100.0 * anthro_ha / range_ha
        pct_total20 = 100.0 * total20_ha / range_ha
        pct_total26 = 100.0 * updated_ha / range_ha

        herd_rows.append({
            "herd": herd,
            "code": code,
            "ab_range_area_ha": round(range_ha, 1),
            "anthro_500m_2020_ha": round(anthro_ha, 1),
            "anthro_500m_2020_pct": round(pct_anthro20, 2),
            "total_dist_2020_ha": round(total20_ha, 1),
            "total_dist_2020_pct": round(pct_total20, 2),
            "fires_2020_2026_count": n_fires_hit,
            "burned_2020_2026_ha": round(burned_ha, 1),
            "burned_2023_ha": round(int(by_year_masks[2023].sum()) * CELL_HA, 1),
            "burned_2024_ha": round(int(by_year_masks[2024].sum()) * CELL_HA, 1),
            "burned_2025_ha": round(int(by_year_masks[2025].sum()) * CELL_HA, 1),
            "net_new_disturbance_2020_2026_ha": round(net_new_ha, 1),
            "updated_total_dist_2026_ha": round(updated_ha, 1),
            "updated_total_dist_2026_pct": round(pct_total26, 2),
            "delta_disturbance_pct_pts": round(pct_total26 - pct_total20, 2),
            "exceeds_sara_35pct_2020": bool(pct_total20 > 35.0),
            "exceeds_sara_35pct_2026": bool(pct_total26 > 35.0),
            "margin_over_35pct_2026": round(pct_total26 - 35.0, 2),
        })

    return pd.DataFrame(herd_rows).sort_values("burned_2020_2026_ha", ascending=False).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    BIO_GRID_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HERD_CSV.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)
    print("Loading & projecting ECCC / Alberta biodiversity GIS layers (fast scanline mode)...", flush=True)
    caribou_ranges = load_projected_features(RAW_BIO_DIR / "eccc_caribou_ranges.geojson")
    caribou_anthro = load_projected_features(RAW_BIO_DIR / "eccc_caribou_anthro500m_2020.geojson")
    caribou_total = load_projected_features(RAW_BIO_DIR / "eccc_caribou_total_dist_2020.geojson")
    cpcad = load_projected_features(RAW_BIO_DIR / "eccc_cpcad_protected_areas.geojson")
    sara_ch = load_projected_features(RAW_BIO_DIR / "eccc_sara_critical_habitat.geojson")
    nat_sub = load_projected_features(RAW_BIO_DIR / "alberta_natural_subregions.geojson")

    # Build fast bbox-based STRtrees (avoids slow GEOS exact predicates on giant MultiPolygons!)
    tree_caribou = STRtree([box(*g.bounds) for g, _ in caribou_ranges])
    tree_anthro = STRtree([box(*g.bounds) for g, _ in caribou_anthro])
    tree_cpcad = STRtree([box(*g.bounds) for g, _ in cpcad])
    tree_sara = STRtree([box(*g.bounds) for g, _ in sara_ch])
    tree_natsub = STRtree([box(*g.bounds) for g, _ in nat_sub])

    print("Loading 314 modeled fire scars...", flush=True)
    scars = load_all_modeled_scars(manifest)

    # 1) Caribou Herd Disturbance Audit
    print("Computing Alberta Boreal Caribou herd disturbance audit (2020 vs 2026)...", flush=True)
    herd_df = build_caribou_herd_audit_raster(
        caribou_ranges, caribou_anthro, caribou_total, scars, [g for g, _ in nat_sub]
    )
    herd_df.to_csv(OUT_HERD_CSV, index=False)
    print(f"Saved Caribou herd audit: {OUT_HERD_CSV} ({len(herd_df)} Alberta herds, {time.time() - t0:.1f}s)\n", flush=True)
    print(herd_df[["herd", "ab_range_area_ha", "total_dist_2020_pct", "burned_2020_2026_ha", "updated_total_dist_2026_pct", "delta_disturbance_pct_pts"]].to_string(index=False))

    # 2) Per-fire 90m biodiversity masks & summary table
    print("\nRasterizing biodiversity & conservation masks onto all 314 fires (90m grids)...", flush=True)
    fire_rows = []
    for idx, row in manifest.iterrows():
        fid = str(row["fire_id"])
        rpath = Path(row["raster_path"])
        with rasterio.open(rpath if rpath.is_absolute() else PROJ / rpath) as src:
            burned_mask = src.read(1) > 0
            affine = src.transform
            h, w = burned_mask.shape
            cell_ha = (abs(float(affine.a)) * abs(float(affine.e))) / 10_000.0
            fb = src.bounds
        fire_box = box(fb.left, fb.bottom, fb.right, fb.top)
        n_burned = max(int(burned_mask.sum()), 1)

        def rast_labeled(layer_list, tree) -> tuple[np.ndarray, list[dict]]:
            idxs = tree.query(fire_box, predicate="intersects")
            if len(idxs) == 0:
                return np.zeros((h, w), dtype=np.uint8), []
            # Rasterize each candidate with unique 1-based index so we know WHICH features truly overlap burned pixels!
            shapes_hit = [(layer_list[int(i)][0], pos + 1) for pos, i in enumerate(idxs)]
            id_grid = rasterize(shapes_hit, out_shape=(h, w), transform=affine, fill=0, dtype="int32")
            hit_ids = set(np.unique(id_grid[burned_mask]).tolist())
            hit_ids.discard(0)
            props_hit = [layer_list[int(idxs[pos - 1])][1] for pos in sorted(hit_ids)]
            return (id_grid > 0).astype(np.uint8), props_hit

        caribou_mask, car_props = rast_labeled(caribou_ranges, tree_caribou)
        anthro_mask, _ = rast_labeled(caribou_anthro, tree_anthro)
        prot_mask, prot_props = rast_labeled(cpcad, tree_cpcad)
        sara_mask, sara_props = rast_labeled(sara_ch, tree_sara)

        # Natural regions & subregions via exact pixel majority on burned mask
        ns_idxs = tree_natsub.query(fire_box, predicate="intersects")
        nat_reg_grid = np.zeros((h, w), dtype=np.uint8)
        dom_nr = "Unknown"
        dom_nsr = "Unknown"
        if len(ns_idxs) > 0:
            ns_shapes = [(nat_sub[int(i)][0], pos + 1) for pos, i in enumerate(ns_idxs)]
            ns_grid = rasterize(ns_shapes, out_shape=(h, w), transform=affine, fill=0, dtype="int32")
            nr_lookup = np.zeros(len(ns_idxs) + 1, dtype=np.uint8)
            for pos, i in enumerate(ns_idxs, 1):
                nr_name = str(nat_sub[int(i)][1].get("NRNAME", "Unknown")).strip()
                nr_lookup[pos] = NAT_REGION_CODE.get(nr_name, 0)
            nat_reg_grid = nr_lookup[ns_grid]
            vals = ns_grid[burned_mask]
            vals = vals[vals > 0]
            if len(vals) > 0:
                best_pos = int(np.bincount(vals).argmax())
                best_props = nat_sub[int(ns_idxs[best_pos - 1])][1]
                dom_nr = str(best_props.get("NRNAME", "Unknown")).strip()
                dom_nsr = str(best_props.get("NSRNAME", "Unknown")).strip()

        np.savez_compressed(
            BIO_GRID_DIR / f"{fid}.npz",
            caribou_mask=caribou_mask,
            caribou_anthro2020_mask=anthro_mask,
            protected_mask=prot_mask,
            sara_crithab_mask=sara_mask,
            nat_region_id=nat_reg_grid,
        )

        b_car = int((caribou_mask[burned_mask] > 0).sum())
        b_anth = int(((caribou_mask[burned_mask] > 0) & (anthro_mask[burned_mask] > 0)).sum())
        b_prot = int((prot_mask[burned_mask] > 0).sum())
        b_sara = int((sara_mask[burned_mask] > 0).sum())

        herds = sorted({str(p.get("HERD", "")).strip() for p in car_props if p.get("HERD")})
        prot_names = sorted({str(p.get("NAME_E", "")).strip() for p in prot_props if p.get("NAME_E")})
        has_ipca = any(str(p.get("IPCA", "")).strip().lower() not in ("", "0", "no", "none", "null") for p in prot_props)
        sara_species = sorted({
            f"{str(p.get('CommName_E', '')).strip()} ({str(p.get('Population_E', '')).strip()})"
            if p.get("Population_E") else str(p.get("CommName_E", "")).strip()
            for p in sara_props if p.get("CommName_E")
        })

        fire_rows.append({
            "fire_id": fid,
            "season": int(row["season"]),
            "dominant_natural_region": dom_nr,
            "dominant_natural_subregion": dom_nsr,
            "caribou_overlap_ha": round(b_car * cell_ha, 2),
            "caribou_overlap_frac": round(b_car / n_burned, 4),
            "caribou_herds": "; ".join(herds),
            "caribou_anthro_compound_ha": round(b_anth * cell_ha, 2),
            "caribou_anthro_compound_frac": round(b_anth / max(b_car, 1), 4) if b_car > 0 else 0.0,
            "protected_overlap_ha": round(b_prot * cell_ha, 2),
            "protected_overlap_frac": round(b_prot / n_burned, 4),
            "protected_area_names": "; ".join(prot_names[:10]),
            "has_ipca": bool(has_ipca),
            "sara_crithab_overlap_ha": round(b_sara * cell_ha, 2),
            "sara_crithab_overlap_frac": round(b_sara / n_burned, 4),
            "sara_species_count": len(sara_species),
            "sara_species_list": "; ".join(sara_species[:15]),
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(manifest):
            print(f"  Biodiversity overlay progress: {idx + 1}/{len(manifest)} fires ({time.time() - t0:.1f}s)", flush=True)

    bio_df = pd.DataFrame(fire_rows).sort_values(["season", "fire_id"]).reset_index(drop=True)
    bio_df.to_csv(OUT_FIRE_CSV, index=False)

    print(f"\nSaved fire biodiversity table: {OUT_FIRE_CSV} ({len(bio_df)} fires)")
    print(f"Total Caribou range burned (2020-2026):      {bio_df['caribou_overlap_ha'].sum():,.1f} ha ({(bio_df['caribou_overlap_ha'] > 0).sum()} fires)")
    print(f"Total Protected Area burned (2020-2026):     {bio_df['protected_overlap_ha'].sum():,.1f} ha ({(bio_df['protected_overlap_ha'] > 0).sum()} fires)")
    print(f"Total SARA Critical Habitat burned (2020-26):{bio_df['sara_crithab_overlap_ha'].sum():,.1f} ha ({(bio_df['sara_crithab_overlap_ha'] > 0).sum()} fires)")
    print("\nBurned fires by Alberta Natural Region:")
    print(bio_df["dominant_natural_region"].value_counts().to_string())


if __name__ == "__main__":
    main()
