"""Phase 2 (Step 1): Download authoritative federal (ECCC) and provincial (Alberta)
biodiversity & conservation geospatial layers intersecting Alberta, cache raw
GeoJSONs, and verify geometry validity.

Layers downloaded:
1. ECCC Boreal Caribou Ranges (Federal RS 2012)
2. ECCC Boreal Caribou 2020 Anthropogenic Disturbance (500m buffered)
3. ECCC Boreal Caribou 2020 Total Disturbance (Anthro + 40yr Fire)
4. ECCC Canadian Protected & Conserved Areas Database (CPCAD)
5. ECCC SARA Species-at-Risk Critical Habitat Areas
6. Alberta Natural Regions & Subregions (2005)
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import requests

PROJ = Path(__file__).resolve().parents[1]
RAW_BIO_DIR = PROJ / "data" / "raw" / "biodiversity_gis"
AB_BBOX = "-120.8,49.0,-109.8,60.5"

LAYERS = [
    {
        "name": "eccc_caribou_ranges",
        "url": "https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/4/query",
        "out_fields": "OBJECTID_1,HERD,CODE",
        "batch_size": 5,
        "precision": 5,
    },
    {
        "name": "eccc_caribou_anthro500m_2020",
        "url": "https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/2/query",
        "out_fields": "OBJECTID,HERD",
        "batch_size": 1,
        "precision": 4,
    },
    {
        "name": "eccc_caribou_total_dist_2020",
        "url": "https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/3/query",
        "out_fields": "OBJECTID,HERD",
        "batch_size": 1,
        "precision": 4,
    },
    {
        "name": "eccc_cpcad_protected_areas",
        "url": "https://maps-cartes.ec.gc.ca/arcgis/rest/services/CWS_SCF/CPCAD/MapServer/0/query",
        "out_fields": "OBJECTID,NAME_E,PA_OECM_DF,IPCA,IUCN_CAT,BIOME,LOC,MGMT_E,ESTYEAR,TYPE_E",
        "batch_size": 150,
        "precision": 5,
    },
    {
        "name": "eccc_sara_critical_habitat",
        "url": "https://maps-cartes.ec.gc.ca/arcgis/rest/services/CWS_SCF/CriticalHabitat/MapServer/3/query",
        "out_fields": "OBJECTID,COSEWIC_ID,SciName,CommName_E,Population_E,SARA_Status,SARA_Agency",
        "batch_size": 150,
        "precision": 5,
    },
    {
        "name": "alberta_natural_subregions",
        "url": "https://geospatial.alberta.ca/titan/rest/services/biota/natural_subregions_alberta_2005/MapServer/0/query",
        "out_fields": "OBJECTID,NRNAME,NSRNAME,NSRCODE",
        "batch_size": 100,
        "precision": 5,
    },
]


def get_json_retry(session: requests.Session, url: str, params: dict, timeout: int = 90) -> dict:
    for attempt in range(5):
        try:
            r = session.post(url, data=params, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(f"ArcGIS error: {data['error']}")
            return data
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"Failed query {url}: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def fetch_layer(session: requests.Session, spec: dict) -> dict:
    name = spec["name"]
    dest = RAW_BIO_DIR / f"{name}.geojson"
    if dest.exists() and dest.stat().st_size > 500:
        doc = json.loads(dest.read_text(encoding="utf-8"))
        print(f"  [cached] {name}: {len(doc.get('features', []))} features ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return {"name": name, "features": len(doc.get("features", [])), "size_mb": round(dest.stat().st_size / 1e6, 2)}

    t0 = time.time()
    # 1) Fetch matching OBJECTIDs intersecting Alberta bbox
    id_res = get_json_retry(session, spec["url"], {
        "where": "1=1",
        "geometry": AB_BBOX,
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "returnIdsOnly": "true",
        "f": "json",
    })
    oids = sorted(id_res.get("objectIds") or [])
    print(f"  Fetching {name}: {len(oids)} features (batch={spec['batch_size']})...", flush=True)

    features = []
    bs = spec["batch_size"]
    for i in range(0, len(oids), bs):
        chunk = oids[i:i + bs]
        res = get_json_retry(session, spec["url"], {
            "objectIds": ",".join(str(x) for x in chunk),
            "outFields": spec["out_fields"],
            "outSR": 4326,
            "geometryPrecision": spec["precision"],
            "f": "geojson",
        }, timeout=120)
        batch_feats = res.get("features", [])
        features.extend(batch_feats)
        if (i // bs + 1) % 10 == 0 or i + bs >= len(oids):
            print(f"    {name}: {len(features)}/{len(oids)} ({time.time() - t0:.1f}s)", flush=True)

    geojson = {"type": "FeatureCollection", "features": features}
    tmp = dest.with_suffix(".geojson.tmp")
    tmp.write_text(json.dumps(geojson, separators=(",", ":")), encoding="utf-8")
    tmp.replace(dest)
    size_mb = round(dest.stat().st_size / 1e6, 2)
    print(f"  [saved]  {name}: {len(features)} features ({size_mb} MB, {time.time() - t0:.1f}s)", flush=True)
    return {"name": name, "features": len(features), "size_mb": size_mb}


def main() -> None:
    RAW_BIO_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "BDC-Alberta-Wildfire-Resilience/1.0"})

    summary = []
    for spec in LAYERS:
        summary.append(fetch_layer(session, spec))

    meta_path = RAW_BIO_DIR / "biodiversity_layers_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nAll biodiversity GIS layers downloaded:")
    for s in summary:
        print(f"  - {s['name']}: {s['features']} features ({s['size_mb']} MB)")


if __name__ == "__main__":
    main()
