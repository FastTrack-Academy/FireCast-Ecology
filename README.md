# Wildfire Behavior Regimes, Ecosystem Recovery & Biodiversity Resilience in Alberta (2020–2026)

**STEM Fellowship National High School Big Data & AI Challenge (BDC 2026)**  
*Theme: "Preserving Biodiversity and Advancing Land's Environmental Resilience Using Open Data, Satellite Intelligence and AI"*

> **Start Here (Student Onboarding):**
> 1. Read the 5-page visual briefing packet: **[`docs/BDC_2026_Alberta_Wildfire_Resilience_Handover.pdf`](docs/BDC_2026_Alberta_Wildfire_Resilience_Handover.pdf)**
> 2. Open **[`docs/study_architecture_visual.html`](docs/study_architecture_visual.html)** in your browser for interactive architecture tabs and the live **12-hour Temporal-to-Spatial Pixel Bridge** simulator.

---

## Core Research Question & Study Design

**Not every burned hectare is ecologically equal.** Between 2020 and 2026, wildfires burned **4.37 million hectares** across 314 reconstructed Alberta events—overlapping **1.65M ha of threatened Boreal Woodland Caribou range** and **1.96M ha of federal SARA Species-at-Risk Critical Habitat**.

We connect **12-hour satellite fire-progression dynamics** to **pixel-level post-fire ecosystem resilience and biodiversity triage**:
- **Hypothesis 1 (Land Resilience):** Do 12-hour Hidden Markov Model (HMM) **Extreme-Growth** fire regimes drive higher crown/peat burn severity (`dNBR`) and slower multi-year vegetation recovery (`NDVI`, 1–6 years post-fire)—even after controlling for pre-fire forest/wetland type, terrain, and total fire size?
- **Hypothesis 2 (Biodiversity & Caribou):** Do sustained Extreme-Growth fire states erase internal **unburned fire refugia** (islands wildlife need to survive and recolonize) and compound industrial disturbance across Alberta's **12 Boreal Woodland Caribou herds** beyond Canada's **35% SARA disturbance limit**?

![Figure 1 — Study Design & Logic Flow](docs/figures/Figure1_Study_Design.svg)

---

## Multi-Source 90 m Alberta GIS Data Cube

All eight open datasets are projected onto a single shared equal-area grid (**Canada Albers `ESRI:102001`, 90 m × 90 m = 0.81 ha/pixel**) and linked cleanly by `(fire_id, step)` in time and `(fire_id, row, col)` in space:

![Figure 2 — 90 m Dataset Integration Cube](docs/figures/Figure2_Dataset_Integration_Cube.svg)

---

## Two-Stage AI Architecture & Temporal-to-Spatial Pixel Bridge

Because every 90 m burned cell has a reconstructed 12-hour arrival step `t` (`label_new_cells`), Stage A's decoded temporal HMM regime `S(t)` and posterior `P(Extreme_t)` project directly onto the 2D spatial map to feed Stage B's ecological resilience models (`GroupKFold` by `fire_id` + SHAP ablation) and Stage C's **Biodiversity Restoration Priority Index (BRPI)**:

![Figure 3 — Two-Stage AI Model Feed](docs/figures/Figure3_Model_Feed_Architecture.svg)

---

## Project Progress Log

### Milestone 0 — 2020–2026 Alberta Fire Progression Spine (`DONE ✓`)
- Extended the NASA ABoVE fire-arrival reconstruction methodology (MODIS + VIIRS FIRMS detections + inverse-distance weighting on a 90 m `ESRI:102001` grid, benchmarked against NASA ABoVE 2019 in `scripts/reconstruction/compare_above.py`) across **all of Alberta (2020–2026)** using NRCan NBAC (2020–2025) and provisional Alberta Wildfire perimeters (2026).
- Reconstructed **314 multi-day fires** covering **4,366,272.6 ha** (~99.4% of all mapped burned area across 1,415 provincial scars) at both **daily** (`burn-date-rasters/*.tif`) and **regular 12-hour UTC** (`alberta-YYYY-12h.parquet`, **14,245 steps**) resolution (`data/spine/`).

### Phase 1 — 12-Hour Geometry, Topography & ERA5 Fire-Weather Pipeline (`DONE ✓` · Dec 2026)
- **`scripts/00_audit_alberta_fires.py`**: Audited all 314 fire sequences, verified 100% raster presence, and built `data/interim/alberta_fires_manifest.csv`.
- **`scripts/01_extract_geometry_12h.py`**: Computed exact 12h progression dynamics on the 90 m masks (`delta_area_ha`, 4-neighbor `perimeter_m`, `delta_perimeter`, `shape_complexity`, `centroid_shift_m`, `front_advance_m`, MODIS/VIIRS `hotspot_count`, and Alberta daytime/nighttime window).
- **`scripts/02_fetch_dem_and_terrain.py`**: Downloaded all 100 ESA Copernicus GLO-90 DEM tiles covering Alberta fires, reprojected onto each fire's 90 m grid (`elevation`, `slope`, `aspect`, `hillshade`, 450 m `TPI`), and extracted active-front terrain metrics per 12h step.
- **`scripts/03_fetch_weather_12h.py`**: Pulled hourly ERA5 / ERA5-Land weather from Open-Meteo Archive for all 314 fires and aggregated exact 12h `temperature`, `VPD`, `RH`, `wind speed/gusts/u/v`, `precipitation`, `shortwave radiation`, `ET0`, `soil moisture`, plus strictly causal `24h / 72h / 7d` antecedent drought memory.
- **`scripts/04_build_phase1_dataset.py`**: Merged & validated **`data/processed/alberta_12h_hmm_ready_2020_2026.parquet`** (**14,245 rows × 79 cols**, `0` NaNs/Infs, strict 12h cadence) and **`alberta_daily_hmm_ready_2020_2026.parquet`** (**7,272 rows × 57 cols**).

### Phase 2 — Satellite Burn Severity, Multi-Year NDVI Recovery & Biodiversity Fusion (`DONE ✓` · Dec 2026)
- **`scripts/cog_reader.py` & `06_extract_landcover.py`**: Streamed **NRCan 2020 Land Cover of Canada (30 m NALCMS)** onto all 314 90 m grids. Area-weighted burned fuel mix: **47.3% conifer**, **20.3% boreal wetland/peatland (~886k ha!)**, **15.3% mixedwood**, **14.7% shrub/grassland**.
- **`scripts/07_extract_landsat_severity_recovery.py`**: Streamed cloud-masked **Landsat 8/9 Collection 2 Level-2** growing-season composites (2019–2026) via Microsoft Planetary Computer STAC across all 314 fires (**99.96% mean cloud-free pixel coverage; 314/314 fires ≥ 96.5% valid**):
  - **35.8%** of total burned area experienced **Moderate-High or High burn severity** (`dNBR ≥ 0.44`; median `dNBR = 0.362`).
  - Only **9.74%** (**423,810 ha**) of pre-fire vegetated area survived inside scars as **unburned internal fire refugia**.
  - Across the **234-fire multi-year recovery cohort (2020–2024, 3.74M ha)**, area-weighted Year+2 NDVI recovery is **19.9%**, reaching **35.5%** by summer 2026 (`+0.035 NDVI/yr`).
- **`scripts/05_download_biodiversity_layers.py` & `08_compute_biodiversity_overlays.py`**: Ingested 931 MB of official federal/provincial GIS (ECCC Boreal Caribou Ranges, 2020 500 m Anthropogenic Disturbance, 2020 Total Disturbance, CPCAD Protected Areas, SARA Critical Habitat, and Alberta Natural Subregions):
  - **1,959,964 ha** (**44.9%** of all burned area; 146 fires) overlapped federal **SARA Critical Habitat**.
  - **1,649,902 ha** (129 fires) overlapped **Boreal Woodland Caribou ranges**.
  - **1,440,685 ha** (91 fires) overlapped **CPCAD Protected & Conserved Areas**.
  - Completed the **2020 vs. 2026 Boreal Caribou Herd Disturbance Audit** (`data/processed/alberta_caribou_herd_disturbance_2020_2026.csv`): **all 12 Alberta herds** exceed the federal 35% SARA threshold, led by **Caribou Mountains (+15.33 pts → 71.53%)** and **Bistcho (+8.10 pts → 84.66%)**.
- **`scripts/09_build_phase2_dataset.py` & `10_export_90m_pixel_sample.py`**: Validated **`data/processed/alberta_fires_ecology_biodiversity_2020_2026.parquet`** (**314 fires × 79 cols**) and exported a portable **235,307-pixel stratified 90 m sample** (**`alberta_90m_pixel_sample_2020_2026.parquet`**, 17.9 MB) so students can run Phases 3 & 4 immediately after cloning without downloading 1.2 GB of raw rasters.
- **Handover & Web Packaging (`DONE ✓`)**: Packaged standalone **FireCast-Eco** Next.js frontend in `web/` (configured via root `netlify.toml`) and generated the 5-page handover PDF & SVG figures (`scripts/11_build_handover_docs.py`).

### Phase 3A Gaussian HMM

Open the [executed notebook](notebooks/03_Alberta_Gaussian_HMM.ipynb) or its [offline HTML review](notebooks/03_Alberta_Gaussian_HMM.html). The [model report](reports/phase3_hmm/README.md) lists the fitted parameters, diagnostics, state probabilities and reproduction commands. Review the [data audit](docs/phase12-audit/README.md) for the corrected precipitation fields and retrospective source limitations.

### Current Status & Upcoming Phases

| Phase | Status | Focus & Key Deliverables |
| :--- | :---: | :--- |
| **Phase 1** | `DONE ✓` | 12h fire progression geometry, Copernicus GLO-90 terrain & Open-Meteo ERA5 weather/drought (`14,245 × 79`) |
| **Phase 2** | `DONE ✓` | NRCan Land Cover, Landsat 8/9 `dNBR` & multi-yr `NDVI` recovery, refugia, ECCC Caribou/CPCAD/SARA overlays & 235k pixel sample |
| **Phase 3** | **First fit complete** | Validated 48 Gaussian HMM configurations within **2020–2023** and evaluated frozen models on **2024–2026**. The 12-state diagonal fit, filtered and smoothed probabilities, retrospective growth benchmark and sample pixel lookup are available. Live forecasting still needs as-of inputs. |
| **Phase 4** | `TODO` | `GroupKFold(fire_id)` XGBoost/LightGBM + SHAP ablation (*Controls* vs. *Controls + HMM*) for `dNBR`, 2-yr `NDVI` recovery & refugia; compute **BRPI** triage rankings & 2025–2026 scar failure forecasts |
| **Phase 5** | `TODO` | Upgrade `web/` (**FireCast-Eco**) with Alberta 2020–2026 fires, Phase 3 12h HMM, map toggles (`dNBR`, Caribou, BRPI), NDVI curves & Netlify deploy |
| **Phase 6** | `TODO` | *STEM Fellowship Journal* manuscript, BDC Research Poster (with Netlify QR code), and 3-Minute Thesis (3MT) pitch |

---

## Repository Layout

```text
bdc-alberta-resilience/
├── docs/
│   ├── BDC_2026_Alberta_Wildfire_Resilience_Handover.pdf   # 5-page visual handover briefing
│   ├── study_architecture_visual.html                      # Interactive visual blueprint & Pixel Bridge simulator
│   └── figures/                                            # Standalone vector SVGs (Figures 1–3) for poster/paper
├── data/
│   ├── spine/                                              # Reconstructed 2020–2026 12h Parquets & 314 90m burn-date GeoTIFFs
│   ├── interim/                                            # Fire manifest & per-modality summary tables
│   └── processed/                                          # READY-TO-MODEL DATASETS (0 NaNs, verified):
│       ├── alberta_12h_hmm_ready_2020_2026.parquet         #   14,245 rows × 79 cols (Stage A 12h HMM input)
│       ├── alberta_daily_hmm_ready_2020_2026.parquet       #    7,272 rows × 57 cols (daily comparison table)
│       ├── alberta_fires_ecology_biodiversity_2020_2026.*  #      314 fires × 79 cols (Phase 2 master table)
│       ├── alberta_caribou_herd_disturbance_2020_2026.csv  #       12 Alberta Boreal Caribou herds (2020 vs 2026 SARA audit)
│       ├── alberta_90m_pixel_sample_2020_2026.parquet      #  235,307 stratified 90m pixels across all 314 fires (Stage B ML)
│       ├── phase1_data_report.json                         #   Phase 1 integrity & diurnal report
│       └── phase2_ecology_report.json                      #   Phase 2 coverage & biodiversity report
├── scripts/
│   ├── 00_audit_alberta_fires.py .. 11_build_handover_docs.py
│   ├── cog_reader.py                                       # Pure-HTTPS byte-range Cloud-Optimized GeoTIFF reader
│   └── reconstruction/                                     # Core MODIS/VIIRS + NBAC fire-progression reconstruction code
├── web/                                                    # FireCast-Eco standalone Next.js frontend (Phase 5 target)
├── netlify.toml                                            # Ready-to-deploy Netlify static config (base = "web")
└── requirements.txt                                        # Python 3.11+ scientific & geospatial dependencies
```

---

## Quickstart for Students

### 1. Python Data & AI Environment (Python 3.11+)

Using [`uv`](https://docs.astral.sh/uv/) (recommended) or standard `venv`:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv -r requirements.txt
```

Quick check in Python / Jupyter (works immediately after `git clone`—no raw downloads needed):

```python
import pandas as pd

hmm_12h = pd.read_parquet("data/processed/alberta_12h_hmm_ready_2020_2026.parquet")
fires_eco = pd.read_parquet("data/processed/alberta_fires_ecology_biodiversity_2020_2026.parquet")
pixels_90m = pd.read_parquet("data/processed/alberta_90m_pixel_sample_2020_2026.parquet")
caribou = pd.read_csv("data/processed/alberta_caribou_herd_disturbance_2020_2026.csv")

print(hmm_12h.shape, fires_eco.shape, pixels_90m.shape)
```

*(Note: Heavy raw caches in `data/raw/` and full per-fire `.npz` grids in `data/interim/*_grids/` are excluded from Git via `.gitignore` to keep the repository fast and lightweight; running `scripts/02`–`08` regenerates them automatically if ever needed.)*

### 2. FireCast-Eco Web Platform (`web/`, Node.js 22 LTS)

```bash
cd web
npm ci
npm test
npm run dev
```

Open `http://127.0.0.1:3000` (see [`web/README.md`](web/README.md) for Phase 5 upgrade instructions).
