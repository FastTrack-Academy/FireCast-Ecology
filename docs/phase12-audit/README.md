# Alberta wildfire resilience | Phase 1 and 2 data audit

**BDC 2026 · Snapshot checked 18 December 2026 · Project revision 60fe80c**

**You can begin a retrospective Phase 3 study with the files on this computer.** All five analytical tables, 314 fire rasters and 1,256 terrain and ecology grids are present. The 31 proposed HMM inputs are finite across 14,245 intervals. All 235,307 sampled pixels match their reconstructed arrival step and source grids. Two issues affect analysis immediately. Use the checked weather intervals before fitting and use the checked natural regions before ecological modeling. The underlying collection was left unchanged.

The [five-page plan](../BDC_2026_Alberta_Wildfire_Resilience_Handover.pdf) matches the supplied PDF by SHA-256. Its completion statement covers the derived products. A fully offline rebuild from original satellite observations is **partially supported**, and no model performance or field accuracy follows from these data checks.

## 1. Where to start

The [project root](../../) is `C:\Users\61913\Desktop\FastTrack\Bill Gu\WAICY Wildfire\bdc-alberta-resilience`. Paths in the inventory are relative to this folder. Start with Parquet to preserve timestamps and numeric types. CSV copies of the 12-hour and fire tables match their Parquets within numeric precision.

| Use | Local file | Rows × columns | Unique key |
|---|---|---:|---|
| Phase 3 sequences | [alberta_12h_hmm_ready_2020_2026.parquet](../../data/processed/alberta_12h_hmm_ready_2020_2026.parquet) | 14,245 × 79 | `fire_id, step` |
| Daily comparison | [alberta_daily_hmm_ready_2020_2026.parquet](../../data/processed/alberta_daily_hmm_ready_2020_2026.parquet) | 7,272 × 57 | `fire_id, local_date` |
| Fire-level ecology and coverage | [alberta_fires_ecology_biodiversity_2020_2026.parquet](../../data/processed/alberta_fires_ecology_biodiversity_2020_2026.parquet) | 314 × 79 | `fire_id` |
| Phase 4 sample | [alberta_90m_pixel_sample_2020_2026.parquet](../../data/processed/alberta_90m_pixel_sample_2020_2026.parquet) | 235,307 × 28 | `fire_id, row, col` |
| Range-level scenario | [alberta_caribou_herd_disturbance_2020_2026.csv](../../data/processed/alberta_caribou_herd_disturbance_2020_2026.csv) | 12 × 19 | `code` or `herd` |

**Audit files** · [File locations and SHA-256](inventory.csv) · [Field dictionary](fields.csv) · [Checks by fire](by_fire.csv) · [Source counts by year](source_counts.csv) · [Weather differences](weather_changes.csv)

The dictionary covers 475 field entries across 14 table types including interim tables and the two annual series. Filter `hmm31_order` to nonblank values and sort numerically to recover the exact 31 proposed inputs. `by_fire.csv` reports counts of valid cells, hourly coverage and region gaps for each event. The [original Phase 1 report](../../data/processed/phase1_data_report.json) and [Phase 2 report](../../data/processed/phase2_ecology_report.json) are earlier pipeline summaries.

### Checks that change the next analysis

| Finding | Evidence and action |
|---|---|
| Weather totals are one hour early | Script 03 treats every timestamp as a window start. [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) describes precipitation, rain, snow, shortwave radiation and reference evapotranspiration as preceding-hour values. For 00–12 UTC, sum the observations ending 01 through 12. Keep instantaneous observations at 00 through 11. For a prior 24-hour rainfall total ending at 00, include that 00 observation. |
| The difference is material | Reproduced the original seven columns from cached hours, then regrouped them. Precipitation changes in **2,512** steps by up to **11.9 mm**, radiation in **14,206**, ET₀ in **14,192** and 7-day precipitation in **2,760**. [Hour-ending values](weather_hour_ending.parquet) has the three keys plus seven replacement fields. Rebuild daily aggregates from adjusted intervals for comparisons. |
| Boreal pixels were coded as unknown | [Script 08](../../scripts/08_compute_biodiversity_overlays.py) expects `Boreal Forest`. The input `NRNAME` says `Boreal`. Reprojecting and rasterizing all 420 features identified **180,230** of 180,507 zero-coded sample rows as Boreal. **277** remain unknown across 12 fires. At full scale the corresponding counts are 4,244,732 Boreal and 2,733 unresolved cells. |
| Region repair | [Checked sample lookup](region_check.parquet) preserves original `nat_region_id` and adds `region_checked`. Codes are 0 unknown, 1 Boreal, 2 Foothills, 3 Rocky Mountain, 4 Canadian Shield, 5 Parkland, 6 Grassland. Use categorically. For future exports, add the Boreal alias to script 08 and regenerate masks and sample. Replacing every zero with one would misclassify edge cells. |
| Recovery missingness changes the cohort | Use separate eligibility rules per outcome in section 4. Never substitute zero for an unavailable recovery target. |
| Real-time prediction requires new inputs | The reconstructed scar, interval labels, weather location and front terrain incorporate information from the completed fire. Treat this release as retrospective. See section 5 for forecast design. |

Use the [tested Python loading example](../../scripts/preview_phase3_inputs.py) from the project root with `.venv\Scripts\python.exe scripts\preview_phase3_inputs.py`. It applies the two lookup tables **in memory**, checks cardinalities and prints the split and target counts. It does not write new training data or fit a model.

## 2. Coverage and representativeness

| Season | Mapped scars | Modeled fires | 12 h rows | Event area (ha) | Sample cells | Valid sample Y+2 ratios |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | 80 | 5 | 196 | 4,139.91 | 1,384 | 788 |
| 2021 | 210 | 18 | 304 | 46,673.82 | 6,841 | 6,235 |
| 2022 | 227 | 46 | 1,671 | 137,154.06 | 18,694 | 17,611 |
| 2023 | 250 | 85 | 5,719 | 2,761,718.49 | 103,575 | 89,907 |
| 2024 | 266 | 80 | 3,472 | 787,423.68 | 57,391 | 44,066 |
| 2025 | 259 | 67 | 2,788 | 605,040.03 | 44,249 | 0 |
| 2026 provisional | 123 | 13 | 95 | 24,122.61 | 3,173 | 0 |
| **Total** | **1,415** | **314** | **14,245** | **4,366,272.60** | **235,307** | **158,607** |

The modeled events represent 22.2% of catalogued scars and 99.41% of their summed **vector** area. The other 1,101 records have no hotspot evidence (687), one detected day (339), no hotspot within 250 m (40), or insufficient progression (35). Generalize primarily to mapped, multi-day fires with satellite evidence. The provisional 2026 subset has just 13 events and 95 steps. Its latest interval starts August 25.

**Area has two meanings.** The event total uses 5,390,460 reconstructed cell assignments × 0.81 ha. Taking the union by projected location leaves 5,366,445 distinct cells, or **4,346,820.45 ha**. Repeated footprints account for 19,452.15 ha of the event sum. Use event sums for exposure over fires and a spatial union for land area touched at least once. Vector boundaries also differ slightly from the raster approximation.

## 3. Sources, files and relationships

### Phase 1 · Fire sequence, terrain and weather

**Perimeters and detections.** The [daily release notes](../../data/spine/alberta-2020-2026/README.md) trace 301 events to [NRCan National Burned Area Composite](https://cwfis.cfs.nrcan.gc.ca/downloads/nbac/) dated May 13, 2026 and 13 to [Alberta Wildfire perimeters](https://geospatial.alberta.ca/mimas/rest/services/wildfire/alberta_fire_status/MapServer/1) retrieved December 7, 2026. Scars use the [2021 provincial boundary](https://services.arcgis.com/lGOekm0RsNxYnT3j/ArcGIS/rest/services/Statistics_Canada_2021_census_boundaries/FeatureServer/0). [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) MODIS and VIIRS detections came through the [Source Cooperative mirror](https://data.source.coop/portolan-mirrors/firms-catalog/catalog.json). The reconstruction uses inverse-distance weighting of first detections within final scars. The manifest identifies 204 MODIS and 110 VIIRS-supported runs.

| Location relative to project | Contents and how to use them |
|---|---|
| [data/spine/alberta-2020-2026/](../../data/spine/alberta-2020-2026/) | `YYYY/alberta-fire-catalog-YYYY.csv` contains all 1,415 mapped records. Select `status == "modeled"`. `YYYY/burn-date-rasters/{fire_id}.tif` gives local day of year, 0 outside, for each of 314 fires. |
| [data/spine/alberta-12h-2020-2026/](../../data/spine/alberta-12h-2020-2026/) | Seven `alberta-YYYY-12h.parquet` files with 23 fields. Use `label_new_cells` to recover half-day arrivals. The daily rasters cannot supply this resolution. `hotspot_cells_in_grid` gives distinct in-grid centers, while counts can include nearby points. |
| [data/interim/alberta_fires_manifest.csv](../../data/interim/alberta_fires_manifest.csv) | 314 × 28. Script 00 links IDs, provenance, time span, grid origin and dimensions, raster path and required DEM tile list. [Initial audit](../../data/interim/phase1_audit_summary.json) records the expected tiles. |
| [data/interim/alberta_12h_geometry.parquet](../../data/interim/alberta_12h_geometry.parquet) | 14,245 × 38. Script 01 derives area, 4-neighbor perimeter, centroids, growth and hotspot counts. `delta_area` is m² and `delta_area_ha` is hectares. `front_advance_m` measures a centroid displacement. |
| [data/raw/cop_dem_glo90/](../../data/raw/cop_dem_glo90/) | All 100 [Copernicus DEM GLO-90](https://registry.opendata.aws/copernicus-dem/) surface-model TIFFs opened. Replace `_COG_10_` in manifest tile names with `_COG_30_` and append `.tif` as in script 02. |
| [data/interim/terrain_grids/](../../data/interim/terrain_grids/) and [alberta_12h_terrain.parquet](../../data/interim/alberta_12h_terrain.parquet) | Script 02 bilinearly resamples the surface and derives elevation, slope, aspect, hillshade and 5×5 topographic position. The 14,245 × 19 table summarizes new cells (12,282 steps), cumulative cells (1,570) or the full rectangle (393). Keep `terrain_source` for sensitivity checks. |
| [data/raw/open_meteo_hourly/](../../data/raw/open_meteo_hourly/) and [alberta_12h_weather.parquet](../../data/interim/alberta_12h_weather.parquet) | Script 03 uses the [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api). 314 `{fire_id}.json` files contain 239,568 hourly rows, 12 variables, no null readings and complete 7-day lookbacks. The 14,245 × 28 summary uses a single point per fire near the final grid center. Every pixel at a given step inherits that weather. |

**Weather attribution.** The [request code](../../scripts/03_fetch_weather_12h.py) omits `models`. Report “Open-Meteo Historical Weather API, default model selection.” The cache cannot establish exclusive ERA5 or ERA5-Land provenance. If a uniform reanalysis is required, pin the model and archive the query, units and returned coordinates in a separate release.

**Time joins.** [Script 04](../../scripts/04_build_phase1_dataset.py) joins geometry, terrain and weather one-to-one on `fire_id, season, step`. The actual key is `step`, starting at zero. There is no `step_12h` column. Each interval is [start, end) at 00 or 12 UTC. All sequences are contiguous and span 2–316 steps. The daily table groups by start date in America/Edmonton, so 299 dates contain only one interval. It is a comparison series with partial days. The daytime indicator uses 12 UTC as a fixed proxy, which shifts relative to local time in winter.

### Phase 2 · Land cover, satellite response and biodiversity

Each grid folder has 314 `{fire_id}.npz` files. Arrays are indexed `[row, col]` on the corresponding fire raster. The arrays have no independent map transform. Use the raster as the spatial reference and restrict to `raster > 0` before calculating burned-area statistics. The [interim fire summaries](../../data/interim/) all have 314 unique event rows.

| Source and processing | Grid and summary | Interpretation |
|---|---|---|
| [NRCan 2020 Land Cover of Canada](https://open.canada.ca/data/dataset/ee1580ab-a23d-4f86-a09b-79763677eb47) via [30 m GeoTIFF](https://datacube-prod-data-public.s3.ca-central-1.amazonaws.com/store/land/landcover/landcover-2020-classification.tif). Script 06 takes the modal class at 90 m. | [landcover_grids](../../data/interim/landcover_grids/) · [alberta_fires_landcover.csv](../../data/interim/alberta_fires_landcover.csv) · 14 columns | All scar cells have nonzero cover. Treat 2020 as a fixed baseline. For 2020 fires the map can include post-fire information. For later years, intervening change is possible. |
| [USGS Landsat 8/9 Collection 2 Level 2](https://www.usgs.gov/landsat-missions/landsat-collection-2-surface-reflectance) via [Planetary Computer STAC](https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2). Script 07 reads overviews, applies QA bits 0–5, scales reflectance by 0.0000275 then subtracts 0.2, and takes median indices. | [landsat_grids](../../data/interim/landsat_grids/) · [alberta_fires_landsat_ecology.csv](../../data/interim/alberta_fires_landsat_ecology.csv) · 27 columns | 13 arrays per fire. Includes pre and post NBR, dNBR, relative dNBR, four NDVI snapshots, two recovery ratios, slope, refuge flag and distance. Intermediate annual composites, clear-observation counts and scene IDs were not retained. |
| Federal and provincial vector services below. Script 05 requests features intersecting a bounding box from 120.8°W to 109.8°W and 49°N to 60.5°N. Script 08 reprojects and rasterizes them. | [biodiversity_grids](../../data/interim/biodiversity_grids/) · [alberta_fires_biodiversity.csv](../../data/interim/alberta_fires_biodiversity.csv) · 17 columns | Four binary masks and a region code. The total-disturbance polygon supports the herd scenario separately. A bounding-box feature count includes cross-border features. |

**Cover codes in script 06.** Conifer 1/2, broadleaf 5, mixedwood 6, shrub/grass 8/10/11/12, wetland 14, cropland 15, barren/urban group 13/16/17/19 and water 18. Code 14 covers 1,094,268 event cells, or 886,357.08 ha. Use “wetland” until an independent peat inventory supports a peatland claim. Treat codes as categories.

**GIS cache.** All six GeoJSONs parsed and their records with geometry matched the [saved download counts](../../data/raw/biodiversity_gis/biodiversity_layers_summary.json). The local files below are in [data/raw/biodiversity_gis](../../data/raw/biodiversity_gis/).

| Local filename | Features | Source, fields and role |
|---|---:|---|
| [eccc_caribou_ranges.geojson](../../data/raw/biodiversity_gis/eccc_caribou_ranges.geojson) | 20 | [ECCC layer 4](https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/4) · `HERD`, `CODE` identify ranges. |
| [eccc_caribou_anthro500m_2020.geojson](../../data/raw/biodiversity_gis/eccc_caribou_anthro500m_2020.geojson) | 20 | [ECCC layer 2](https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/2) · 2020 human disturbance already buffered by 500 m. |
| [eccc_caribou_total_dist_2020.geojson](../../data/raw/biodiversity_gis/eccc_caribou_total_dist_2020.geojson) | 21 | [ECCC layer 3](https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer/3) · baseline total by `HERD`. Multiple polygons may belong to one herd. |
| [eccc_cpcad_protected_areas.geojson](../../data/raw/biodiversity_gis/eccc_cpcad_protected_areas.geojson) | 3,394 | [CPCAD layer 0](https://maps-cartes.ec.gc.ca/arcgis/rest/services/CWS_SCF/CPCAD/MapServer/0) · `NAME_E`, `ESTYEAR`, `IPCA`, protected and conserved areas. |
| [eccc_sara_critical_habitat.geojson](../../data/raw/biodiversity_gis/eccc_sara_critical_habitat.geojson) | 5,035 | [Critical habitat layer 3](https://maps-cartes.ec.gc.ca/arcgis/rest/services/CWS_SCF/CriticalHabitat/MapServer/3) · `COSEWIC_ID`, names, population, status and habitat polygons. |
| [alberta_natural_subregions.geojson](../../data/raw/biodiversity_gis/alberta_natural_subregions.geojson) | 420 | [Alberta 2005 subregions](https://geospatial.alberta.ca/titan/rest/services/biota/natural_subregions_alberta_2005/MapServer/0) · `NRNAME`, `NSRNAME`, `NSRCODE` provide geographic context. |

**From grids to records.** [Script 09](../../scripts/09_build_phase2_dataset.py) removes `dem_tiles` and `raster_path` from the manifest and joins the three summaries one-to-one by `fire_id`. Verify `season` agrees. [Script 10](../../scripts/10_export_90m_pixel_sample.py) samples without replacement within fires, using square-root area quotas, a 150–3,500 cap range, availability and seed 2026. Actual sample sizes range from 2 to 3,500. For area estimates use `sample_weight_pixels = full cells / sampled cells` and multiply by 0.81 for hectares. For an average fire, summarize within fire first. Report the estimand with each result.

**How one pixel joins.** For a cell index `i` in `label_new_cells`, compute `row, col = divmod(i, grid_width)`. The event and these coordinates locate one cell. Its arrival `step` points to exactly one temporal record. For example, `NBAC-2020-2` has width 46. Sample row 0, column 20 is index 20 and joins step 13. Its center is (−993,465 m, 1,518,795 m) in Canada Albers `ESRI:102001`. Use `east = grid_west_m + 90 × (col + 0.5)` and `north = grid_north_m − 90 × (row + 0.5)`. Local row and column indices repeat across fires.

All sample rows matched. They cover **10,199 distinct steps**. Fit on the entire step series before joining decoded results many-to-one to pixels. Starting with the sample drops empty and unsampled steps and overweights steps with many cells.

## 4. Which targets can be used

| Target | Available observations | Recommended analysis |
|---|---|---|
| Burn severity | 5,388,656 of 5,390,460 full cells and 235,186 of 235,307 sampled cells have dNBR. Mean fire coverage 99.96%, minimum 96.54%. | Use **232,013** sample rows in 301 fires through 2025 for the main comparison. Examine 2026 separately. |
| Refugium proxy | Of 235,307 samples, 234,786 have pre-NDVI ≥0.30, post-NDVI and dNBR. | Through 2025 use **231,622** rows in 301 fires. Filter before modeling since the stored flag also assigns zero to invalid cells. |
| Year +2 NDVI | 187,787 sample rows have the index. Of 47,520 missing, 47,422 are too recent and 98 are older gaps. | Raw NDVI and the fraction of lost greenness regained answer different questions. |
| Year +2 recovery ratio | 234 events have two calendar summers, 231 have a finite full-grid median. There are **3,967,313** usable full-grid values and **158,607** sampled values across **229** events. | Train conditional recovery models on the finite 2020–24 subset. Keep 2025–26 separate for prospective scoring. |

[Script 07](../../scripts/07_extract_landsat_severity_recovery.py) normally uses June 20–September 10 of the previous summer, with an earlier-year fill if pre-NBR coverage is below 92%. It compares that with the next summer. For 2026 the post window starts at the later of July 1 or two days after the event, through October 25 of **the same year**. The `latest` window is fixed to 2026, so years of follow-up differ.

- **Severity.** NDVI = (NIR − red) / (NIR + red). NBR uses SWIR2 instead of red. dNBR = pre NBR − first post NBR. Project class cuts are 0.10, 0.27, 0.44 and 0.66. The combined moderate-high/high threshold is 0.44. The high-only threshold is 0.66. Interpret as spectral change. Direct claims about crown mortality or peat combustion require independent evidence.
- **Recovery.** The ratio equals `(NDVI_y2 − NDVI_post1) / (NDVI_pre − NDVI_post1)`, clipped to [−1, 2.5]. Of the 76,700 missing sample ratios, 47,422 are too recent, 213 older rows lack at least one index and 29,065 have an initial drop below 0.05. A small initial loss does not demonstrate recovery failure. Do not impute labels. Define any binary failure threshold before evaluation and report sensitivity.
- **Five excluded fires.** `NBAC-2021-2176`, `NBAC-2024-1431` and `NBAC-2024-1478` have zero eligible cells. `NBAC-2020-2` and `NBAC-2024-123` have only five and two eligible cells respectively and the sample captured none. If reporting their fire medians, flag the small denominators.
- **Refugia.** The indicator requires pre and post NDVI ≥0.30 plus dNBR <0.10 inside the scar. `dist_to_seed_source_m` is distance to a refugium or any off-scar cell, including a padded border. It assumes off-scar land can supply seed. It also depends on the refuge label, so exclude it from the refuge model. Neither variable establishes survival in the field.

### How to report biodiversity results

The masks reproduce **1,649,901.96 ha** of caribou range overlap (129 fires), **1,959,964.29 ha** of critical habitat overlap (146 fires) and **1,440,684.63 ha** of protected or conserved area overlap (91 fires). These are overlapping exposure categories. Do not sum them or equate mapped overlap with habitat destruction. The 185, 168 and 223 missing name lists respectively coincide with zero overlap.

Eleven fires list multiple herds. Split `caribou_herds` on semicolons and trim spaces to build a fire-to-herd lookup. Two fires, `NBAC-2021-1227` and `NBAC-2022-440`, also name Saskatchewan Boreal Plain, which has no row in the Alberta table. Keep these as unmatched associations. For hectares per herd, intersect separately with each range. Repeating whole-fire area per name double counts land. For species-level work, intersect each feature independently as overlapping polygon IDs can overwrite one another in the current raster. The display lists also cap parks at 10 and species at 15.

The herd CSV describes a **fixed-baseline scenario**. Script 08 clips to Alberta subregions, skips intersections under 120 cells and unions the modeled scars with [ECCC's 2020 footprint](https://maps-cartes.ec.gc.ca/arcgis/rest/services/STB_DGST/DisturbanceFootprintUpdatedFor2020/MapServer), which already includes 1981–2020 fires and the buffered human footprint. The scenario keeps older fires and omits later human-footprint changes. All 12 ranges already exceeded 35% in 2020. Report the estimated increase, such as Caribou Mountains +15.33 percentage points, without attributing an initial crossing to these fires. The [federal recovery strategy](https://www.canada.ca/en/environment-climate-change/services/species-risk-public-registry/recovery-strategies/woodland-caribou-boreal-population-2012.html) frames 65% undisturbed habitat as a probabilistic management benchmark. This comparison cannot establish legal compliance or a population outcome.

## 5. Recommended preprocessing order

1. **Freeze inputs.** Use the [inventory](inventory.csv) as a version record. Save a separate derived dataset with the weather adjustment and spatial lookup. Check zero codes and hold all three keys when validating the weather merge. Retain a comparison using the original values.
2. **Build independent sequences.** Sort by `season, fire_id, step`. Split 2020–23 into 154 fires, 7,890 rows and 7,736 within-fire next-step pairs. Hold out 2024–26 with 160 fires, 6,355 rows and 6,195 pairs. Pass sequence lengths to every HMM fit and decode. Drop final steps only when constructing next-step labels. Never shift across an event boundary.
3. **Inspect features before fitting.** Use the 31-column list as a starting specification. Preserve the existing log-area transform. Inspect `relative_growth_rate` (maximum 9,366.84), hotspot counts, rainfall and displacement for skew. Consider log1p on nonnegative skewed fields and a signed transform for perimeter change. Fit transformations, outlier rules and scaling on training data alone. Check correlated temperature and VPD summaries, binary daytime and near-zero variance before selecting a covariance model. Keep all 1,963 zero-growth steps. In 5,817 steps, interpolation assigns growth without a matched detection.
4. **Separate inference from forecasting.** Compare 3–6 states with multiple seeds, training BIC, state stability and held-out likelihood. Order states by training growth. Use full-sequence Viterbi or smoothing for retrospective mapping only. For next-step scoring, use forward filtering through time t, transition probabilities and an independently defined next-step growth event. Freeze the event threshold, calibration and decision rule on training folds. Compare with persistence and training prevalence using AUROC, precision-recall, F1 and Brier score by season. A genuinely operational test needs as-of detections, positions and forecast weather available at issuance, with no final-scar interpolation or future event matching. Near-real-time detections first appear in the holdout.
5. **Prevent leakage into ecology.** Attach state outputs to pixels only after splitting. For cross-validation, refit preprocessing and HMM within training fires or freeze an earlier model evaluated on later events. Use the same eligible observations and folds for controls versus controls plus regimes. Start with baseline NDVI, categorical cover, terrain and checked regions. Reserve final size for retrospective models. Exclude outcome-derived indices, seed distance, same-fire outcome summaries and future composites from early prediction. An initial-loss-conditioned forecast requires post1 data. For a scar-time forecast, model the probability of an eligible loss separately or choose an unconditional target.
6. **Test spatial and sampling sensitivity.** Group by fire. There are 229 repeated sample rows by projected location and 49 locations shared across the temporal split. Also run a spatial-block or overlapping-fire holdout. Bootstrap whole fires, report both weighted and fire-balanced results, and test sensitivity to dominant 2023 fires, same-year 2020 land cover and provisional 2026 outcomes.
7. **Keep conservation scoring separate.** `eco_value_score` is a fire-level weighted sum of caribou (0.35), critical habitat (0.30), protected areas (0.20) and conifer plus wetland (0.15) fractions. It is one component of the proposed BRPI. For a pixel score use the corresponding masks, a validated failure probability and a documented isolation scaling. Vary weights and check rank stability. Publish the observation date and distinguish scores based on observed refugia from forecasts.

### Corrections for the handover figures

- Page 4 weather columns average the 12-hour maxima within each season. For example, the 2024 VPD figure of 1.75 kPa is a **mean of interval maxima**. The seasonal maximum is 4.86 kPa.
- The reported 19.9% and 35.5% are fire-area-weighted means of available fire medians (231 fires). They do not represent the percentage of land recovered. The 234-event figure describes calendar eligibility. A “latest” comparison mixes follow-up durations.
- The 9.74% refuge figure weights each fire's vegetated refuge fraction by total event area. Pooling the underlying eligible cells gives 523,222 / 5,382,740 = **9.72%** or 423,809.82 ha of proxy refugia. State which denominator was used.

## 6. What to keep for reproducibility

[Project data](../../data/) contains **2,024 files** totaling 2,192,821,446 bytes. Git tracks 347. The 1,677 local-only files comprise 421 raw cache files and 1,256 NPZs. Preserve both [raw](../../data/raw/) and [interim](../../data/interim/) outside a lightweight clone. The [inventory](inventory.csv) also lists 990 files in the sibling Alberta release directories. Duplicate releases should not be concatenated.

- [Sibling daily release](../../../wildfire-progression/results/alberta-2020-2026/) contains `YYYY/alberta-mapped-fire-scars-YYYY.geojson`, `alberta-hotspots-YYYY.csv` and `alberta-daily-fire-progression-YYYY.geojson`. The seven scar files cover all catalogued IDs. The seven hotspot exports contain 1,451,062 provincial detections. These exports lack a direct event key and may omit cross-border buffer points. Script 08 uses the sibling scar path because those seven GeoJSONs are absent from the project spine. Include them when reproducing the herd audit on another machine.
- [Sibling 12-hour Parquets](../../../wildfire-progression/results/alberta-12h-2020-2026/) and the daily catalogues and rasters match the project copies by SHA-256. [Half-day GeoJSONs](../../../wildfire-progression/results/alberta-12h-per-fire-geojson-2020-2026/) and [daily map files](../../../wildfire-progression/results/alberta-kepler-by-fire-2020-2026/) are visualization exports.
- The [reconstruction scripts](../../scripts/reconstruction/) expect staged `nbac-YYYY.zip`, `ab-firms-YYYY.csv`, `ab-boundary.geojson` and `ab-2026-perimeters.geojson`. These filenames were absent from the expanded workspace. Land cover and Landsat were streamed. Preserve the processed grids. An exact rebuild would require original inputs, scene IDs, processing versions, masks and observation logs. Requerying a live service can change the results.

**Validation scope.** The offline checks compare interim and final tables, CSV copies, daily regrouping, time steps, hourly availability, raster transforms, footprints, sample coordinates, all 22 sampled grid attributes, selected derived formulas, GIS feature counts, overlap areas and herd arithmetic. They do not independently reproduce the full satellite ingestion, validate every polygon topology, certify completeness against live catalogues or validate ecological labels against field observations.

**Re-run from the project root** using the project Python environment. The first script needs the sibling folders. These commands refresh audit outputs only. The narrative is a dated snapshot.

```powershell
.venv\Scripts\python.exe scripts\audit_phase12_sources.py
.venv\Scripts\python.exe scripts\audit_phase12.py
.venv\Scripts\python.exe scripts\audit_phase12_weather.py
.venv\Scripts\python.exe scripts\audit_phase12_fields.py
.venv\Scripts\python.exe scripts\preview_phase3_inputs.py
```

