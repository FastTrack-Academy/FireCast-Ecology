# Alberta wildfire progression on a 12-hour grid

This release adds a regular 12-hour reconstruction to the 314 fires modeled in the 2020–2026 Alberta daily release. The mapped scar and 90 m cell footprint are inherited from that release. Estimated arrival times were recalculated using the original minute-stamped MODIS and VIIRS detections, using the same first-detection filtering and inverse-distance weighting. These are retrospective labels. The 2026 source scars are provisional.

## Time and geometry

- All intervals use UTC and start at 00:00 or 12:00. The interval includes its start and excludes its end. Each sequence runs from the first through the last 12-hour interval containing a detection in the selected episode and includes every intervening step.
- An empty `label_new_cells` means the reconstruction assigns zero new cells to that interval. `has_hotspot=false` means no matched hotspot in that interval. Neither establishes that actual spread was zero. `hotspot_count_nrt` identifies near-real-time detections.
- A fire GeoJSON has one feature per interval. Its `timestamp` is the UTC interval start. The polygon represents estimated newly burned area. A null geometry represents an interval with zero estimated new area.
- Release years name the source fire season. The original daily release uses Alberta local dates. UTC half-day intervals can cross a local date boundary.

## Seasonal Parquet files

Each `alberta-YYYY-12h.parquet` has one row per fire per 12-hour interval. Rows are sorted by `fire_id` and `step`. The compact cell lists occupy only the space needed for changes or matched detections. `label_new_area_ha` and `label_cumulative_area_ha` summarize the retrospective reconstruction. Matched hotspot counts can include buffer points just outside the rectangular grid. `hotspot_cells_in_grid` lists only the matched detection centers that fall inside the rectangle.

For DuckDB, use `SELECT fire_id, step_start_utc, hotspot_count, has_hotspot FROM read_parquet('alberta-2026-12h.parquet') ORDER BY fire_id, step`. Use scalar columns for an HMM and treat each `fire_id` as an independent sequence. When using `hmmlearn`, supply the sequence lengths when fitting or decoding. A 12-hour transition model has a different cadence from a model fit to daily observations.

## Reconstructing cell states

Cells use a common Canada Albers equal-area grid (`ESRI:102001`, 90 m). A fire's grid bounds and dimensions are constant across its steps. `label_new_cells` and `hotspot_cells_in_grid` are lists of zero-based row-major indices. Decode a cell index `i` using:

```python
row, col = divmod(i, grid_width)
easting = grid_west_m + (col + 0.5) * cell_size_m
northing = grid_north_m - (row + 0.5) * cell_size_m
```

For retrospective replay, the new cells are the current row's `label_new_cells`. The union of new cells up to the current row gives the reconstructed burned state. A cell covers 0.81 ha. Cells outside the reconstructed scar have unknown arrival status. Use the state before the current interval and inputs available by its start when training a model to predict that interval's growth.

Final scar geometry, event association and burn-date interpolation use information from the complete fire. For an operational forecast benchmark, build the forecast window and match hotspots using information available at each cutoff. Avoid supplying the retrospective grid bounds, final scar or interpolated future geometry as model inputs. For reinforcement learning, these files provide historical spread targets and a replay grid. Actions, rewards, counterfactual spread and environmental variables need separate sources or a simulator.

## Sources

- [NASA FIRMS active fire detections](https://firms.modaps.eosdis.nasa.gov/), distributed by NASA EOSDIS LANCE via the [Source Cooperative archive mirror](https://data.source.coop/portolan-mirrors/firms-catalog/catalog.json).
- Natural Resources Canada, Canadian Forest Service, [National Burned Area Composite](https://cwfis.cfs.nrcan.gc.ca/downloads/nbac/), 2020–2025.
- Government of Alberta, [current Alberta wildfire perimeters](https://geospatial.alberta.ca/mimas/rest/services/wildfire/alberta_fire_status/MapServer/1), provisional 2026 snapshot from December 7, 2026.
