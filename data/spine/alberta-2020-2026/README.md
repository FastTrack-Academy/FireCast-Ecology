# Alberta wildfire progression, 2020–2026

The data cover mapped fire scars clipped to the Statistics Canada 2021 Alberta boundary. The 2020–2025 scars come from the National Burned Area Composite dated May 13, 2026. The 2026 scars come from Alberta Wildfire's provisional provincial perimeter service as retrieved December 7, 2026. That service covers fires mapped by Alberta Wildfire, including mutual-aid records. Federal, municipal and other jurisdictions can have additional incidents, and many reported fires have no mapped polygon.

## Files by year

- `alberta-daily-fire-progression-YYYY.geojson` contains newly burned areas by modeled local calendar day. In Kepler.gl, filter `fire_id` to one event and use `timestamp` for playback or color by `day_of_year`. The timestamp is a daily playback anchor. `cumulative_area_ha` is the running total for that event.
- `alberta-mapped-fire-scars-YYYY.geojson` contains all included source scars, with the same attributes as `alberta-fire-catalog-YYYY.csv`. The `status` field records whether the hotspot evidence supported a modeled progression. `scar_area_ha` measures each clipped vector scar. The 90 m grid area can differ at the boundary.
- `burn-date-rasters/` contains a compressed GeoTIFF for every modeled fire. Cell values are the local day of year, starting at 1. Zero is nodata. Select cells at or below a date to derive a cumulative footprint.
- `alberta-hotspots-YYYY.csv` contains minute-stamped MODIS and VIIRS active-fire detections inside Alberta. `timestamp` is UTC, `local_time` uses Mountain Time, and `quality` distinguishes standard processing (`sp`) from near-real-time (`nrt`). The export uses MODIS confidence above 10% and nominal or high VIIRS confidence. It retains presumed vegetation detections and unclassified records. Detection records can include thermal anomalies and repeated observations. Event matching also used detections within 1 km of a scar, which can extend beyond Alberta.
- `2026/alberta-nasa-feds-12h-2026.geojson` contains NASA FEDS modeled cumulative snapshots clipped to Alberta. FEDS event IDs are independent of Alberta incident numbers. `alberta_fire_match` is a screening match by date and spatial overlap. Where blank, the modeled event has no match in this provincial release. Filter to `HWF-094-2026` and select a single timestamp for a matched example.

## Method

The reconstruction uses timestamped satellite hotspots within a 1 km search buffer and defers to available source dates for the fire window. The 2026 window allows two days before assessment and one day after perimeter capture. Separate hotspot episodes are split at gaps greater than 20 days and the episode with most detections is retained. Fires need multi-day detections, spatial support within 250 m of the scar, and at least three retained anchors to produce a daily sequence. The method keeps the MODIS-only baseline when it covers the event dates and uses VIIRS-supported interpolation for other eligible fires. The `method` field identifies which was used.

Burn dates are estimated using inverse-distance weighting on a 90 m equal-area grid clipped to the scar. The grid spacing is a modeling choice. Day-scale or finer precision depends on the available observations. The 2026 FEDS layer uses NASA's separate 12-hour modeling workflow and timestamp convention.

## Sources

- Natural Resources Canada, Canadian Forest Service, [National Burned Area Composite](https://cwfis.cfs.nrcan.gc.ca/downloads/nbac/).
- Government of Alberta, [Wildfire maps and data](https://www.alberta.ca/wildfire-maps-and-data) and [current Alberta wildfire perimeters](https://geospatial.alberta.ca/mimas/rest/services/wildfire/alberta_fire_status/MapServer/1).
- Statistics Canada, [2021 Census Boundary Files](https://www150.statcan.gc.ca/n1/pub/92-160-g/92-160-g2021002-eng.htm), Alberta polygon from the Agriculture and Agri-Food Canada [provincial boundary layer](https://services.arcgis.com/lGOekm0RsNxYnT3j/ArcGIS/rest/services/Statistics_Canada_2021_census_boundaries/FeatureServer/0).
- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/), distributed by NASA EOSDIS LANCE, retrieved from the [Source Cooperative FIRMS archive mirror](https://data.source.coop/portolan-mirrors/firms-catalog/catalog.json).
- NASA and University of California Irvine, [Fire Events Data Suite](https://earth-information-system.github.io/fireatlas/docs/nrt.html), retrieved from the [NASA VEDA API](https://openveda.cloud/api/features/collections/public.eis_fire_lf_perimeter_nrt).
