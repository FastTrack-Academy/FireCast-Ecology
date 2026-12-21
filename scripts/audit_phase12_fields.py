"""Column guide for the original release. Run with the project Python."""
from pathlib import Path
import runpy
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "docs/phase12-audit"
out.mkdir(parents=True, exist_ok=True)
features = runpy.run_path(str(next((root / "scripts").glob("04_*.py"))))["ENHANCED_12H_FEATURES"]
definitions = """
fire_id|ID|Event key across tables. Keep as text
season year|year|Source fire season
step|index|Zero-based 12 h interval within fire. Pixel value is arrival interval
step_start_utc start_utc|UTC|Inclusive start of interval or fire sequence
step_end_utc end_utc|UTC|Exclusive end of interval or fire sequence
method|category|MODIS IDW or VIIRS-supported interpolation
scar_source|text|Perimeter source and release
provisional|flag|2026 provisional perimeter
day_of_year|day|Ordinal day of UTC start in 12 h series or local date in daily series
utc_hour|h|Start hour, 00 or 12 UTC
is_daytime_ab|flag|1 for 12 UTC start. Fixed proxy for daytime
hours_since_start|h|Elapsed at interval start
n_new_cells n_cum_cells|cells|New or cumulative reconstructed cells
area_m2|m²|Cumulative grid area
area_ha|ha|Cumulative area at end of period
delta_area|m²|New reconstructed area
delta_area_ha|ha|New reconstructed area
log1p_delta_area_ha|log scale|Natural log of one plus new hectares
relative_growth_rate|ratio|New hectares divided by previous cumulative hectares plus one
perimeter_m|m|Exposed 4-neighbor grid edges at period end
delta_perimeter|m|Signed change in perimeter
shape_complexity|ratio|Perimeter divided by equal-area circle circumference
centroid_x centroid_y|m|Cumulative easting or northing. Grid center before growth
active_cx active_cy|m|New-cell centroid or cumulative centroid if empty
delta_cx delta_cy|m|Signed displacement of cumulative centroid along axis
centroid_shift_m|m|Distance moved by cumulative centroid. Summed for daily
front_advance_m|m|New-cell centroid to previous cumulative centroid. Zero at start or no new cells
hotspot_count hotspot_count_modis hotspot_count_viirs hotspot_count_nrt|detections|Matched detections, total or named subset. NRT overlaps sensor counts
has_hotspot|flag|At least one matched detection
hotspot_density_per_100ha|scaled count|Count divided by (cumulative ha / 100 + 0.1)
centroid_lon centroid_lat|degrees|Cumulative centroid in time tables. Grid rectangle center in fire tables
elevation_mean elevation_median elevation_std elevation_m|m|Surface elevation from GLO-90
slope_mean slope_median slope_std slope_circular slope_deg|degrees|Gradient inclination. Circular suffix uses angular mean
aspect_mean aspect_median aspect_circular|degrees|Downslope aspect clockwise from north. Prefer circular representation
aspect_sin_mean eastness|unitless|Sine of aspect, averaged for step summaries
aspect_cos_mean northness|unitless|Cosine of aspect, averaged for step summaries
hillshade_mean hillshade_median|0–255|Shaded relief with 315° azimuth and 45° altitude
tpi_m tpi_mean|m|Elevation minus local 5 by 5 cell mean
terrain_source|category|New cells, cumulative scar or whole grid fallback
weather_lat weather_lon|degrees|Open-Meteo returned point for event
temperature_2m_max temperature_2m_min temperature_2m_mean|°C|Air temperature at 2 m
rh_min rh_mean|%|Relative humidity at 2 m
vpd_max vpd_mean|kPa|Vapour pressure deficit
precipitation_sum rain_sum|mm|Total water equivalent or liquid rain. Check hour ending convention
snowfall_sum|cm|Snowfall depth. Check hour ending convention
wind_speed_10m_max wind_speed_10m_mean wind_gusts_10m_max|km/h|10 m wind speed or gust
wind_direction_10m_dominant|degrees|Meteorological direction from mean wind vector
wind_u_mean wind_v_mean|km/h|Eastward u or northward v component
shortwave_radiation_sum|MJ/m²|Sum of hourly W/m² times 0.0036. Check hour ending
et0_fao_evapotranspiration|mm|FAO reference evapotranspiration summed over window. Check hour ending
soil_moisture_mean|m³/m³|Volumetric soil water at 0–7 cm
precip_prev_24h precip_prev_7d|mm|Prior 24 or 168 hour accumulation. Check hour ending
vpd_prev_72h_mean|kPa|Prior 72 h mean vapour pressure deficit
temp_prev_72h_max|°C|Prior 72 h peak air temperature
local_date|local date|Edmonton date of interval start
n_12h_steps|count|One or two intervals grouped into this date
day_step|index|Zero-based daily index within fire
n_steps_12h steps_with_growth steps_with_hotspot|count|Total intervals or subset with positive growth or detections
duration_days|days|Half the number of intervals
scar_area_ha|ha|Clipped vector perimeter area
grid_final_area_ha|ha|All assigned event cells times 0.81
total_hotspots|count|Sum of matched detections across steps
min_lon max_lon min_lat max_lat|degrees|Limits of transformed grid corners
grid_west_m grid_north_m|m|Upper left outer grid edge in Canada Albers
grid_width grid_height|cells|Columns or rows in fire rectangle
cell_size_m|m|Cell side length
dem_tiles|list|Semicolon-delimited tile names. Convert COG_10 to COG_30 for local cache
raster_exists|flag|Original manifest file check
raster_path raster|path|Daily burn raster path from project (manifest) or year folder (catalogue)
burned_pixels_90m|cells|Reconstructed event cell count
lc_valid_frac|fraction|Share with nonzero land cover
lc_frac_conifer lc_frac_broadleaf lc_frac_mixedwood lc_frac_wetland lc_frac_shrub_grass lc_frac_cropland lc_frac_barren_urban lc_frac_water|fraction|Named cover share among valid scar cells
lc_frac_forest_total|fraction|Sum of conifer, broadleaf and mixedwood shares
lc_dominant_group|category|Largest grouped cover share
n_post_fire_summers|years|2026 minus fire season, irrespective of valid observations
landsat_valid_frac|fraction|Share with finite dNBR
nbr_pre_mean nbr_post1_mean|index|Mean normalized burn ratio before or after fire
dnbr dnbr_mean dnbr_p90 dnbr_median|index|Pre minus first post NBR. Higher is greater spectral change
rdnbr rdnbr_median|index|dNBR divided by square root of max(abs(pre NBR),0.001)
sev_frac_unburned sev_frac_low sev_frac_mod_low sev_frac_mod_high sev_frac_high|fraction|Valid dNBR share by class with cuts 0.10, 0.27, 0.44, 0.66
ndvi_pre ndvi_pre_mean|index|Pre-fire summer greenness with possible earlier fill
ndvi_post1 ndvi_post1_mean|index|First post-fire summer greenness. Same year for 2026
ndvi_y2 ndvi_y2_mean|index|Second post-fire summer greenness
ndvi_latest ndvi_latest_mean|index|Final scheduled window in 2026
ndvi_drop_mean|index|Mean pre NDVI minus first post NDVI
recovery_ratio_y2 recovery_ratio_y2_median recovery_ratio_latest recovery_ratio_latest_median|ratio|Greenness regained since post1 divided by initial drop ≥0.05, bounded −1 to 2.5
ndvi_recovery_slope ndvi_recovery_slope_mean|NDVI/year|Least-squares slope over at least two valid post summers
refugia_frac_of_vegetated|fraction|Refugium share among pre NDVI ≥0.30 and valid dNBR
refugia_area_ha|ha|Count of proxy refugia times 0.81
dist_to_seed_source_m dist_to_seed_source_mean_m dist_to_seed_source_p90_m|m|Euclidean distance to nearest off-scar or refugium cell including outer padding
dominant_natural_region dominant_natural_subregion|category|Name from the single subregion feature covering most scar cells
caribou_overlap_ha protected_overlap_ha sara_crithab_overlap_ha|ha|Event area intersecting named layer
caribou_overlap_frac protected_overlap_frac sara_crithab_overlap_frac|fraction|Named overlap divided by all event cells
caribou_herds protected_area_names sara_species_list|list|Semicolon-separated names from visible raster IDs. Park list capped at 10 and species at 15
caribou_anthro_compound_ha|ha|Scar in both range and buffered anthropogenic footprint
caribou_anthro_compound_frac|fraction|Compound area divided by range overlap, zero if no range
has_ipca|flag|Indigenous Protected and Conserved Area indicator from CPCAD
sara_species_count|count|Distinct visible common-name and population labels
eco_value_score|0–1|Heuristic weighted habitat and cover score, see report
row col|index|Zero-based local row from north or column from west
sample_weight_pixels|cells|Full event cell count divided by sample count
landcover_2020|class|Modal NRCan code, see group map
is_refugium|flag|Vegetated and low-change proxy. Exclude invalid observations before fitting
caribou_mask caribou_anthro2020_mask protected_mask sara_crithab_mask|flag|Membership in range, 500 m footprint, CPCAD or critical habitat
nat_region_id|class|Source codes miss Boreal. Use checked lookup
herd code|ID|Range name or unique federal range code
ab_range_area_ha|ha|Alberta-clipped range area
anthro_500m_2020_ha total_dist_2020_ha|ha|2020 buffered human or total footprint in range
anthro_500m_2020_pct total_dist_2020_pct updated_total_dist_2026_pct|%|Share of clipped range area
fires_2020_2026_count|count|Modeled events intersecting range
burned_2020_2026_ha burned_2023_ha burned_2024_ha burned_2025_ha|ha|Union of modeled fire footprints in range for indicated period
net_new_disturbance_2020_2026_ha|ha|Fire union outside 2020 total disturbance in range
updated_total_dist_2026_ha|ha|Static 2020 total union modeled fires
delta_disturbance_pct_pts|percentage points|Scenario minus baseline
exceeds_sara_35pct_2020 exceeds_sara_35pct_2026|flag|Above 35% comparison benchmark
margin_over_35pct_2026|percentage points|Scenario share minus 35
grid_crs|CRS|ESRI:102001 Canada Albers
label_new_cells hotspot_cells_in_grid|index list|Row-major IDs of newly assigned cells or unique in-grid detection centers
label_new_area_ha label_cumulative_area_ha|ha|Interval or cumulative reconstructed area
status|category|Eligibility result for mapped scar
event_start event_end|date|Source event dates where available
any_near_real_time|flag|Near-real-time evidence flag
modis_candidates viirs_candidates retained_detections|count|Candidate detections by instrument or retained anchors
hotspot_days observed_hour_bins burn_dates|count|Distinct detection days, hourly bins or assigned burn dates
first_burn_date last_burn_date|date|First or last assigned local burn date
"""
guide = {}
for line in definitions.strip().splitlines():
    keys, unit, meaning = line.split("|")
    for k in keys.split():
        guide[k] = (unit, meaning)

rows = []
for directory in ("processed", "interim", "spine"):
    folder = root / "data" / directory
    for suffix in ("parquet", "csv"):
        files = sorted(folder.rglob("*." + suffix))
        if directory == "processed" and suffix == "csv":
            files = [p for p in files if not p.with_suffix(".parquet").exists()]
        reader = pd.read_parquet if suffix == "parquet" else pd.read_csv
        tables = [("7 annual " + suffix, pd.concat([reader(p) for p in files]))] if directory == "spine" else [(p.name, reader(p)) for p in files]
        for table, df in tables:
            for k, v in df.items():
                unit, meaning = guide[k]
                numeric = pd.api.types.is_numeric_dtype(v)
                if "daily" in table:
                    meaning += ". Daily aggregation per script 04"
                rows.append(dict(folder=directory, table=table, field=k, dtype=str(v.dtype), unit=unit,
                    meaning=meaning, rows=len(v), missing=v.isna().sum(),
                    minimum=v.min() if numeric else "", maximum=v.max() if numeric else "",
                    hmm31_order=features.index(k)+1 if "12h_hmm" in table and k in features else ""))
pd.DataFrame(rows).to_csv(out / "fields.csv", index=False, encoding="utf-8-sig")

