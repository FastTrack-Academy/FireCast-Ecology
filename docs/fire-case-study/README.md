# One Alberta fire in 31 intervals

[Read the four-page case study](fire-in-31-intervals.pdf) or use the print-resolution PNGs separately.

1. [Arrival maps and event location](figure-1.png)
2. [Shared timeline for spread, weather, terrain and satellite detections](figure-2.png)
3. [Land cover, Landsat response and caribou exposure](figure-3.png)
4. [Persistence across training fires and the HMM question](figure-4.png)

## Reading the evidence

The case was chosen to illustrate changing growth, available multi-year follow-up and variation in caribou range overlap. It is a deliberately selected example. Its coverage includes 23,057 cells across 31 intervals. The three daytime examples have the same clock hours. The strongest contrast is between June 7 and June 10. Temperatures, dryness, terrain, fuels, fire history and satellite sampling also differ. These windows cannot identify a causal effect. Area added per interval is different from the speed of a moving flame front.

The [interval data](event-intervals.csv) include local and UTC timestamps. Added area uses 0.81 ha per cell assigned by the MODIS-based reconstruction. Hotspot counts include both MODIS and VIIRS and reflect detection opportunities. A lack of matched hotspots leaves local arrival timing particularly uncertain. Elevation and slope refer to new cells only. Empty steps have blank terrain summaries. One archive weather location represents the event. Rain totals use the [checked hour-ending fields](../phase12-audit/weather_hour_ending.parquet). Weather is described by its archive provider because the request did not pin a model.

The event maps use full grids. The [Phase 1 and 2 audit](../phase12-audit/README.md) documents source URLs, filters, definitions and limitations. Range overlap uses the binary ECCC mask. A shared location with mapped critical habitat contributes only once. Satellite burn severity is a proxy for change. Partial greenness recovery does not establish tree regeneration, wildlife recovery or a return to the original plant community. The 2025 recovery percentage compares the gain since summer 2024 with the drop from 2022 to 2024. Eligibility requires a finite observation and an initial NDVI decline of at least 0.05. The project clips ratios to the interval from −1 to 2.5.

## Sequence check

[One row per fire](sequence-check.csv) documents the exploratory calculation. Read the final column as text to retain leading zeros. Use only 2020–23 fires with at least 12 observations, so the 75th percentile has several candidate high intervals and the later evaluation years stay untouched. This selection leaves 103 of 154 development fires. The reconstructed growth threshold is specific to each complete sequence. It is a retrospective diagnostic, unsuitable for defining real-time inputs.

For a fire with n intervals and h above its threshold, uniform random ordering gives expected eligible high starts h(n−1)/n and expected high-to-high pairs h(h−1)/n. Pool the counts across fires before dividing. This weights longer sequences more. The bootstrap samples 103 whole fires with replacement per draw, recomputes the pooled statistic 10,000 times and uses the 2.5th and 97.5th percentiles. It captures variation between sampled fires under a fire-independence assumption. Spatial dependence, weather shared across fires and reconstruction uncertainty remain.

| Minimum intervals | Fires | Subsequent high growth | Within-fire random order |
|---|---:|---:|---:|
| 12 | 103 | 82.3% | 23.7% |
| 20 | 87 | 83.2% | 23.9% |
| 30 | 74 | 83.6% | 24.0% |

A Hidden Markov Model would use observed measurements to infer unobserved states such as periods of slower or faster spread. A state can persist or transition to another state. These data motivate testing that assumption. They do not determine the number of states or prove that an HMM beats a simpler lagged model. Compare against recent-growth, weather-only and combined baselines on held-out fires. Hold model and feature choices fixed before examining later years.

## Reproducing the figures

From the project root, run [prepare.py](../../scripts/fire_case_study/prepare.py) in the project environment with the cached grids in place. Then run [draw.py](../../scripts/fire_case_study/draw.py) with ReportLab, Pillow, NumPy and Windows Georgia and Segoe UI fonts. [export_figures.py](../../scripts/fire_case_study/export_figures.py) renders the PDF using pypdfium2 and Pillow. The drawing script contains editorial text and rounded values for this specific snapshot. Review these against the calculations if the release changes. No HMM was fitted.
