# Alberta wildfire regimes · Gaussian HMM

[Open the executed notebook](../../notebooks/03_Alberta_Gaussian_HMM.ipynb) · [Read the offline HTML](../../notebooks/03_Alberta_Gaussian_HMM.html) · [Inspect the code](../../scripts/phase3_hmm/) · [Browse the figures](figures/)

This release estimates recurring patterns of 12-hour fire growth, detections, weather and terrain for 314 Alberta fires. **Use it for retrospective descriptions of mapped events.** The arrival labels are interpolated using historical satellite observations and a final burn scar. Hotspot matching and the location used for historical weather are also retrospective. These data cannot demonstrate issue-time forecasting performance, fire intensity, biodiversity loss or a causal effect on vegetation recovery.

## Model decision

| Configuration | Parameters | Development validation¹ | Train² | Holdout² |
|---|---:|---:|---:|---:|
| 12 diagonal, selected | 311 | −7.819 | −6.058 | −6.075 |
| 8 diagonal, stability comparison | 175 | −7.937 | −6.477 | −6.492 |
| 6 full | 245 | −8.400 | −6.544 | −6.606 |
| 9 tied | 171 | −8.950 | −6.997 | −7.173 |
| 12-state emissions with temporal memory removed | — | — | −7.539 | −7.492 |
| 1 unrestricted Gaussian | 35 | See grid | −9.141 | −8.969 |
| 1 diagonal Gaussian | 14 | See grid | −9.933 | −9.756 |

¹ Mean of the 2022 and 2023 forward validation scores in natural-log density per interval, with equal weight for each year. Each fold fits its own transformation. Compare like-for-like within each column. Higher is better.

² The final fitted transformation is identical in training and holdout. Total log likelihood is −47,795.949 on 7,890 training rows and −38,606.347 on 6,355 holdout rows. The gap per interval is 0.017. Giving each fire equal weight after normalizing by its length increases the gap to 0.373. See [scores](likelihood.csv) and [paired fire bootstrap contrasts](contrasts.csv).

**Interpretation.** The selected 12-state diagonal fit had the highest validation score. It gained 0.417 nats per step over eight states on later fires (paired 95% bootstrap interval 0.336–0.511). This is evidence for the chosen resolution under this protocol. It does not establish twelve ecological stages. Only one of six starts was eligible in the smallest validation fit. All twelve starts passed after fitting on the full training set. The median pairwise adjusted Rand index was 0.541. S12 is comparatively robust, while exact boundaries around S05, S06 and S10 deserve caution. The 8-state comparison highlights alternatives to explore without merging any released states.

**Sequence information.** Resetting the latent state to its training frequency at every interval weakened held-out likelihood by 1.417 nats per step. This control preserves the fitted emission parameters. Weather, observation processes and interpolation also induce temporal dependence.

**Area.** S12 was assigned to 324 holdout intervals (5.1%), accounting for 844,307 ha (59.6% of assigned area). The probability-weighted share was 59.8%. Area contributes to the definition of a state, so this describes concentration and offers no independent evidence for damage. The sums count repeated cells in different fires separately.

## Model-ready files

The [split manifest](split_manifest.csv) gives one row per fire, its partition, validation role, UTC time range, and half-open row offsets inside its partition file. There are separate [training arrays](train_inputs.npz) (7,890 × 7) and [holdout arrays](holdout_inputs.npz) (6,355 × 7). No inferred labels, next-step outcomes or ecological responses are included.

```python
from pathlib import Path
import numpy as np
from scripts.phase3_hmm.model import unpack

base = Path("reports/phase3_hmm")
with np.load(base / "model_diag_12.npz", allow_pickle=False) as fitted:
    model = unpack(fitted)
with np.load(base / "train_inputs.npz", allow_pickle=False) as train:
    X, lengths = train["X"], train["lengths"]
    print(model.score(X, lengths=lengths) / len(X))
```

Both files use the **final 2020–23 transform**. Always rebuild the earlier folds from the raw panel using `search.make_folds` and fit the imputer and scaler within each fold. Reusing the final training matrix for 2022 or 2023 validation would leak those seasons' distribution into preprocessing.

The model consumes only `X` and `lengths`. `sequence_ids` matches the order of `lengths`. The other fields give feature order, partition name, row-level keys, start timestamps and a before-fill missingness mask. [supplement.json](supplement.json) records checksums of these exports and the downstream summaries.

## Data and split

The [collection audit](../../docs/phase12-audit/README.md) describes the sources, limitations and earlier data checks. These inputs are needed for a full replay.

| Data | What is read | Use |
|---|---|---|
| [12-hour panel](../../data/processed/alberta_12h_hmm_ready_2020_2026.parquet) | Projection of a 14,245 × 79 Parquet file | Feature construction, keys and quality checks |
| [Hour-ending weather patch](../../docs/phase12-audit/weather_hour_ending.parquet) | Season, fire ID, step, previous 168-hour precipitation and interval total | Correct `precip_prev_7d` before fitting. The 12-hour total is auxiliary. |
| [Annual arrival grids](../../data/spine/alberta-12h-2020-2026/) | `alberta-YYYY-12h.parquet` for each season | Exact-cell overlap and case-study mapping after fitting |
| [90 m pixel sample](../../data/processed/alberta_90m_pixel_sample_2020_2026.parquet) | Only `season, fire_id, step, row, col` | Attach previously computed labels. Ecology outcomes stay outside the HMM. |

Join intervals on `season, fire_id, step`, with step starting at zero. All sequences are unique, ordered and contiguous in UTC. Fit, score, forward-backward inference and Viterbi decoding reset at every fire.

- **Validation 2022.** Fit 2020–21 (23 fires, 500 steps), score 2022 (46 fires, 1,671 steps).
- **Validation 2023.** Fit 2020–22 (69 fires, 2,171 steps), score 2023 (85 fires, 5,719 steps).
- **Final fit.** Use 2020–23 (154 fires, 7,890 steps). The challenge collection was audited across all years before this modeling exercise. The external partition was excluded from model training, feature decisions, restart selection, cutoff setting and tuning.
- **Evaluation.** Score 2024–26 (160 fires, 6,355 steps), including 13 provisional 2026 fires. The earlier years alone give −6.060 on 6,260 intervals. Removing every holdout fire sharing any reconstructed 90 m cell with training leaves 131 fires and 3,680 intervals. The same fit still gains 0.437 over the eight-state comparison. This check cannot eliminate regional dependence.

## Preprocessing and fitting

The [input code](../../scripts/phase3_hmm/data.py) uses a seven-column allowlist. The matrix order is identical in every archived model.

| Feature | Source | Units and treatment |
|---|---|---|
| `area` | `delta_area_ha` | Hectares assigned in the current 12 hours. Preserve zero. |
| `shift` | `centroid_shift_m` | Divide by 90 for grid-cell units. Set to zero if cumulative and new counts are equal, meaning there was no previous area. |
| `hotspots` | `hotspot_count` | Number of matched detections. Absence of a detection can accompany positive assigned area. |
| `vpd` | `vpd_max` | Peak vapour pressure deficit in kPa |
| `gust` | `wind_gusts_10m_max` | Peak gust in km/h |
| `rain7` | corrected `precip_prev_7d` | mm ending at the start of the current step |
| `slope` | `slope_mean` | Degrees, using new cells or the cumulative footprint. Mask `grid_fallback` rectangles. |

Use `log1p`, training median imputation, then training mean and population standard deviation. All seven variables are nonnegative. Non-finite measurements become missing. Constant or all-missing fit columns trigger an error. The only missing measurements after masking are 250 training and 143 holdout slopes. There is no future interpolation of missing measurements in this pipeline.

The [model implementation](../../scripts/phase3_hmm/model.py) bounds variances or eigenvalues at 0.04 after each EM update. Fourteen of 84 diagonal variances reach this bound. A Gaussian approximation to zero-heavy counts and growth may generate additional states. Diagnostics include the two final log likelihood changes, unpenalized nominal parameter counts, AIC, BIC, covariance conditioning, state occupancy and fire support.

Each of 48 configurations received six starting seeds for both validation years. The [selection logic](../../scripts/phase3_hmm/selection.py) picks the training-best eligible restart within each fold. It uses mean annual validation log likelihood and a paired one-standard-error simplicity rule. The diagnostic floor and restart analyses were separate. The model order was frozen before external scoring. See the [protocol](protocol.json) and [model lock](lock.json).

## File guide

### Likelihood and model choice

| Files | Contents |
|---|---|
| [default_baselines.csv](default_baselines.csv) | Library defaults plus a reproducible seed at K = 1 and 2. All two-state starts were still changing at the iteration limit. |
| [preprocessing.csv](preprocessing.csv) and [fold_preprocessing.csv](fold_preprocessing.csv) | Training missingness, zeros, logged fill value, logged mean and standard deviation by feature. Statistics are fitted on the earlier years of each fold. |
| [validation_restarts.csv](validation_restarts.csv), [validation_folds.csv](validation_folds.csv), [validation_fire_ll.csv](validation_fire_ll.csv) | All 576 attempts, 96 fold/configuration summaries and the selected restarts' validation log likelihoods by fire. `picked` is based on training only. |
| [model_comparison.csv](model_comparison.csv) and [sensitivity.csv](sensitivity.csv) | Primary ranking and checks with fresh seed sets, additional state counts up to 24 and alternate variance bounds. A missing score indicates no usable fit. |
| [refit_restarts.csv](refit_restarts.csv) and [refit_summary.csv](refit_summary.csv) | Twelve development starts for each of six configurations. An ARI of one is trivial at K = 1. |
| [ll_by_fire.csv](ll_by_fire.csv), [likelihood.csv](likelihood.csv), [contrasts.csv](contrasts.csv) | Total natural log likelihood, per-step and fire-balanced summaries, and uncertainty for fixed model comparisons. A positive LL difference favours the primary model. A negative Brier difference favours it. |
| [spatial_overlap.csv](spatial_overlap.csv) and [input_drift.csv](input_drift.csv) | Number of 90 m cells shared with any training event, plus distribution shifts measured with the training transform. |

[model_diag_12.npz](model_diag_12.npz) is the primary fit. The other numerical models are [diagonal 8](model_diag_8.npz), [shared 9](model_tied_9.npz), [full 6](model_full_6.npz), [diagonal 1](model_diag_1.npz) and [shared 1](model_tied_1.npz). They store numeric arrays and feature names. Use `np.load(..., allow_pickle=False)`. The `start`, `transition`, `means` and `covariance` arrays use native state indices. Covariance layouts are K × d for diagonal, d × d for tied, and K × d × d for full. `state_order` maps a display position to its original parameter index, so the displayed transition matrix uses `A[order][:, order]`. The current release orders states by fitted mean log area. The files include `imputation`, `center`, `scale`, `features` and the EM `trace`. The last logged EM value precedes the final update. Reported likelihoods rescore the final parameters.

### Interpretations and downstream joins

| Files | Contents |
|---|---|
| [states_12h.parquet](states_12h.parquet) | 14,245 unique interval keys plus timestamps, partition, method and provisional flag. `state_viterbi` uses the whole sequence. `state_filtered` is the maximum-probability state given observations through t. `filtered_S01`…`filtered_S12` and `smoothed_S01`…`smoothed_S12` each sum to one. `p_max_filtered` and `p_max_smoothed` are row maxima. `ll_increment` is the forward log-density contribution. |
| [state_profiles.csv](state_profiles.csv), [state_means_z.csv](state_means_z.csv), [state_sd_z.csv](state_sd_z.csv) | Training medians in physical units by Viterbi assignment, separate fitted Gaussian centres and standard deviations on the standardized scale. `mean_run_hours` is model-implied. `next_extreme` is the next-interval risk conditional on a known current state. |
| [transitions.csv](transitions.csv), [occupancy.csv](occupancy.csv) | Transition probabilities, with current state in rows and next state in columns, and statistics on decoded and soft state prevalence by partition and year. |
| [state_restarts.csv](state_restarts.csv), [state_omissions.csv](state_omissions.csv), [training_stability.csv](training_stability.csv) | Restart agreement after matching labels and a post-selection training-only omission experiment. See [group membership](training_omissions.csv), [counts](training_stability_counts.csv) and [weather sensitivity](weather_sensitivity.csv). |
| [crosswalk_12_to_8_counts.csv](crosswalk_12_to_8_counts.csv), [state_pairs.csv](state_pairs.csv) | Counts comparing two training paths and exploratory distances between emissions and coarsened transition rows. Validate any proposed grouping on development data. |
| [area_by_state.csv](area_by_state.csv), [area_by_fire_state.csv](area_by_fire_state.csv) | Hard and smoothed allocations of step counts and area. Fractions use all steps or hectares within the stated partition or fire. Use these full cell totals instead of raw sample counts. |
| [pixel_state_keys.parquet](pixel_state_keys.parquet), [pixel_growth_state.parquet](pixel_growth_state.parquet) | 235,307 sampled cells linked many-to-one to assignment intervals. The first contains winning labels and maximum probabilities. The second explicitly contains `smoothed_S12` and `filtered_S12`. No ecological outcome entered the fit. |

An S12 posterior is a **current-state probability**. It differs from the probability of exceeding 875.61 ha in the next 12 hours. Use the original sample's design weights for footprint estimates based on the sample, or use the exact state area tables. The linked state is fire-wide at the time the cell was assigned. It is not measured at the cell. State outputs from the full fit are in-sample for development fires. Cross-fit at the fire level for predictive ecological validation. See the [region and recovery notes](../../docs/phase12-audit/README.md) before using downstream labels.

### Secondary next-step check

The [event definition](train_threshold.json), [out-of-fold decision data](oof_decisions.csv) and [decision lock](forecast_lock.json) precede test scoring. The event is strictly above the 90th percentile of training area after excluding each fire's first interval. Fold-specific cuts use only the earlier seasons. F1 cutoffs for HMM and logistic probabilities use pooled forward predictions in development. Thresholds for the constant control also use those folds. Its refitted score is slightly below the decision threshold, so it predicts zero positives. Persistence repeats the current binary flag.

[diagnostic_pairs.parquet](diagnostic_pairs.parquet) includes retrospective outcomes and model probabilities. The final interval of each fire is absent, leaving 7,736 training pairs and 6,195 holdout pairs. **Never use this table as a feature source.** See [scores](diagnostic_scores.csv) and [calibration](calibration.csv).

| Holdout control or model | AUROC | Average precision | Brier ↓ | F1 |
|---|---:|---:|---:|---:|
| Forward-filtered HMM | 0.9614 | 0.6801 | 0.0303 | 0.6086 |
| Logistic regression | 0.9606 | 0.7502 | 0.0234 | 0.6639 |
| Persistence | 0.8448 | 0.5163 | 0.0307 | 0.7077 |
| Training prevalence | 0.5000 | 0.0526 | 0.0521 | 0.0000 |

The HMM fits the joint sequence. Logistic regression directly targets the binary outcome and had a better Brier score and average precision here. Persistence had higher F1. Use as-of detections, weather, fire location and independent progression measurements before making any operational claim.

## Reproduce or extend

Run from the project root. The project `.venv` already contains the local packages. For a fresh Python 3.11 environment, install [requirements-phase3.txt](../../requirements-phase3.txt) into a separate virtual environment. A Jupyter-capable editor can open the notebook using that interpreter. The offline HTML works without Python, a server or internet access. Relative data links require the project directory structure.

```powershell
.venv/Scripts/python.exe -m scripts.phase3_hmm.evaluate --verify
.venv/Scripts/python.exe -m scripts.phase3_hmm.export_review --verify
.venv/Scripts/python.exe -m unittest -v scripts.phase3_hmm.test_pipeline
.venv/Scripts/python.exe -m scripts.phase3_hmm.execute_review
.venv/Scripts/python.exe -m scripts.phase3_hmm.render_review
```

The first command checks the [evaluation release](evaluation.json), the development and decision digests and the exact input versions. These detect accidental changes, without providing external proof of the ordering of steps. The second checks the supplementary exports. The third runs 18 regression tests. The last two execute the saved notebook in a new local kernel and generate its offline companion. The Jupyter kernel needs local loopback access. A pinned release may refuse to run with another version of the fit libraries or different data. Keep changed analyses in a separate run and preserve the original results.

The default review reconstructs the full selection from logged fits, refits six defaults, repeats all six starts of the hardest winning fold, refits the primary winning seed and rescores all locked references. For a **complete development rerun** in a new directory, set `REPEAT_DEVELOPMENT = True` in section 5 or run the following command with a fresh output path.

```powershell
.venv/Scripts/python.exe -m scripts.phase3_hmm.replicate --out reports/phase3_hmm/.cache/new_reproduction --jobs 4
```

The reproduction command reruns all 576 search fits, the 744 sensitivity fits, six final refits with 12 starts each, the decision rules, stability checks and omitted-fire analyses. It compares the regenerated development results with this release. It reads only the training observations for estimation and validation. For a repeat check of an existing replica, add `--check`. A clean reproduction has already matched the fitted parameters and results. Values may vary slightly across linear algebra implementations. Changing the code or the configuration for exploratory work after viewing the holdout requires new validation for any confirmatory claim.

[The source directory](../../scripts/phase3_hmm/) separates inputs, estimation, selection, sensitivity analysis, model freezing, forward filtering, diagnostic cutoffs, interpretation and external scoring. `footprint.py` generates post-fit summaries. `figures.py` holds the chart code. `python -m scripts.phase3_hmm.export_review` writes the model inputs, fire manifest and high-resolution figures. Publication exports include both PNG and SVG. The competition paper should label all 2026 analyses provisional.

