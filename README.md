# Frame sampling and score resolution in depth-based body condition scoring of dairy cows

This repository contains the Python analysis, the cow-level validation splits, held-out predictions, numerical results and figures for a study of frame sampling in a rotary milking parlor. It covers all four recording dates, with 1,283 eligible passages from 1,025 cows and 25,660 depth frames.

## Where to start

- **Check the reported estimates without the images.** Install the dependencies below. Run **python check.py** and **python check_extra.py** from the project root. The checks recompute summary measures and compare them with the supplied tables. They also verify cow separation and the paired contrasts.
- **Inspect individual predictions.** Start with [passages](results/passages.csv), [fold assignments](results/folds.csv), [split sizes](results/splits.csv) and [held-out predictions](results/predictions.csv). See the [metric summaries](results/metrics.csv) and [paired differences](results/differences.csv) for aggregate results.
- **Rebuild the study.** Download the data from the original deposit, extract both parts of the final date and follow the full-run instructions below. The source images and workbook are distributed by the depositors.
- **Inspect the figures.** See [the rendered and editable figures](figures/) and [their Python source](figures.py).

## Source data and attribution

Alexey Ruchay, Vladimir Kolpakov and Vitaly Riazanov (2026). *RGB-D Image Dataset for Automated Body Condition Scoring of Dairy Cows in Rotary Milking Parlors*. Zenodo. [10.5281/zenodo.20290988](https://doi.org/10.5281/zenodo.20290988). See also the [source article](https://doi.org/10.1016/j.compag.2026.112252).

The dataset is released under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The passage and frame tables reorganize source identifiers, grades, filenames and times and add computed fields. Figure 1 crops, color-maps and masks one depth image from 6 December 2024, passage 6, position 11. The statistical analyses and figures are products of this study. The data license applies to the source material.

## Reproduction

The reported run used 64-bit Python 3.8.19 on Windows build 19045, a GeForce RTX 4060 Ti, PyTorch 2.4.1+cu121, CUDA 12.1 and cuDNN 90100. Package versions are pinned in requirements.txt. Use the PyTorch distribution appropriate for the machine. The CPU branch uses the same design and may produce different neural predictions. Tiny numerical differences can occur across hardware and builds. The figures use Arial. The pinned versions describe the study environment. Use a separate environment to avoid changing other projects.

In a fresh environment with the listed versions, use these commands from the extracted package folder.

    python -m pip install -r requirements.txt
    python check.py
    python check_extra.py
    python run.py "/path/to/source" "/path/to/new-run"

Both checks run without raw images. check_extra.py verifies the calculations for Tables S11–S15 and consistency with the associated predictions. The main check validates the primary comparisons. It reads the included predictions and checks cross-validation groups, transfer exclusions, training controls, rounded outputs, MAE, RMSE, signed error, macro-MAE, tolerance and paired point estimates. It writes results/folds.csv. The complete run needs the source workbook and uncompressed dates. The destination must be new and outside the source tree. Several GB of temporary space are needed for decoded crop arrays. The source data are opened read-only. Predictions and exports are regenerated in the new directory. Run scripts from disk, not from the compressed archive.

Place Dataset.xlsx and the extracted date folders together. Top-level directory names must start with 06.12.2024, 20.02.2025, 20.03.2025 or 27.03.2025. At any level below those folders, each numbered passage contains depth and rgb directories with timestamped PNG names. The last date can occupy separate .1 and .2 branches. Do not leave duplicate copies of the same indexed path under the data root. The source workbook MD5 was 30868f345998cac63a48158b11c47983, matching the deposit listing.

All four recording dates are included. The analysis uses all 1,283 eligible passages from 1,025 cows, with 25,660 depth files. The input check compares the complete passage list with the supplied identifiers and scores, then verifies filenames, time order and decoded depth checksums. The reference files remain in this directory. New output goes to the requested directory.

To verify the source files without training models, run the following command with another new destination.

    python run.py "/path/to/source" "/path/to/input-check" --inputs-only

A full run reconstructs all splits and refits every model. It also regenerates numerical outputs and figures.

## Files and interpretation

- audit.py indexes actual files by date, numeric folder, modality and filename. It checks presence for both modalities, decodes depth only and calculates a SHA-256 checksum for each indexed depth array. The field matched_times compares the two sets of indexed basenames regardless of availability. The fields depth, rgb and decoded count actual matches and depth decodes. Raw RGB is never a predictor. Unindexed paths have no eligible BCS linkage.
- features.py implements the crop, filter, profiles, gap rules, component mask, timing, quality selection inputs and CNN maps. Temporal summaries omit undefined ridge coordinates.
- models.py runs the forest, L1 and CNN branches. CV holds out cows in five folds. LODO holds out whole dates, with test IDs removed from the other dates. Original and Pair repeat the corresponding designs on the original two dates. Seed 481 is used for the primary comparisons. Training uses all passages at each tree and all candidate features with randomized thresholds. The CNN inference budgets share a fit within a split. regularized.py adds a separate valid-pixel channel, random translations and flips, dropout and cow-disjoint early stopping followed by a full training-fold refit. The log records the validation subset size, validation MAE at the selected epoch and the last epoch run. Exact training IDs can be reconstructed by subtracting the test fold or excluding the held-out date and all its test IDs from the relevant cohort.
- stats_bcs.py computes summary metrics, paired percentile intervals, signed errors by grade, review flags and their Wilson intervals, calibration, overlap-grade standardization and diagnostic associations. Each test set has its own bootstrap strata based on per-cow median reference. The first eligible observation within each threshold denominator is selected by date then folder. No label-based calibration is used as an operational prediction.
- robustness.py repeats the analysis on the first three dates and on all four dates. It fits training-only date medians and a date-and-folder control. Outputs include grouped MAEs by date and results with equal weight per cow.
- outlines.py stores model-assisted visual vertices in coordinates on a 6 by 4 contact sheet, then converts them to local crop coordinates. The raw crop at each selected position was shown without the automated mask, using a reversed viridis range of 1,000 to 2,150 with zeros in gray. The visual traces are approximate and have no independent expert validation. They never enter fitting. The vertices.csv file gives crop coordinates.
- refit.py compares the unmodified five-frame model with training restricted to four grades and with two fixed target distributions. It also refits the inner offsets and repeats cow partitions or training-cow subsampling using seeds 7301 to 7320. In transfer experiments each repeat uses the original test set.
- diagnostics_extra.py counts profile ends filled by nearest-value extension, internal interpolations and the change in the projected mask centroid between positions 1 and 20. A missing endpoint mask makes this displacement undefined.
- inference.py adds held-out R², Lin’s concordance, paired context contrasts, aggregate training and test reweighting results, adjusted intervals and 20 additional equal-size fits in each original transfer direction using seeds 8931 to 8950. Fixed counts for the last diagnostic were chosen retrospectively from the two training histograms. Only training cases are sampled. This control is informative about the observed pair and is unsuitable for selecting a model to deploy.
- breakdown.py computes the ordered final-date quarters, checks counts at the upper cutoff and separates the contribution of the most frequent grade to output-rule comparisons.
- figures.py generates the three publication figures. The original image for Fig. 1 is 6 December folder 6, position 11. Its two panels have identical depth limits and show the original and restricted crops. Fig. 2 uses retained counts and Bonferroni-adjusted paired intervals from simultaneous.csv. Fig. 3 uses grouped predictions, with seed 481 for display jitter. PNGs are 600 dpi. SVG text remains editable.
- check.py verifies the tables from predictions. run.py coordinates a new run and preserves the supplied results. The snapshot files are UTF-8 CSV. Read dates as strings in day.month.year format.

## Numerical results

The fields date and frame identify one passage. The field position (1 through 20) identifies the timestamp order in a passage. animal_id is the source identifier. BCS is the supplied final grade. Split and passage files are keyed jointly by design, date, folder and, where applicable, fold.

| File in results | Contents |
| --- | --- |
| audit, passages, archive_scores, unmatched, unindexed, timestamps | Passage records, grade counts, file matches, times and depth checksums |
| folds, splits, predictions | Out-of-fold membership and bootstrap stratum, training/test counts and every held-out prediction |
| by_date, by_position, band_session, diagnostics, bands, gap_counts, timing | Quality diagnostics and elapsed times in milliseconds except effective_fps |
| vertices, visual_check | Trace coordinates, coverage and overlap per band |
| metrics, differences | Estimates and intervals by test set and paired differences computed as model minus vs |
| grade, counts_*, thresholds | Grade MAE, signed errors, confusion counts and animal-level intervals alongside passage totals |
| standardized, associations | Test-grade standardization and within-grade diagnostic correlations |
| robust_predictions, robust_metrics, grouped_by_date | Cohort and acquisition-order comparisons and cow-weighted errors |
| output_breakdown, recording_quarters | Absolute error by reporting rule at 3.25 and at other grades, and the four equal-sized parts of 27 March |
| agreement, context, cnn_training | R² and concordance alongside the main metrics, comparisons with recording context and inner-validation records |
| prior, prior_predictions, prior_standardized, balanced | Training counts and weights, individual predictions under each prior, test-standardized bias and equal-sized training repeats |
| simultaneous, refits | Bonferroni intervals for 32 frame contrasts and repeated fitting results |
| inner_predictions, inner_results, endpoints, centroid_motion, centroid_summary | Inner-offset models, endpoint extension versus interpolation and projected centroid shifts in pixels |

In metrics.csv, lo and hi bound MAE, rlo and rhi bound RMSE, centered is the retrospective MAE after removing the test mean signed error, and within is a fraction. Empty calibration entries indicate constant predictions. In differences.csv, unstr columns use an unstratified cluster bootstrap. Other bootstrap intervals stratify by the three score groups described in the Methods. Within a comparison, cow multiplicities are shared across predictors.

The unmasked frame budgets are One, Near3, Wide3, Five and All. Mask and CNN prefixes identify alternative representations. Conditional and Rounded refer to the Five fit. Median and Mean are image-independent training summaries. DateMean uses the training subset for a represented date only. Relative uses 35 flank differences, Middle retains bands 2–4, and Quality chooses the earliest frame minimizing the invalid fraction. PredMean and PredMedian pool predictions from five separate forests at positions 3, 7, 11, 15 and 19. L1 uses absolute-error splitting and averages terminal medians. DateFolder is a diagnostic control for acquisition order.

Please cite the original dataset separately when using these materials.

For Spearman correlations of model outputs, predictions are rounded to ten decimal places to keep numerically tied tree averages together across parallel summation orders. Error metrics retain full precision.

In the prior tables, b325 is mean prediction minus reference at 3.25, standardized averages the four shared grade-specific biases with the original two-date or four-date frequencies, and bias includes every eligible test grade. Uniform gives each common training grade 25% mass. Centered gives grades 3.00, 3.25, 3.50 and 3.75 masses 30%, 45%, 20% and 5%. Support uses their natural proportions. n_eff is the weight-based effective sample size, not a cow count. Full uses all available training grades.

The 32 primary frame comparisons consist of four alternatives to position 11 in each of eight evaluations. For each evaluation simultaneous.csv uses 100,000 paired stratified test-cow resamples and quantiles 0.025/32 and 1 − 0.025/32. All other bootstrap intervals are pointwise. Negative differences favor the listed method over the comparator. Refitting ranges are sensitivity summaries separate from the fixed-prediction bootstrap.
