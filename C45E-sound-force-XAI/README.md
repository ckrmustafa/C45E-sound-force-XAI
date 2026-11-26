# C45E-sound-force-XAI: leakage-free sensor ablation and explainable machine learning for surface roughness in turning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24232327.svg)](https://doi.org/10.5281/zenodo.24232327)

## Title

**Can audible cutting sound replace a force dynamometer for surface roughness prediction? A
leakage-free sensor ablation study with explainable machine learning and an open-source R-Shiny
tool for longitudinal turning of C45E steel**

Author: Mustafa Çakır, İskenderun Technical University (mustafa.cakir@iste.edu.tr).
This repository holds the code and results for the article submitted to *PeerJ Computer Science*.

## Description

This repository contains the R code that produces every result of the article, and an
interactive R-Shiny application built on the same analysis engine.

The study asks whether features of the audible cutting sound, recorded with an ordinary
microphone, carry the same information about the finished surface as the cutting force
components measured with a three-component dynamometer. The targets are the arithmetic mean
roughness Ra and the maximum height Rz in longitudinal turning of C45E steel. Four nested
predictor sets (sensor scenarios) are compared:

| Scenario | Predictors |
|---|---|
| S1 | cutting parameters: cutting speed v, depth of cut ap, feed f |
| S2 | S1 + cutting force components Ft, Fr, Fa |
| S3 | S1 + K = 6 sound features selected inside each training fold |
| S4 | S2 + the same sound features |

Six learners are evaluated with the same 10-fold cross-validation repeated five times: multiple
linear regression (MLR), support vector regression (SVR), k-nearest neighbours (KNN), random
forest (RF), extreme gradient boosting (XGBoost) and a multilayer perceptron (ANN). All
data-dependent steps run inside each training fold, so no information leaks from the test trials
into the models. Scenarios are compared with the corrected resampled t-test, and the models are
explained with permutation importance and Shapley values (DALEX).

## Dataset Information

The study uses **third-party, publicly available data only**. No new experiments were performed,
and the data are **not redistributed** in this repository.

* **Source:** Mitrović V, Trifunović M, Janković P, Madić M, Zdravković M (2026). *Sound, surface
  roughness and cutting force components in longitudinal turning of C45 steel at different
  cutting regimes*, Version 2. Mendeley Data.
* **Repository:** Mendeley Data
* **DOI:** [10.17632/y89s8vn8r4.2](https://doi.org/10.17632/y89s8vn8r4.2)
* **URL:** <https://data.mendeley.com/datasets/y89s8vn8r4/2>
* **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Data descriptor:** Mitrović et al. (2025), *Data in Brief* 62:112051,
  doi:[10.1016/j.dib.2025.112051](https://doi.org/10.1016/j.dib.2025.112051)

**Content.** 100 trials in a full-factorial design: 4 cutting speeds × 5 depths of cut × 5 feeds
on C45E bars (POTISJE PA-C 30 lathe, Pramet CNMG 120408E-NF insert, nose radius 0.8 mm).

| File | Content used here |
|---|---|
| `cutting_parameters.csv` | trial number, cutting speed v (m/min), depth of cut ap (mm), feed f (mm/rev) |
| `force_features.csv` | median tangential, radial and axial force Ft, Fr, Fa (N); Kistler 9265A dynamometer, samples above 50 N |
| `sound_features.csv` | 260 features of a 1-s, RMS-normalised segment recorded at 96 kHz / 24 bit (Tascam DR-05): 25 frame-wise vectors (spectral centroid, bandwidth, roll-off, flatness, 7 spectral-contrast bands, 13 MFCCs, zero-crossing rate) × 10 statistics, plus 10 statistics of the raw waveform |
| `surface_roughness_features.csv` | Ra and Rz (µm), mean of two readings with a Mahr MarSurf XR 1 profilometer |

**How to obtain it.** Download Version 2 from the URL above and copy the four CSV files into
`datasets/`:

```
datasets/cutting_parameters.csv
datasets/force_features.csv
datasets/sound_features.csv
datasets/surface_roughness_features.csv
```

The loader finds the trial number, speed, depth, feed, force and Ra/Rz columns by name. It
handles unnamed (pandas) index columns, 0- or 1-based trial numbers, semicolon or decimal-comma
files and replicate roughness columns. If the files cannot be matched, it stops with an explicit
message.

## Code Information

| Path | Purpose |
|---|---|
| `R/pipeline.R` | Analysis engine: data loading and merging, constant-feature and collinearity filters, in-fold sound-feature ranking, six learners with tuning, repeated k-fold cross-validation, corrected resampled t-test with Holm adjustment, DALEX explanations, response surfaces and figures |
| `run_pipeline.R` | Command-line script that reproduces every table and figure of the article into `results/` |
| `app.R` | Interactive R-Shiny decision-support application (uses `R/pipeline.R`) |
| `install.R` | Installs and loads the required CRAN packages |
| `scripts/make_method_figures.py` | Draws Figures 1–4 of the article (workflow, kinematic roughness, spindle period, sound-feature correlations) from first principles and published values |
| `results/` | Outputs of the run reported in the article (see below) |
| `datasets/` | Place for the four Mendeley Data CSV files (empty in the repository) |
| `CITATION.cff`, `.zenodo.json` | Citation metadata |
| `LICENSE` | MIT licence |

**Contents of `results/`.**

| File | Article item |
|---|---|
| `Table_descriptive_statistics.csv` | Table 5 |
| `Table_correlations_parameters_forces_roughness.csv` | Correlations between cutting parameters, forces and roughness (Results text) |
| `Table_benchmark_Ra.csv`, `Table_benchmark_Rz.csv`, `Benchmark_*.xlsx` | Tables 6–8, Table S1 (fold-level results, selected features, paired tests) |
| `Table_S2_*` | Table S2: analysis without the vibration-affected trials (v = 248 m/min, ap = 3.00 mm) |
| `Table_S3_sensitivity_K_cutoff_*.csv` | Table S3: sensitivity to the number of sound features K and the correlation cut-off |
| `Table_S4_*` | Table S4: leakage-free vs. leaky protocol and tuned vs. untuned random forest |
| `Fig_ablation_*`, `Fig_OOF_*`, `Fig_importance_*`, `Fig_SHAP_*`, `Fig_surface_*` | Figures 5–8 and 10 |
| `run_info.txt`, `sessionInfo.txt` | Run settings, random seed and package versions |

## Usage Instructions

1. Download the dataset and place the four CSV files in `datasets/` (see *Dataset Information*).
2. Open a terminal in the repository folder and install the packages once:

   ```bash
   Rscript install.R
   ```

3. Reproduce the article:

   ```bash
   Rscript run_pipeline.R                  # main results for Ra and Rz (~8 min on two cores)
   Rscript run_pipeline.R --sensitivity    # adds Tables S2 and S3 (~40 min)
   Rscript run_pipeline.R --protocol       # adds Table S4 (~15 min)
   Rscript run_pipeline.R --target=Ra      # one target only
   Rscript run_pipeline.R --quick          # fast smoke test (fewer repeats); not for reporting
   ```

   From the R console (for example RStudio on Windows), run the script through `system2`:

   ```r
   system2(file.path(R.home("bin"), "Rscript"),
           c("run_pipeline.R", "--sensitivity", "--protocol"))
   ```

   `run_pipeline.R` refuses to run on synthetic demo data, so demo numbers cannot reach
   `results/`.

4. Start the interactive application:

   ```r
   shiny::runApp()
   ```

   The application loads the CSV files from `datasets/` or from files uploaded in the interface.
   Its tabs cover data exploration, the sensor ablation benchmark, explanations and a
   process-planning surface. Without the CSV files it starts on **synthetic demo data**, which
   is flagged in red on every screen and exported figure. Results from demo mode must not be
   reported.

5. Optional: regenerate Figures 1–4 with Python 3 (numpy, matplotlib):

   ```bash
   python scripts/make_method_figures.py <output-folder>
   ```

## Requirements

* **R ≥ 4.3** with the CRAN packages `caret`, `randomForest`, `e1071`, `nnet`, `xgboost`,
  `DALEX`, `ggplot2`, `openxlsx`, `shiny`, `bslib` and `DT` (installed by `install.R`).
* Tested with R 4.3.3 (Ubuntu 24.04) and R 4.6.1 (Windows 11); caret 6.0-94, randomForest
  4.7-1.1, e1071 1.7-14, nnet 7.3-19, xgboost 3.2.1.1, DALEX 2.5.4, shiny 1.8.0, bslib 0.6.1,
  DT 0.31, ggplot2 3.4.4, openxlsx 4.2.5.2. The full session information is in
  `results/sessionInfo.txt`.
* Optional, for Figures 1–4 only: Python ≥ 3.9 with numpy and matplotlib.
* Hardware: any desktop computer; a run of the main analysis takes about 8 minutes on two cores.
  The random seed (42) is fixed, and XGBoost uses one thread, so results are reproducible.

## Methodology

1. **Data processing.** The four files are merged by trial number. Sound features that are
   constant or near-constant (sd/|mean| ≤ 1e-4) are removed; three raw-signal statistics are
   constant because of the RMS normalisation.
2. **Resampling.** 10-fold cross-validation repeated five times gives 50 outer folds. The same
   folds are used for every scenario and learner, so the comparisons are paired.
3. **In-fold feature selection (S3, S4).** Inside each outer training fold, highly correlated
   sound features are removed (`caret::findCorrelation`, |r| > 0.90). The remaining features
   are then ranked by absolute Pearson correlation with the target, and the top K = 6 are kept.
   The test fold is never used.
4. **Learners and tuning.** MLR has no tuning. SVR (radial kernel) is tuned with `e1071::tune`,
   and KNN and ANN (`nnet`) with `caret`, all by inner 5-fold cross-validation. Random forest
   `mtry` is chosen from {1, ⌊p/3⌋, ⌊p/2⌋, p} by out-of-bag error. XGBoost uses fixed settings
   (eta 0.05, depth 3, 300 rounds). Predictors are scaled inside the fold where required.
5. **Evaluation.** RMSE, MAE, R² and MAPE are computed on each outer test fold and reported as
   mean ± SD over the 50 folds.
6. **Statistical comparison.** Scenario pairs are compared on fold-level RMSE with the
   Nadeau–Bengio corrected resampled t-test, with Holm adjustment across learners and
   comparisons.
7. **Explanation.** Models refitted on all 100 trials are explained with permutation importance
   (`DALEX::model_parts`, 50 permutations) and Shapley values (`DALEX::predict_parts`,
   25 orderings). These describe the fitted models; they are not accuracy estimates.
8. **Protocol check (Table S4).** The analysis is repeated with feature selection on the full
   data before splitting (leaky protocol), and with an untuned random forest, to show how these
   choices change the conclusions.

## Citations

If you use this code, please cite the article and the archived software:

* Çakır M. Can audible cutting sound replace a force dynamometer for surface roughness
  prediction? A leakage-free sensor ablation study with explainable machine learning and an
  open-source R-Shiny tool for longitudinal turning of C45E steel. *PeerJ Computer Science*
  (submitted).
* Çakır M (2026). C45E-sound-force-XAI (Version 1.0.0) [Computer software]. Zenodo.
  doi:[10.5281/zenodo.24232327](https://doi.org/10.5281/zenodo.24232327)

Please also cite the dataset and its descriptor:

* Mitrović V, Trifunović M, Janković P, Madić M, Zdravković M (2026). Sound, surface roughness
  and cutting force components in longitudinal turning of C45 steel at different cutting
  regimes (Version 2). Mendeley Data. doi:[10.17632/y89s8vn8r4.2](https://doi.org/10.17632/y89s8vn8r4.2)
* Mitrović V, Zdravković M, Trifunović M, Madić M, Janković P (2025). Dataset for exploring
  relation between sound and cutting forces components in longitudinal turning of C45E steel.
  *Data in Brief* 62:112051. doi:[10.1016/j.dib.2025.112051](https://doi.org/10.1016/j.dib.2025.112051)

Methods used:

* Nadeau C, Bengio Y (2003). Inference for the generalization error. *Machine Learning*
  52(3):239–281. doi:[10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)
* Biecek P (2018). DALEX: explainers for complex predictive models in R. *Journal of Machine
  Learning Research* 19(84):1–5.

Machine-readable citation metadata are in `CITATION.cff`.

## License & Contribution Guidelines

**License.** The code is released under the MIT licence (see `LICENSE`). The dataset is not part
of this repository and remains under its own CC BY 4.0 licence; cite its authors when you use it.

**Contributions.** Bug reports, questions and suggestions are welcome through
[GitHub Issues](https://github.com/ckrmustafa/C45E-sound-force-XAI/issues). To propose a change,
fork the repository, create a branch, and open a pull request that describes the change and
the reason for it. Please keep the analysis leakage-free: any new data-dependent step must run
inside the training folds. Keep R source files ASCII-only (use `\u` escapes for special
characters). Check that `Rscript run_pipeline.R --quick` runs without errors before you submit.

**Use of generative AI.** The code was written, debugged and tested with the assistance of
Claude (Anthropic, Claude Opus 5.5, November 2026). The author reviewed the code and verified
all results.
