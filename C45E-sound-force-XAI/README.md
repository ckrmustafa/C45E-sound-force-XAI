# C45E turning: sound–force sensor fusion and explainable ML for surface roughness

Code and results for:

> Çakır M. *Can audible cutting sound replace a force dynamometer for surface roughness prediction?
> A leakage-free sensor ablation study with explainable machine learning and an open-source R-Shiny
> tool for longitudinal turning of C45E steel.* Submitted to PeerJ Computer Science.

Archived version: DOI [ZENODO-DOI](https://doi.org/ZENODO-DOI)

## Contents

| Path | Purpose |
|---|---|
| `R/pipeline.R` | Analysis engine: data loading, in-fold feature selection, six learners, repeated k-fold CV, corrected resampled t-test, DALEX explanations, figures |
| `run_pipeline.R` | Reproduces every table and figure of the paper into `./results/` |
| `app.R` | Interactive R-Shiny decision-support panel (uses the same engine) |
| `install.R` | Installs the required CRAN packages |
| `scripts/make_method_figures.py` | Draws Figures 1–4 (workflow, kinematics, spindle period, correlation matrix) |
| `results/` | Outputs of the run reported in the paper |
| `datasets/` | Put the four Mendeley Data v2 CSV files here (not redistributed) |

## Data

Mitrović V, Trifunović M, Janković P, Madić M, Zdravković M (2026). *Sound, surface roughness and
cutting force components in longitudinal turning of C45 steel at different cutting regimes*, v2.
Mendeley Data, doi:[10.17632/y89s8vn8r4.2](https://doi.org/10.17632/y89s8vn8r4.2) (CC BY 4.0).

Download the dataset and copy these files into `datasets/`:

```
datasets/cutting_parameters.csv
datasets/force_features.csv
datasets/sound_features.csv
datasets/surface_roughness_features.csv
```

The loader identifies the trial number, speed/depth/feed, force and Ra/Rz columns by name, handles
unnamed (pandas) index columns, 0- or 1-based trial numbers, semicolon/decimal-comma files and
replicate roughness columns, and stops with an explicit message if the files cannot be matched.

## Reproduce the paper

From a terminal in this folder:

```bash
Rscript install.R                          # once
Rscript run_pipeline.R                     # main results, Ra and Rz (~8 min on two cores)
Rscript run_pipeline.R --sensitivity       # + Tables S2 and S3 (~40 min)
Rscript run_pipeline.R --protocol          # + Table S4 (protocol comparison, ~15 min)
Rscript run_pipeline.R --target=Ra         # one target only
```

From the R console (e.g. RStudio on Windows), use:

```r
system2(file.path(R.home("bin"), "Rscript"), c("run_pipeline.R", "--sensitivity", "--protocol"))
```

`run_pipeline.R` refuses to run on synthetic demo data, so demo numbers can never reach `results/`.

## Interactive app

```r
shiny::runApp()
```

Without the CSV files the app starts on **synthetic demo data**, flagged in red on every screen and
exported figure. Results obtained in demo mode must not be reported.

## Methodological notes

* Collinearity filtering (`caret::findCorrelation`, |r| > 0.90), top-K sound-feature ranking,
  scaling and hyper-parameter tuning (SVR, KNN, ANN by inner 5-fold CV; random-forest `mtry` by
  out-of-bag error) are done **inside each outer training fold**.
* All scenarios (S1–S4) and learners use the **same** 50 outer folds (10-fold × 5 repeats);
  differences are tested with the Nadeau–Bengio corrected resampled t-test and Holm adjustment.
* Explanations (permutation importance, Shapley values via DALEX) use models refitted on all trials
  and describe those models; they are not accuracy estimates.

## Tested environment

R 4.3.3 (Ubuntu 24.04) and R 4.6.1 (Windows 11); caret 6.0-94, randomForest 4.7-1.1, e1071 1.7-14,
nnet 7.3-19, xgboost 3.2.1.1, DALEX 2.5.4, shiny 1.8.0, bslib 0.6.1, DT 0.31, ggplot2 3.4.4,
openxlsx 4.2.5.2. Full session information: `results/sessionInfo.txt`.

## Use of generative AI

The code was written, debugged and tested with the assistance of Claude (Anthropic, Claude Opus 5.5,
November 2026). The author reviewed the code and verified all results.

## Licence and citation

Code: MIT licence (see `LICENSE`). Please cite the article and the archived software (`CITATION.cff`).
