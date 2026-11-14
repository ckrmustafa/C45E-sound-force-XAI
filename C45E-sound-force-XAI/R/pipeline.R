# ==============================================================================
# pipeline.R  -  Analysis engine shared by app.R (interactive) and
#                run_pipeline.R (batch reproduction of every table and figure)
#
# Study : Acoustic-force sensor fusion and explainable machine learning for
#         surface roughness (Ra, Rz) prediction in longitudinal turning of
#         C45E steel (submitted to PeerJ Computer Science)
# Data  : Mitrovic et al. (2026) Mendeley Data v2, doi:10.17632/y89s8vn8r4.2
#         described in Mitrovic et al. (2025) Data in Brief 62:112051
#
# Design principles
#   * No information from a test fold is used for feature selection, scaling or
#     hyper-parameter tuning (all are done inside each outer training fold).
#   * Every scenario and every algorithm is evaluated on the SAME outer folds,
#     so differences between them are paired and can be tested.
#   * Synthetic demo data exist only to let the interface run without the CSV
#     files; they are flagged everywhere and must never be reported.
# ==============================================================================

suppressPackageStartupMessages({
  library(caret)
  library(randomForest)
  library(xgboost)
  library(e1071)
  library(nnet)
  library(DALEX)
  library(ggplot2)
  library(openxlsx)
})

ALGORITHMS <- c("MLR", "SVR (RBF)", "KNN", "Random Forest", "XGBoost", "ANN (MLP)")
SCENARIOS  <- c(S1 = "S1: Parameters (v, ap, f)",
                S2 = "S1 + forces (Ft, Fr, Fa)",
                S3 = "S1 + selected sound features",
                S4 = "S1 + forces + selected sound features")
SC_SHORT   <- c(S1 = "S1 (v, ap, f)", S2 = "S2 (S1 + forces)", S3 = "S3 (S1 + sound)",
                S4 = "S4 (S1 + forces + sound)")
PARAM_COLS <- c("v", "ap", "f")
FORCE_COLS <- c("Ft", "Fr", "Fa")
MU <- "\u00b5m"

# ------------------------------------------------------------------------------
# 1. Data loading and harmonisation
# ------------------------------------------------------------------------------
.find_col <- function(nms, patterns, what, file) {
  for (p in patterns) {
    hit <- grep(p, nms, ignore.case = TRUE, value = TRUE)
    if (length(hit) >= 1) return(hit[1])
  }
  stop(sprintf("Could not identify the '%s' column in %s. Columns found: %s",
               what, file, paste(nms, collapse = ", ")), call. = FALSE)
}

# Read a CSV whatever the separator / decimal mark; detect or create the trial ID
.read_table <- function(path, label) {
  first <- readLines(path, n = 1, warn = FALSE, encoding = "UTF-8")
  sep <- if (lengths(regmatches(first, gregexpr(";", first))) > lengths(regmatches(first, gregexpr(",", first)))) ";" else ","
  d <- read.csv(path, sep = sep, dec = if (sep == ";") "," else ".", check.names = FALSE,
                stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
  names(d) <- trimws(names(d))
  # Unnamed columns (pandas index exports: "", "Unnamed: 0", "X", "...1") get a placeholder name
  unnamed <- names(d) == "" | grepl("^(Unnamed|X$|X\\.\\d+$|\\.\\.\\.\\d+$)", names(d))
  names(d)[unnamed] <- paste0(".unnamed", seq_len(sum(unnamed)))
  named_id <- grep("^(experiment|exp|trial|test|run|id|no|nr|sample|#)", names(d), ignore.case = TRUE)
  cand <- if (length(named_id)) named_id[1] else 1L
  raw <- d[[cand]]
  id <- suppressWarnings(as.integer(gsub("[^0-9]", "", as.character(raw))))
  integer_like <- is.character(raw) || (is.numeric(raw) && all(abs(raw - round(raw)) < 1e-9, na.rm = TRUE))
  looks_like_id <- length(id) == nrow(d) && !anyNA(id) && !anyDuplicated(id) && integer_like
  if (looks_like_id) {
    d <- d[, -cand, drop = FALSE]
  } else {
    message(sprintf("%s: no usable trial-number column found ('%s' starts with %s); rows are matched by order.",
                    label, names(d)[cand], paste(head(raw, 3), collapse = ", ")))
    id <- seq_len(nrow(d))
  }
  # Any remaining unnamed column is an index, never a feature
  d <- d[, !startsWith(names(d), ".unnamed"), drop = FALSE]
  cbind(experiment = id, d)
}

# Harmonise ID bases: a 0-based index (0..n-1) in one file vs 1..n in the others
.align_ids <- function(tabs, labels) {
  n <- nrow(tabs[[1]])
  zero <- vapply(tabs, function(d) setequal(d$experiment, 0:(n - 1)), logical(1))
  one  <- vapply(tabs, function(d) setequal(d$experiment, 1:n), logical(1))
  if (any(zero) && any(one)) for (i in which(zero)) {
    message(sprintf("%s: trial numbers run 0..%d; shifted by +1 to match the other files.", labels[i], n - 1))
    tabs[[i]]$experiment <- tabs[[i]]$experiment + 1L
  }
  tabs
}

# Numeric conversion tolerant to decimal commas, units and spaces; reports what failed
.to_num <- function(x, what = "", quiet = FALSE) {
  if (is.numeric(x)) return(x)
  y <- trimws(as.character(x))
  y <- gsub(",", ".", y, fixed = TRUE)
  y <- gsub("[^0-9eE+.-]", "", y)
  out <- suppressWarnings(as.numeric(y))
  failed <- unique(x[is.na(out) & !is.na(x) & nzchar(trimws(as.character(x)))])
  if (length(failed) && !quiet)
    warning(sprintf("Column '%s': %d value(s) could not be read as numbers, e.g. %s", what,
                    sum(is.na(out) & !is.na(x)), paste(head(failed, 3), collapse = ", ")), call. = FALSE)
  out
}

read_mendeley_v2 <- function(cp_path, ff_path, sf_path, sr_path) {
  cp <- .read_table(cp_path, "cutting_parameters.csv")
  ff <- .read_table(ff_path, "force_features.csv")
  sf <- .read_table(sf_path, "sound_features.csv")
  sr <- .read_table(sr_path, "surface_roughness_features.csv")
  n_rows <- vapply(list(cp, ff, sf, sr), nrow, integer(1))
  if (length(unique(n_rows)) == 1) {
    tabs <- .align_ids(list(cp, ff, sf, sr), c("cutting_parameters.csv", "force_features.csv",
                                               "sound_features.csv", "surface_roughness_features.csv"))
    cp <- tabs[[1]]; ff <- tabs[[2]]; sf <- tabs[[3]]; sr <- tabs[[4]]
  }
  if (length(unique(n_rows)) != 1)
    stop(sprintf("The four files have different numbers of rows (%s).", paste(n_rows, collapse = ", ")), call. = FALSE)

  # Cutting parameters: tolerate the header variants used across versions
  cpn <- names(cp)[-1]
  v_col  <- .find_col(cpn, c("^v([^a-z]|$)", "^vc", "speed"), "cutting speed", "cutting_parameters.csv")
  ap_col <- .find_col(cpn, c("^ap([^a-z]|$)", "^a_p", "depth"), "depth of cut", "cutting_parameters.csv")
  f_col  <- .find_col(cpn, c("^f([^a-z]|$)", "^fn", "feed"), "feed rate", "cutting_parameters.csv")
  cp <- data.frame(experiment = cp$experiment, v = .to_num(cp[[v_col]], v_col),
                   ap = .to_num(cp[[ap_col]], ap_col), f = .to_num(cp[[f_col]], f_col))

  # Forces (median values in N, as published)
  ffn <- names(ff)[-1]
  ff <- data.frame(experiment = ff$experiment,
                   Ft = .to_num(ff[[.find_col(ffn, "^Ft", "Ft", "force_features.csv")]], "Ft"),
                   Fr = .to_num(ff[[.find_col(ffn, "^Fr", "Fr", "force_features.csv")]], "Fr"),
                   Fa = .to_num(ff[[.find_col(ffn, "^Fa", "Fa", "force_features.csv")]], "Fa"))

  # Roughness: average replicate readings when more than one column exists
  ra_cols <- grep("^Ra", names(sr), ignore.case = TRUE, value = TRUE)
  rz_cols <- grep("^Rz", names(sr), ignore.case = TRUE, value = TRUE)
  if (!length(ra_cols) || !length(rz_cols))
    stop("surface_roughness_features.csv must contain columns starting with 'Ra' and 'Rz'.", call. = FALSE)
  num_block <- function(cols) as.data.frame(lapply(sr[cols], .to_num, what = "roughness"))
  sr <- data.frame(experiment = sr$experiment,
                   Ra = rowMeans(num_block(ra_cols), na.rm = TRUE),
                   Rz = rowMeans(num_block(rz_cols), na.rm = TRUE))

  # Sound features: every numeric column except the ID; keep original names
  # Recording metadata (e.g. input_level_setting in v2) is not a sound feature
  sf <- sf[, !grepl("input_level|level_setting|gain", names(sf), ignore.case = TRUE), drop = FALSE]
  for (j in setdiff(names(sf), "experiment"))
    if (!is.numeric(sf[[j]])) { x <- suppressWarnings(.to_num(sf[[j]], j, quiet = TRUE)); if (mean(is.na(x)) < 0.5) sf[[j]] <- x }
  num <- vapply(sf, is.numeric, logical(1)); num["experiment"] <- FALSE
  sound_cols <- names(sf)[num]
  clash <- intersect(sound_cols, c(PARAM_COLS, FORCE_COLS, "Ra", "Rz"))
  if (length(clash)) { names(sf)[match(clash, names(sf))] <- paste0("snd_", clash); sound_cols[match(clash, sound_cols)] <- paste0("snd_", clash) }
  sf <- sf[, c("experiment", sound_cols)]

  df <- Reduce(function(x, y) merge(x, y, by = "experiment", incomparables = NA), list(cp, sr, ff, sf))
  df <- df[order(df$experiment), ]
  if (nrow(df) != n_rows[1])
    stop(sprintf("Merging on the trial number gave %d rows instead of %d. First IDs per file: %s",
                 nrow(df), n_rows[1], paste(vapply(list(cp, ff, sf, sr), function(d) paste(head(d$experiment, 3), collapse = "/"), ""),
                                           collapse = " | ")), call. = FALSE)
  bad <- names(which(colSums(is.na(df[, c(PARAM_COLS, FORCE_COLS, "Ra", "Rz")])) > 0))
  if (length(bad)) warning("Missing values remain in: ", paste(bad, collapse = ", "),
                           " - affected trials are dropped from the benchmark.", call. = FALSE)
  rownames(df) <- NULL
  attr(df, "sound_cols") <- sound_cols
  attr(df, "synthetic")  <- FALSE
  attr(df, "data_mode")  <- sprintf("Mendeley Data v2 CSV files (N = %d trials, %d sound features, %d complete cases)",
                                    nrow(df), length(sound_cols), sum(complete.cases(df)))
  attr(df, "roughness_replicates") <- c(Ra = length(ra_cols), Rz = length(rz_cols))
  df
}

# Synthetic demo data: ONLY for exercising the interface without the CSV files.
make_demo_data <- function(seed = 2026) {
  set.seed(seed)
  g <- expand.grid(f = c(0.142, 0.178, 0.214, 0.249, 0.285),
                   ap = c(0.80, 1.35, 1.90, 2.45, 3.00), v = c(160, 189, 219, 248))
  g$experiment <- seq_len(nrow(g))
  n <- nrow(g)
  g$Ft <- 1950 * g$ap^0.92 * g$f^0.78 * (g$v / 160)^(-0.06) + rnorm(n, 0, 14)
  g$Fr <- 0.42 * g$Ft + rnorm(n, 0, 8)
  g$Fa <- 0.58 * g$Ft + rnorm(n, 0, 9)
  lat <- as.numeric(scale(0.55 * scale(g$f) + 0.30 * scale(g$v) + 0.25 * scale(g$ap) + rnorm(n, 0, 0.25)))
  snd <- data.frame(
    SCE_mean = 3200 + 680 * lat + rnorm(n, 0, 45), SRO_mean = 6800 + 1450 * lat + rnorm(n, 0, 60),
    SBA_mean = 2950 + 520 * lat + rnorm(n, 0, 85), SFL_mean = 0.045 + 0.015 * lat + rnorm(n, 0, 0.004),
    ZCR_mean = 0.068 + 0.021 * lat + rnorm(n, 0, 0.004),
    MFCC_mean_06 = -18.5 + 4.8 * as.numeric(scale(g$Ft)) + rnorm(n, 0, 0.9),
    MFCC_std_02 = 8.2 + 1.9 * as.numeric(scale(g$f)) + rnorm(n, 0, 0.5),
    SCO_mean_06 = 24 + 3.4 * as.numeric(scale(g$ap)) + rnorm(n, 0, 0.7),
    SCE_entropy = 4.15 + 0.18 * as.numeric(scale(g$f)) + rnorm(n, 0, 0.04),
    RAW_rms = 1)
  ra_kin <- g$f^2 / (32 * 0.8) * 1000
  g$Ra <- pmax(0.85 + 0.72 * ra_kin - 0.0028 * (g$v - 160) + 0.14 * g$ap + 0.0012 * g$Fr + rnorm(n, 0, 0.09), 0.4)
  g$Rz <- pmax(4.15 * g$Ra + 0.35 * g$ap + rnorm(n, 0, 0.28), 1.8)
  df <- cbind(g[, c("experiment", "v", "ap", "f", "Ra", "Rz", "Ft", "Fr", "Fa")], snd)
  attr(df, "sound_cols") <- names(snd)
  attr(df, "synthetic")  <- TRUE
  attr(df, "data_mode")  <- "SYNTHETIC DEMO DATA - interface test only, NOT for publication (load the Mendeley v2 CSV files)"
  df
}

load_turning_data <- function(cp_path = NULL, ff_path = NULL, sf_path = NULL, sr_path = NULL,
                              data_dir = "datasets") {
  files <- c(cp = "cutting_parameters.csv", ff = "force_features.csv",
             sf = "sound_features.csv", sr = "surface_roughness_features.csv")
  paths <- list(cp = cp_path, ff = ff_path, sf = sf_path, sr = sr_path)
  for (k in names(files)) if (is.null(paths[[k]]) && file.exists(file.path(data_dir, files[[k]])))
    paths[[k]] <- file.path(data_dir, files[[k]])
  if (all(!vapply(paths, is.null, logical(1))))
    return(read_mendeley_v2(paths$cp, paths$ff, paths$sf, paths$sr))
  make_demo_data()
}

# ------------------------------------------------------------------------------
# 2. Feature selection (fitted on training rows only)
# ------------------------------------------------------------------------------
select_sound_features <- function(train_df, sound_cols, target, cutoff = 0.90, top_k = 6) {
  s <- train_df[, sound_cols, drop = FALSE]
  # Drop constant columns, including those constant up to floating-point rounding
  # (RAW_rms, RAW_std, RAW_variance after RMS normalisation vary only at ~1e-7 relative)
  keep <- vapply(s, function(x) is.numeric(x) && !anyNA(x) && sd(x) > 1e-12 &&
                   sd(x) / max(abs(mean(x)), 1e-12) > 1e-4, logical(1))
  s <- s[, keep, drop = FALSE]
  if (ncol(s) == 0) return(list(selected = character(0), pruned = character(0)))
  cm <- suppressWarnings(cor(s))
  drop <- if (ncol(s) > 1) findCorrelation(cm, cutoff = cutoff, exact = FALSE) else integer(0)
  retained <- if (length(drop)) colnames(s)[-drop] else colnames(s)
  rel <- abs(vapply(s[, retained, drop = FALSE], function(x) cor(x, train_df[[target]]), numeric(1)))
  rel <- sort(rel, decreasing = TRUE)
  list(selected = head(names(rel), min(top_k, length(rel))), relevance = rel, retained = retained)
}

scenario_features <- function(sc, sel) {
  switch(sc, S1 = PARAM_COLS, S2 = c(PARAM_COLS, FORCE_COLS),
         S3 = c(PARAM_COLS, sel), S4 = c(PARAM_COLS, FORCE_COLS, sel))
}

# ------------------------------------------------------------------------------
# 3. Learners: fit on training data (with inner tuning), predict on new data
# ------------------------------------------------------------------------------
INNER <- function() trainControl(method = "cv", number = 5)

fit_learner <- function(algo, x, y, seed = 1) {
  set.seed(seed)
  x <- as.data.frame(x)
  switch(algo,
    "MLR" = {
      m <- lm(y ~ ., data = cbind(x, y = y)); list(algo = algo, m = m)
    },
    "SVR (RBF)" = {
      p <- ncol(x)
      tn <- e1071::tune(svm, train.x = as.matrix(x), train.y = y, kernel = "radial", scale = TRUE,
                        ranges = list(cost = c(1, 10, 100), gamma = c(0.5, 1, 2) / p, epsilon = c(0.05, 0.1)),
                        tunecontrol = tune.control(cross = 5))
      list(algo = algo, m = tn$best.model, tuned = tn$best.parameters)
    },
    "KNN" = {
      m <- caret::train(x, y, method = "knn", preProcess = c("center", "scale"),
                        tuneGrid = data.frame(k = c(3, 5, 7, 9)), trControl = INNER())
      list(algo = algo, m = m, tuned = m$bestTune)
    },
    "Random Forest" = {
      # mtry chosen by out-of-bag error, which uses only the training fold
      # (options(c45e.rf_tune = FALSE) reproduces the untuned default mtry = floor(p/3))
      p <- ncol(x); grid <- unique(pmax(1, c(1, floor(p / 3), floor(p / 2), p)))
      if (isFALSE(getOption("c45e.rf_tune", TRUE))) grid <- max(1, floor(p / 3))
      fits <- lapply(grid, function(mt) { set.seed(seed); randomForest(x = x, y = y, ntree = 500, mtry = mt) })
      best <- which.min(vapply(fits, function(f) tail(f$mse, 1), numeric(1)))
      list(algo = algo, m = fits[[best]], tuned = data.frame(mtry = grid[best]))
    },
    "XGBoost" = {
      d <- xgb.DMatrix(data = as.matrix(x), label = y)
      m <- xgb.train(params = list(objective = "reg:squarederror", eta = 0.05, max_depth = 3,
                                   subsample = 0.8, colsample_bytree = 0.8, min_child_weight = 2,
                                   nthread = 1),
                     data = d, nrounds = 300, verbose = 0)
      list(algo = algo, m = m, cols = colnames(x))
    },
    "ANN (MLP)" = {
      ym <- mean(y); ys <- sd(y)
      m <- caret::train(x, (y - ym) / ys, method = "nnet", preProcess = c("center", "scale"),
                        tuneGrid = expand.grid(size = c(3, 5, 8), decay = c(0.01, 0.1)),
                        trControl = INNER(), linout = TRUE, trace = FALSE, maxit = 1000)
      list(algo = algo, m = m, ym = ym, ys = ys, tuned = m$bestTune)
    },
    stop("Unknown algorithm: ", algo))
}

predict_learner <- function(fit, newx) {
  newx <- as.data.frame(newx)
  as.numeric(switch(fit$algo,
    "MLR" = predict(fit$m, newdata = newx),
    "SVR (RBF)" = predict(fit$m, as.matrix(newx)),
    "KNN" = predict(fit$m, newx),
    "Random Forest" = predict(fit$m, newx),
    "XGBoost" = predict(fit$m, xgb.DMatrix(as.matrix(newx[, fit$cols, drop = FALSE]))),
    "ANN (MLP)" = predict(fit$m, newx) * fit$ys + fit$ym))
}

# ------------------------------------------------------------------------------
# 4. Metrics and the corrected resampled t-test (Nadeau & Bengio, 2003)
# ------------------------------------------------------------------------------
reg_metrics <- function(y, p) {
  c(RMSE = sqrt(mean((y - p)^2)), MAE = mean(abs(y - p)),
    R2 = 1 - sum((y - p)^2) / sum((y - mean(y))^2), MAPE = 100 * mean(abs((y - p) / y)))
}

corrected_t_test <- function(d, n_train, n_test) {
  J <- length(d); m <- mean(d); v <- var(d)
  if (!is.finite(v) || v == 0) return(c(mean_diff = m, t = NA, p = NA))
  t <- m / sqrt((1 / J + n_test / n_train) * v)
  c(mean_diff = m, t = t, p = 2 * pt(-abs(t), df = J - 1))
}

# ------------------------------------------------------------------------------
# 5. Repeated k-fold ablation benchmark
# ------------------------------------------------------------------------------
run_ablation <- function(df, target = "Ra", k = 10, repeats = 5, cutoff = 0.90, top_k = 6,
                         algorithms = ALGORITHMS, seed = 42, progress = NULL, scenarios = names(SCENARIOS),
                         selection = c("nested", "global")) {
  # selection = "global" reproduces the common but optimistic practice of selecting
  # sound features on ALL trials before cross-validation (used only for Table S4)
  selection <- match.arg(selection)
  df <- complete_rows(df, target)
  sound_cols <- attr(df, "sound_cols")
  set.seed(seed)
  folds <- caret::createMultiFolds(df[[target]], k = k, times = repeats)   # training indices
  n <- nrow(df)
  fold_rows <- list(); pred_rows <- list(); sel_rows <- list(); tune_rows <- list()
  total <- length(folds) * length(scenarios) * length(algorithms); done <- 0
  sel_global <- if (selection == "global") select_sound_features(df, sound_cols, target, cutoff, top_k) else NULL

  for (fi in seq_along(folds)) {
    fname <- names(folds)[fi]
    tr <- folds[[fi]]; te <- setdiff(seq_len(n), tr)
    train <- df[tr, , drop = FALSE]; test <- df[te, , drop = FALSE]
    sel <- if (selection == "nested") select_sound_features(train, sound_cols, target, cutoff, top_k) else sel_global
    sel_rows[[fi]] <- data.frame(fold = fname, rank = seq_along(sel$selected), feature = sel$selected)
    for (sc in scenarios) {
      feats <- scenario_features(sc, sel$selected)
      for (a in algorithms) {
        fit <- fit_learner(a, train[, feats, drop = FALSE], train[[target]], seed = seed + fi)
        p <- predict_learner(fit, test[, feats, drop = FALSE])
        mt <- reg_metrics(test[[target]], p)
        fold_rows[[length(fold_rows) + 1]] <- data.frame(fold = fname, Scenario = sc, Algorithm = a,
                                                         n_predictors = length(feats), t(mt))
        pred_rows[[length(pred_rows) + 1]] <- data.frame(fold = fname, repeat_id = sub(".*\\.", "", fname),
                                                         experiment = test$experiment, Scenario = sc,
                                                         Algorithm = a, Actual = test[[target]], Predicted = p)
        if (!is.null(fit$tuned)) tune_rows[[length(tune_rows) + 1]] <-
          data.frame(fold = fname, Scenario = sc, Algorithm = a,
                     setting = paste(names(fit$tuned), unlist(fit$tuned), sep = "=", collapse = "; "))
        done <- done + 1
        if (is.function(progress)) progress(done / total, sprintf("%s | %s | %s", fname, sc, a))
      }
    }
  }
  fold_df <- do.call(rbind, fold_rows)
  pred_df <- do.call(rbind, pred_rows)
  sel_df  <- do.call(rbind, sel_rows)

  agg <- function(x) c(mean = mean(x), sd = sd(x))
  summ <- do.call(rbind, lapply(split(fold_df, list(fold_df$Scenario, fold_df$Algorithm), drop = TRUE), function(d) {
    data.frame(Scenario = d$Scenario[1], Modality = SCENARIOS[[d$Scenario[1]]], Algorithm = d$Algorithm[1],
               Target = target, Predictors = d$n_predictors[1],
               RMSE_mean = mean(d$RMSE), RMSE_sd = sd(d$RMSE), MAE_mean = mean(d$MAE), MAE_sd = sd(d$MAE),
               R2_mean = mean(d$R2), R2_sd = sd(d$R2), MAPE_mean = mean(d$MAPE), MAPE_sd = sd(d$MAPE))
  }))
  summ <- summ[order(summ$Scenario, match(summ$Algorithm, ALGORITHMS)), ]
  rownames(summ) <- NULL

  # Pooled out-of-fold predictions (one prediction per trial per repeat) -> averaged per trial
  oof <- aggregate(Predicted ~ experiment + Scenario + Algorithm + Actual, data = pred_df, FUN = mean)

  # Paired comparisons on fold-level RMSE (corrected resampled t-test)
  n_test <- n / k; n_train <- n - n_test
  pairs <- Filter(function(pr) all(pr %in% scenarios),
                  list(c("S3", "S1"), c("S2", "S1"), c("S3", "S2"), c("S4", "S2"), c("S4", "S3")))
  tests <- do.call(rbind, lapply(algorithms, function(a) do.call(rbind, lapply(pairs, function(pr) {
    A <- fold_df[fold_df$Algorithm == a & fold_df$Scenario == pr[1], ]
    B <- fold_df[fold_df$Algorithm == a & fold_df$Scenario == pr[2], ]
    B <- B[match(A$fold, B$fold), ]
    r <- corrected_t_test(A$RMSE - B$RMSE, n_train, n_test)
    data.frame(Algorithm = a, Comparison = paste(pr[1], "vs", pr[2]),
               mean_RMSE_difference = r[["mean_diff"]], t = r[["t"]], p_value = r[["p"]])
  }))))
  if (!is.null(tests)) tests$p_holm <- p.adjust(tests$p_value, method = "holm")

  sel_freq <- as.data.frame(table(sel_df$feature), stringsAsFactors = FALSE)
  names(sel_freq) <- c("feature", "times_selected")
  sel_freq$share_of_folds <- sel_freq$times_selected / length(folds)
  sel_freq <- sel_freq[order(-sel_freq$times_selected), ]

  list(target = target, settings = data.frame(target = target, k = k, repeats = repeats, cutoff = cutoff,
                                              top_k = top_k, seed = seed, n = n,
                                              n_sound_features = length(sound_cols)),
       summary = summ, folds = fold_df, predictions = pred_df, oof = oof, tests = tests,
       selection = sel_df, selection_frequency = sel_freq,
       tuning = if (length(tune_rows)) do.call(rbind, tune_rows) else NULL)
}

# ------------------------------------------------------------------------------
# 6. Final models on all trials (for explanation and the response surface only)
# ------------------------------------------------------------------------------
complete_rows <- function(df, target) {
  keep <- complete.cases(df[, c(PARAM_COLS, FORCE_COLS, target)])
  out <- df[keep, , drop = FALSE]
  for (a in c("sound_cols", "synthetic", "data_mode")) attr(out, a) <- attr(df, a)
  out
}

fit_final_model <- function(df, target, scenario, algorithm, cutoff = 0.90, top_k = 6, seed = 42) {
  df <- complete_rows(df, target)
  sel <- select_sound_features(df, attr(df, "sound_cols"), target, cutoff, top_k)
  feats <- scenario_features(scenario, sel$selected)
  fit <- fit_learner(algorithm, df[, feats, drop = FALSE], df[[target]], seed = seed)
  list(fit = fit, feats = feats, target = target, scenario = scenario, algorithm = algorithm,
       selected_sound = sel$selected)
}

explain_model <- function(final, df, obs_row = 1, B_perm = 50, B_shap = 25, seed = 42) {
  obs_exp <- df$experiment[obs_row]
  df <- complete_rows(df, final$target)
  obs_row <- match(obs_exp, df$experiment)
  if (is.na(obs_row)) stop(sprintf("Trial %s has missing values and cannot be explained.", obs_exp), call. = FALSE)
  X <- df[, final$feats, drop = FALSE]; y <- df[[final$target]]
  pf <- function(model, newdata) predict_learner(model, newdata)
  ex <- DALEX::explain(final$fit, data = X, y = y, predict_function = pf,
                       label = paste(final$scenario, final$algorithm), verbose = FALSE)
  set.seed(seed)
  vi <- DALEX::model_parts(ex, loss_function = DALEX::loss_root_mean_square, B = B_perm, type = "difference")
  vi_df <- as.data.frame(vi)
  vi_df <- vi_df[!vi_df$variable %in% c("_full_model_", "_baseline_"), ]
  glob <- aggregate(dropout_loss ~ variable, data = vi_df, FUN = mean)
  glob$sd <- aggregate(dropout_loss ~ variable, data = vi_df, FUN = sd)$dropout_loss
  names(glob) <- c("Feature", "RMSE_increase", "SD")
  glob <- glob[order(-glob$RMSE_increase), ]
  set.seed(seed)
  sh <- DALEX::predict_parts(ex, new_observation = X[obs_row, , drop = FALSE], type = "shap", B = B_shap)
  sh_df <- as.data.frame(sh)
  loc <- aggregate(contribution ~ variable_name, data = sh_df, FUN = mean)
  names(loc) <- c("Feature", "SHAP")
  loc$Value <- as.numeric(X[obs_row, loc$Feature])
  loc <- loc[order(abs(loc$SHAP)), ]
  list(global = glob, local = loc, baseline = mean(pf(final$fit, X)),
       prediction = pf(final$fit, X[obs_row, , drop = FALSE]), observed = y[obs_row],
       experiment = df$experiment[obs_row])
}

# ------------------------------------------------------------------------------
# 7. Figures (publication theme)
# ------------------------------------------------------------------------------
PAL_SC <- c(S1 = "#9aa4b1", S2 = "#2a78d6", S3 = "#eb6834", S4 = "#1baf7a")

theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
          axis.title = element_text(colour = "#1f1f1e"), axis.text = element_text(colour = "#3d3d3a"),
          strip.text = element_text(face = "bold"), legend.position = "top",
          plot.caption = element_text(colour = "#b3261e", face = "bold"))
}
demo_caption <- function(df) if (isTRUE(attr(df, "synthetic"))) labs(caption = "SYNTHETIC DEMO DATA - NOT FOR PUBLICATION") else NULL

plot_ablation <- function(res, df = NULL) {
  s <- res$summary; s$Algorithm <- factor(s$Algorithm, levels = ALGORITHMS)
  ggplot(s, aes(Algorithm, RMSE_mean, fill = Scenario)) +
    geom_col(position = position_dodge(0.82), width = 0.78) +
    geom_errorbar(aes(ymin = pmax(RMSE_mean - RMSE_sd, 0), ymax = RMSE_mean + RMSE_sd),
                  position = position_dodge(0.82), width = 0.25, colour = "#3d3d3a", linewidth = 0.4) +
    scale_fill_manual(values = PAL_SC, labels = SC_SHORT) +
    guides(fill = guide_legend(nrow = 2)) +
    labs(x = NULL, y = sprintf("Cross-validated RMSE for %s (%s), mean \u00b1 SD", res$target, MU), fill = NULL) +
    theme_pub() + theme(axis.text.x = element_text(angle = 20, hjust = 1)) + demo_caption(df)
}

plot_oof <- function(res, algorithm = "Random Forest", df = NULL) {
  o <- res$oof[res$oof$Algorithm == algorithm, ]
  o$Scenario <- factor(SC_SHORT[o$Scenario], levels = SC_SHORT)
  lim <- range(c(o$Actual, o$Predicted))
  ggplot(o, aes(Actual, Predicted)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#5b5b57") +
    geom_point(colour = "#2a78d6", size = 2, alpha = 0.85) +
    facet_wrap(~Scenario, ncol = 2) + coord_equal(xlim = lim, ylim = lim) +
    labs(x = sprintf("Measured %s (%s)", res$target, MU),
         y = sprintf("Out-of-fold predicted %s (%s)", res$target, MU)) +
    theme_pub() + demo_caption(df)
}

plot_importance <- function(xai, final, df = NULL) {
  g <- xai$global; g$Feature <- factor(g$Feature, levels = rev(g$Feature))
  ggplot(g, aes(RMSE_increase, Feature)) +
    geom_col(fill = "#2a78d6", width = 0.65) +
    geom_errorbarh(aes(xmin = RMSE_increase - SD, xmax = RMSE_increase + SD), height = 0.25, colour = "#3d3d3a") +
    labs(x = sprintf("Increase in RMSE after permutation (%s)", MU), y = NULL,
         subtitle = sprintf("%s, %s, target %s", final$scenario, final$algorithm, final$target)) +
    theme_pub() + theme(panel.grid.major.x = element_line(colour = "#e4e3df"), panel.grid.major.y = element_blank()) +
    demo_caption(df)
}

plot_shap <- function(xai, final, df = NULL) {
  l <- xai$local
  l$label <- sprintf("%s = %s", l$Feature, signif(l$Value, 4))
  l$label <- factor(l$label, levels = l$label)
  l$dir <- ifelse(l$SHAP >= 0, "raises prediction", "lowers prediction")
  ggplot(l, aes(SHAP, label, fill = dir)) +
    geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "#3d3d3a") +
    scale_fill_manual(values = c("raises prediction" = "#eb6834", "lowers prediction" = "#2a78d6")) +
    labs(x = sprintf("Shapley contribution to predicted %s (%s)", final$target, MU), y = NULL, fill = NULL,
         subtitle = sprintf("Trial %d: measured %.3f, predicted %.3f, mean prediction %.3f %s",
                            xai$experiment, xai$observed, xai$prediction, xai$baseline, MU)) +
    theme_pub() + theme(panel.grid.major.x = element_line(colour = "#e4e3df"), panel.grid.major.y = element_blank()) +
    demo_caption(df)
}

response_surface <- function(final_s1, ap, n = 60) {
  g <- expand.grid(f = seq(0.142, 0.285, length.out = n), v = seq(160, 248, length.out = n))
  g$ap <- ap
  g$pred <- predict_learner(final_s1$fit, g[, PARAM_COLS])
  g
}

plot_surface <- function(grid, final_s1, point = NULL, df = NULL) {
  p <- ggplot(grid, aes(f, v)) + geom_raster(aes(fill = pred), interpolate = TRUE) +
    geom_contour(aes(z = pred), colour = "white", alpha = 0.7, bins = 8) +
    scale_fill_gradient(low = "#cde2fb", high = "#104281") +
    labs(x = "Feed rate f (mm/rev)", y = "Cutting speed v (m/min)",
         fill = sprintf("%s (%s)", final_s1$target, MU),
         subtitle = sprintf("S1 %s model, ap = %.2f mm (design region only)", final_s1$algorithm, grid$ap[1])) +
    theme_pub() + theme(legend.position = "right") + demo_caption(df)
  if (!is.null(point)) p <- p + annotate("point", x = point[["f"]], y = point[["v"]], colour = "#eb6834", size = 4)
  p
}

save_figure <- function(plot, file, fmt = c("png", "tiff", "pdf"), width = 7.5, height = 5, dpi = 600) {
  fmt <- match.arg(fmt)
  switch(fmt,
    png  = ggsave(file, plot, device = "png", dpi = dpi, width = width, height = height, units = "in", bg = "white"),
    tiff = ggsave(file, plot, device = "tiff", dpi = dpi, width = width, height = height, units = "in",
                  compression = "lzw", bg = "white"),
    pdf  = ggsave(file, plot, device = cairo_pdf, width = width, height = height, units = "in"))
}

write_results_xlsx <- function(res, file, xai = NULL) {
  wb <- createWorkbook()
  add <- function(name, x) if (!is.null(x)) { addWorksheet(wb, name); writeData(wb, name, x) }
  add("Settings", res$settings)
  add("Summary_mean_SD", res$summary)
  add("Fold_metrics", res$folds)
  add("Paired_tests", res$tests)
  add("Selected_sound_freq", res$selection_frequency)
  add("Selected_per_fold", res$selection)
  add("OOF_predictions", res$oof)
  add("Tuned_hyperparams", res$tuning)
  if (!is.null(xai)) { add("XAI_global", xai$global); add("XAI_local_SHAP", xai$local) }
  add("sessionInfo", data.frame(info = capture.output(sessionInfo())))
  saveWorkbook(wb, file, overwrite = TRUE)
}
