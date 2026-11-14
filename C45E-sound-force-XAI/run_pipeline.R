# ==============================================================================
# run_pipeline.R - Batch reproduction of every result reported in the paper
#
#   Rscript run_pipeline.R            # full run (k = 10, 5 repeats, both targets)
#   Rscript run_pipeline.R --quick    # 1 repeat, for a smoke test
#
# Requires the four Mendeley Data v2 CSV files in ./datasets/. The script stops
# if they are missing, so synthetic demo data can never end up in the results.
# Outputs go to ./results/ (tables as .xlsx/.csv, figures as 600 dpi PNG + PDF).
# ==============================================================================
source(file.path("R", "pipeline.R"))

args  <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
allow_demo <- "--demo" %in% args          # interface/CI test only
K_FOLDS <- 10; REPEATS <- if (quick) 1 else 5; CUTOFF <- 0.90; TOP_K <- 6; SEED <- 42
XAI_SCENARIOS <- c("S3", "S4"); XAI_ALGO <- "Random Forest"; XAI_TRIAL <- 15

df <- load_turning_data()
if (isTRUE(attr(df, "synthetic")) && !allow_demo)
  stop("Mendeley Data v2 CSV files not found in ./datasets/. Download them from doi:10.17632/y89s8vn8r4.2")
out <- if (isTRUE(attr(df, "synthetic"))) "results_DEMO_NOT_FOR_PUBLICATION" else "results"
dir.create(out, showWarnings = FALSE)
cat(attr(df, "data_mode"), "\n")
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
writeLines(c(sprintf("Run started: %s", format(Sys.time(), tz = "UTC", usetz = TRUE)),
             sprintf("R: %s | OS: %s | CPU cores: %s", R.version.string, utils::osVersion, parallel::detectCores()),
             sprintf("k = %d, repeats = %d, cutoff = %.2f, K = %d, seed = %d", K_FOLDS, REPEATS, CUTOFF, TOP_K, SEED)),
           file.path(out, "run_info.txt"))

# Descriptive statistics (Table 3 of the manuscript)
desc_vars <- c(PARAM_COLS, FORCE_COLS, "Ra", "Rz")
desc <- data.frame(variable = desc_vars,
                   mean = sapply(df[desc_vars], mean), sd = sapply(df[desc_vars], sd),
                   min = sapply(df[desc_vars], min), max = sapply(df[desc_vars], max))
cors <- round(cor(df[desc_vars]), 3)
write.csv(desc, file.path(out, "Table_descriptive_statistics.csv"), row.names = FALSE)
write.csv(cors, file.path(out, "Table_correlations_parameters_forces_roughness.csv"))

fmt_pm <- function(m, s, d = 3) sprintf(paste0("%.", d, "f \u00b1 %.", d, "f"), m, s)
TARGETS <- if (any(grepl("^--target=", args))) sub("^--target=", "", grep("^--target=", args, value = TRUE)) else c("Ra", "Rz")
for (target in if ("--skip-main" %in% args) character(0) else TARGETS) {
  t0 <- Sys.time()
  last <- -1
  res <- run_ablation(df, target, k = K_FOLDS, repeats = REPEATS, cutoff = CUTOFF, top_k = TOP_K, seed = SEED,
                      progress = function(v, d) { pct <- floor(v * 10) * 10
                        if (pct > last) { cat(sprintf("%s %d%% ", target, pct)); last <<- pct } })
  cat(sprintf("\n%s finished in %.1f min\n", target, as.numeric(difftime(Sys.time(), t0, units = "mins"))))

  # Manuscript-ready table: mean +/- SD across the k x repeats outer folds
  s <- res$summary
  tab <- data.frame(Scenario = s$Scenario, Algorithm = s$Algorithm, Predictors = s$Predictors,
                    RMSE = fmt_pm(s$RMSE_mean, s$RMSE_sd), MAE = fmt_pm(s$MAE_mean, s$MAE_sd),
                    R2 = fmt_pm(s$R2_mean, s$R2_sd), MAPE = fmt_pm(s$MAPE_mean, s$MAPE_sd, 2))
  write.csv(tab, file.path(out, sprintf("Table_benchmark_%s.csv", target)), row.names = FALSE)

  xai_list <- list()
  for (sc in XAI_SCENARIOS) {
    fin <- fit_final_model(df, target, sc, XAI_ALGO, CUTOFF, TOP_K, SEED)
    xai <- explain_model(fin, df, obs_row = match(XAI_TRIAL, df$experiment), seed = SEED)
    xai_list[[sc]] <- xai
    save_figure(plot_importance(xai, fin, df), file.path(out, sprintf("Fig_importance_%s_%s.png", sc, target)), "png")
    save_figure(plot_importance(xai, fin, df), file.path(out, sprintf("Fig_importance_%s_%s.pdf", sc, target)), "pdf")
    save_figure(plot_shap(xai, fin, df), file.path(out, sprintf("Fig_SHAP_trial%d_%s_%s.png", XAI_TRIAL, sc, target)), "png")
    save_figure(plot_shap(xai, fin, df), file.path(out, sprintf("Fig_SHAP_trial%d_%s_%s.pdf", XAI_TRIAL, sc, target)), "pdf")
  }
  write_results_xlsx(res, file.path(out, sprintf("Benchmark_%s.xlsx", target)), xai_list[["S4"]])
  save_figure(plot_ablation(res, df), file.path(out, sprintf("Fig_ablation_%s.png", target)), "png")
  save_figure(plot_ablation(res, df), file.path(out, sprintf("Fig_ablation_%s.pdf", target)), "pdf")
  for (a in c("Random Forest", "XGBoost")) {
    save_figure(plot_oof(res, a, df), file.path(out, sprintf("Fig_OOF_%s_%s.png", gsub(" ", "", a), target)), "png", 7, 7)
  }
  if (target %in% c("Ra", "Rz")) {
    s1 <- fit_final_model(df, target, "S1", "SVR (RBF)", seed = SEED)  # smooth learner; tree models give step surfaces
    save_figure(plot_surface(response_surface(s1, 1.90), s1, df = df), file.path(out, sprintf("Fig_surface_%s_ap1.90.png", target)), "png")
    save_figure(plot_surface(response_surface(s1, 1.90), s1, df = df), file.path(out, sprintf("Fig_surface_%s_ap1.90.pdf", target)), "pdf")
  }
}
# ---------------------------------------------------------------------------
# Supplementary analyses (Tables S2 and S3): add --sensitivity to the command
# ---------------------------------------------------------------------------
if ("--sensitivity" %in% args) {
  SENS_ALGOS <- c("SVR (RBF)", "Random Forest", "XGBoost", "ANN (MLP)")
  sens <- list()
  for (target in TARGETS) {
    # S2: without the five high-vibration trials (v = 248 m/min, ap = 3.00 mm)
    df_novib <- df[!(df$v == 248 & abs(df$ap - 3.00) < 1e-6), ]
    attr(df_novib, "sound_cols") <- attr(df, "sound_cols")
    r <- run_ablation(df_novib, target, K_FOLDS, REPEATS, CUTOFF, TOP_K, SENS_ALGOS, SEED)
    write.csv(cbind(analysis = "without v=248 & ap=3.00", r$summary), file.path(out, sprintf("Table_S2_no_vibration_%s.csv", target)), row.names = FALSE)
    write.csv(r$tests, file.path(out, sprintf("Table_S2_tests_%s.csv", target)), row.names = FALSE)
    # S3: sensitivity to K and to the correlation cut-off (sound scenarios only)
    for (kk in c(3, 6, 10)) for (cc in c(0.85, 0.90, 0.95)) {
      cat(sprintf("\nsensitivity %s K=%d cutoff=%.2f", target, kk, cc))
      r <- run_ablation(df, target, K_FOLDS, REPEATS, cc, kk, SENS_ALGOS, SEED, scenarios = c("S3", "S4"))
      sens[[length(sens) + 1]] <- cbind(target = target, K = kk, cutoff = cc,
                                        r$summary[, c("Scenario", "Algorithm", "RMSE_mean", "RMSE_sd", "R2_mean")])
    }
  }
  write.csv(do.call(rbind, sens), file.path(out, sprintf("Table_S3_sensitivity_K_cutoff_%s.csv", paste(TARGETS, collapse = "_"))), row.names = FALSE)
}
# ---------------------------------------------------------------------------
# Table S4: effect of the evaluation protocol (add --protocol to the command)
#   (a) sound features selected on all trials before CV (information leakage)
#   (b) random forest with the untuned default mtry = floor(p/3)
# ---------------------------------------------------------------------------
if ("--protocol" %in% args) {
  prot <- list()
  for (target in TARGETS) {
    cat(sprintf("\nprotocol %s: global selection", target))
    g <- run_ablation(df, target, K_FOLDS, REPEATS, CUTOFF, TOP_K, ALGORITHMS, SEED,
                      scenarios = c("S1", "S2", "S3", "S4"), selection = "global")
    prot[[length(prot) + 1]] <- cbind(target = target, protocol = "sound features selected on all trials (leaky)",
                                      g$summary[, c("Scenario", "Algorithm", "RMSE_mean", "RMSE_sd", "R2_mean")])
    write.csv(g$tests, file.path(out, sprintf("Table_S4_tests_leaky_%s.csv", target)), row.names = FALSE)
    cat(sprintf("\nprotocol %s: untuned random forest", target))
    op <- options(c45e.rf_tune = FALSE)
    u <- run_ablation(df, target, K_FOLDS, REPEATS, CUTOFF, TOP_K, "Random Forest", SEED)
    options(op)
    prot[[length(prot) + 1]] <- cbind(target = target, protocol = "random forest with default mtry = floor(p/3)",
                                      u$summary[, c("Scenario", "Algorithm", "RMSE_mean", "RMSE_sd", "R2_mean")])
    write.csv(u$tests, file.path(out, sprintf("Table_S4_tests_untunedRF_%s.csv", target)), row.names = FALSE)
  }
  write.csv(do.call(rbind, prot), file.path(out, sprintf("Table_S4_protocol_%s.csv", paste(TARGETS, collapse = "_"))), row.names = FALSE)
}
cat("\nAll outputs written to", normalizePath(out), "\n")
