# ==============================================================================
# app.R - Interactive R-Shiny decision-support panel
# Acoustic-force sensor fusion and explainable machine learning for surface
# roughness (Ra, Rz) prediction in longitudinal turning of C45E steel
#
# Run:  shiny::runApp()   (from the folder that contains app.R and R/pipeline.R)
# Data: place the four Mendeley Data v2 CSV files (doi:10.17632/y89s8vn8r4.2) in
#       ./datasets/ or upload them in Tab 1. Without them the app starts on
#       clearly labelled SYNTHETIC demo data that must not be reported.
# All computations are in R/pipeline.R; run_pipeline.R reproduces the paper.
# ==============================================================================

suppressPackageStartupMessages({
  library(shiny)
  library(bslib)
  library(DT)
})
source(file.path("R", "pipeline.R"), local = TRUE)

fmt_choices <- c("PNG (600 dpi)" = "png", "TIFF (600 dpi, LZW)" = "tiff", "PDF (vector)" = "pdf")
target_choices <- c("Arithmetic mean roughness Ra" = "Ra", "Maximum height of profile Rz" = "Rz")

ui <- page_navbar(
  title = "C45E turning: sound-force fusion and explainable ML",
  theme = bs_theme(version = 5, bootswatch = "flatly", primary = "#1B365D"),

  nav_panel("1. Data and sound features",
    layout_sidebar(
      sidebar = sidebar(width = 340,
        h5("Mendeley Data v2 files", class = "fw-bold"),
        helpText("doi:10.17632/y89s8vn8r4.2 - upload the four CSV files or put them in ./datasets/"),
        fileInput("file_cp", "cutting_parameters.csv", accept = ".csv"),
        fileInput("file_ff", "force_features.csv", accept = ".csv"),
        fileInput("file_sf", "sound_features.csv", accept = ".csv"),
        fileInput("file_sr", "surface_roughness_features.csv", accept = ".csv"),
        selectInput("target_var", "Target", choices = target_choices),
        sliderInput("corr_cutoff", "Collinearity cut-off |r|", min = 0.75, max = 0.99, value = 0.90, step = 0.01),
        sliderInput("top_k_sound", "Number of sound features K", min = 3, max = 15, value = 6, step = 1),
        helpText("The ranking shown here uses all trials and is descriptive only. In Tab 2 the same",
                 "selection is repeated inside every training fold, so test trials never influence it."),
        downloadButton("dl_merged_xlsx", "Merged dataset (.xlsx)", class = "btn-success w-100")
      ),
      card(card_header("Dataset status"), uiOutput("data_status_banner"), DTOutput("tbl_dataset_preview")),
      card(card_header("Sound feature ranking on all trials (descriptive)"), DTOutput("tbl_selected_features"))
    )
  ),

  nav_panel("2. Sensor ablation benchmark",
    layout_sidebar(
      sidebar = sidebar(width = 330,
        h5("Repeated k-fold cross-validation", class = "fw-bold"),
        numericInput("cv_folds", "Folds k", value = 10, min = 5, max = 10),
        numericInput("cv_repeats", "Repeats", value = 5, min = 1, max = 20),
        numericInput("seed", "Random seed", value = 42),
        checkboxGroupInput("algos", "Algorithms", choices = ALGORITHMS, selected = ALGORITHMS),
        actionButton("btn_run_ablation", "Run 4-scenario benchmark", class = "btn-primary w-100 fw-bold mb-2"),
        helpText("About 40 s per repeat for six algorithms on a laptop."),
        hr(),
        selectInput("export_fmt_abl", "Figure format", choices = fmt_choices),
        selectInput("scatter_algo", "Algorithm for measured-vs-predicted plot", choices = ALGORITHMS, selected = "Random Forest"),
        downloadButton("dl_ablation_plot", "RMSE comparison figure", class = "btn-primary w-100 mb-2"),
        downloadButton("dl_pred_scatter", "Measured vs predicted figure", class = "btn-primary w-100 mb-2"),
        downloadButton("dl_ablation_xlsx", "All benchmark tables (.xlsx)", class = "btn-success w-100")
      ),
      card(card_header(HTML("Cross-validated performance (mean &plusmn; SD over all outer folds)")), DTOutput("tbl_ablation_metrics")),
      layout_columns(col_widths = c(6, 6),
        card(card_header("RMSE by scenario and algorithm"), plotOutput("plot_ablation_bars", height = "420px")),
        card(card_header("Out-of-fold predictions"), plotOutput("plot_pred_scatter", height = "420px"))),
      card(card_header("Paired scenario comparisons (corrected resampled t-test, Holm-adjusted)"), DTOutput("tbl_tests"))
    )
  ),

  nav_panel("3. Explainable AI",
    layout_sidebar(
      sidebar = sidebar(width = 330,
        h5("Model to explain", class = "fw-bold"),
        selectInput("xai_scenario", "Scenario", choices = setNames(names(SCENARIOS), SCENARIOS), selected = "S4"),
        selectInput("xai_algo", "Algorithm", choices = ALGORITHMS, selected = "Random Forest"),
        numericInput("xai_obs_id", "Trial (experiment number) for local SHAP", value = 15, min = 1, max = 100),
        actionButton("btn_xai", "Compute explanations", class = "btn-primary w-100 fw-bold"),
        helpText("The model is refitted on all trials; explanations describe this model and are not a",
                 "measure of its predictive accuracy (see Tab 2)."),
        hr(),
        selectInput("export_fmt_xai", "Figure format", choices = fmt_choices),
        downloadButton("dl_xai_vip_plot", "Permutation importance figure", class = "btn-primary w-100 mb-2"),
        downloadButton("dl_xai_local_plot", "SHAP figure", class = "btn-primary w-100 mb-2"),
        downloadButton("dl_xai_xlsx", "XAI tables (.xlsx)", class = "btn-success w-100")
      ),
      layout_columns(col_widths = c(6, 6),
        card(card_header("Global: permutation importance (RMSE loss, 50 permutations)"), plotOutput("plot_xai_global", height = "460px")),
        card(card_header("Local: Shapley values for one trial"), plotOutput("plot_xai_local", height = "460px")))
    )
  ),

  nav_panel("4. Process planning surface",
    layout_sidebar(
      sidebar = sidebar(width = 330,
        h5("Cutting regime (design region only)", class = "fw-bold"),
        selectInput("sim_algo", "S1 model", choices = ALGORITHMS, selected = "SVR (RBF)"),
        sliderInput("sim_v", "Cutting speed v (m/min)", min = 160, max = 248, value = 189, step = 1),
        sliderInput("sim_ap", "Depth of cut ap (mm)", min = 0.80, max = 3.00, value = 1.90, step = 0.05),
        sliderInput("sim_f", "Feed f (mm/rev)", min = 0.142, max = 0.285, value = 0.214, step = 0.001),
        selectInput("export_fmt_surf", "Figure format", choices = fmt_choices),
        downloadButton("dl_contour", "Response surface figure", class = "btn-primary w-100 mt-2"),
        helpText("Planning uses the parameter-only model (S1) because sound and force features are",
                 "only available after cutting. Sensor-based estimates for recorded trials are shown",
                 "below as out-of-fold predictions from Tab 2.")
      ),
      card(card_header("Prediction for the selected regime"), uiOutput("ui_profilometer_cards")),
      layout_columns(col_widths = c(7, 5),
        card(card_header("Predicted roughness over feed and cutting speed"), plotOutput("plot_response_surface", height = "430px")),
        card(card_header("Recorded trial: measured vs out-of-fold predictions"),
             numericInput("lookup_trial", "Experiment number", value = 15, min = 1, max = 100),
             DTOutput("tbl_lookup")))
    )
  )
)

server <- function(input, output, session) {

  raw_data <- reactive({
    load_turning_data(
      cp_path = input$file_cp$datapath, ff_path = input$file_ff$datapath,
      sf_path = input$file_sf$datapath, sr_path = input$file_sr$datapath)
  })

  output$data_status_banner <- renderUI({
    df <- raw_data()
    cls <- if (isTRUE(attr(df, "synthetic"))) "alert alert-danger" else "alert alert-success"
    div(class = cls, strong(attr(df, "data_mode")), br(),
        HTML(sprintf("Mean Ra = %.3f &micro;m, mean Rz = %.3f &micro;m", mean(df$Ra), mean(df$Rz))))
  })

  output$tbl_dataset_preview <- renderDT({
    df <- raw_data()
    datatable(df[, head(names(df), 14)], options = list(pageLength = 6, scrollX = TRUE), rownames = FALSE) |>
      formatRound(columns = intersect(c("Ra", "Rz"), names(df)), digits = 3)
  })

  descriptive_sel <- reactive({
    df <- raw_data()
    sel <- select_sound_features(df, attr(df, "sound_cols"), input$target_var, input$corr_cutoff, input$top_k_sound)
    data.frame(Rank = seq_along(sel$relevance), Feature = names(sel$relevance),
               Abs_r_with_target = round(as.numeric(sel$relevance), 4),
               Status = ifelse(names(sel$relevance) %in% sel$selected, "Top-K", "Retained, not in top-K"))
  })
  output$tbl_selected_features <- renderDT(datatable(descriptive_sel(), options = list(pageLength = 10), rownames = FALSE))

  # ---- Tab 2 -----------------------------------------------------------------
  ablation_results <- eventReactive(input$btn_run_ablation, {
    validate(need(length(input$algos) > 0, "Select at least one algorithm."))
    withProgress(message = "Repeated cross-validation", value = 0, {
      run_ablation(raw_data(), target = input$target_var, k = input$cv_folds, repeats = input$cv_repeats,
                   cutoff = input$corr_cutoff, top_k = input$top_k_sound, algorithms = input$algos,
                   seed = input$seed, progress = function(v, d) setProgress(v, detail = d))
    })
  })

  output$tbl_ablation_metrics <- renderDT({
    s <- ablation_results()$summary
    datatable(s, options = list(pageLength = 12, scrollX = TRUE), rownames = FALSE) |>
      formatRound(grep("_(mean|sd)$", names(s), value = TRUE), digits = 4)
  })
  output$tbl_tests <- renderDT({
    datatable(ablation_results()$tests, options = list(pageLength = 10), rownames = FALSE) |>
      formatSignif(c("mean_RMSE_difference", "t", "p_value", "p_holm"), digits = 3)
  })
  build_ablation_plot <- reactive(plot_ablation(ablation_results(), raw_data()))
  build_pred_scatter  <- reactive(plot_oof(ablation_results(), input$scatter_algo, raw_data()))
  output$plot_ablation_bars <- renderPlot(build_ablation_plot())
  output$plot_pred_scatter  <- renderPlot(build_pred_scatter())

  # ---- Tab 3 -----------------------------------------------------------------
  xai_computed <- eventReactive(input$btn_xai, {
    df <- raw_data()
    obs <- match(input$xai_obs_id, df$experiment)
    validate(need(!is.na(obs), "Experiment number not found in the data."))
    withProgress(message = "Fitting model and computing explanations", value = 0.3, {
      fin <- fit_final_model(df, input$target_var, input$xai_scenario, input$xai_algo,
                             input$corr_cutoff, input$top_k_sound)
      list(final = fin, xai = explain_model(fin, df, obs_row = obs))
    })
  })
  build_xai_global_plot <- reactive({ x <- xai_computed(); plot_importance(x$xai, x$final, raw_data()) })
  build_xai_local_plot  <- reactive({ x <- xai_computed(); plot_shap(x$xai, x$final, raw_data()) })
  output$plot_xai_global <- renderPlot(build_xai_global_plot())
  output$plot_xai_local  <- renderPlot(build_xai_local_plot())

  # ---- Tab 4 -----------------------------------------------------------------
  s1_model <- reactive(fit_final_model(raw_data(), input$target_var, "S1", input$sim_algo))
  output$ui_profilometer_cards <- renderUI({
    m <- s1_model()
    nd <- data.frame(v = input$sim_v, ap = input$sim_ap, f = input$sim_f)
    pred <- predict_learner(m$fit, nd)
    kin <- if (input$target_var == "Ra") input$sim_f^2 / (32 * 0.8) * 1000 else input$sim_f^2 / (8 * 0.8) * 1000
    mrr <- input$sim_v * input$sim_ap * input$sim_f  # cm^3/min
    layout_columns(col_widths = c(4, 4, 4),
      value_box(title = sprintf("Predicted %s (S1 %s)", input$target_var, input$sim_algo),
                value = HTML(sprintf("%.3f &micro;m", pred)), theme = "primary"),
      value_box(title = HTML(sprintf("Kinematic %s (r<sub>&epsilon;</sub> = 0.8 mm)", input$target_var)),
                value = HTML(sprintf("%.3f &micro;m", kin)), theme = "secondary"),
      value_box(title = "Material removal rate", value = HTML(sprintf("%.1f cm&sup3;/min", mrr)), theme = "success"))
  })
  build_contour_plot <- reactive({
    m <- s1_model()
    plot_surface(response_surface(m, input$sim_ap), m, c(f = input$sim_f, v = input$sim_v), raw_data())
  })
  output$plot_response_surface <- renderPlot(build_contour_plot())
  output$tbl_lookup <- renderDT({
    res <- tryCatch(ablation_results(), error = function(e) NULL)
    validate(need(!is.null(res), "Run the benchmark in Tab 2 first."))
    o <- res$oof[res$oof$experiment == input$lookup_trial, c("Scenario", "Algorithm", "Actual", "Predicted")]
    datatable(o, options = list(pageLength = 24, dom = "t"), rownames = FALSE) |> formatRound(c("Actual", "Predicted"), 3)
  })

  # ---- Downloads -------------------------------------------------------------
  fig_handler <- function(stub, plot_r, fmt_input, w = 7.5, h = 5) downloadHandler(
    filename = function() sprintf("%s_%s.%s", stub, input$target_var, input[[fmt_input]]),
    content = function(file) save_figure(plot_r(), file, input[[fmt_input]], width = w, height = h))
  output$dl_ablation_plot  <- fig_handler("ablation_RMSE", build_ablation_plot, "export_fmt_abl")
  output$dl_pred_scatter   <- fig_handler("measured_vs_predicted", build_pred_scatter, "export_fmt_abl", 7, 7)
  output$dl_xai_vip_plot   <- fig_handler("permutation_importance", build_xai_global_plot, "export_fmt_xai")
  output$dl_xai_local_plot <- fig_handler("shap_local", build_xai_local_plot, "export_fmt_xai")
  output$dl_contour        <- fig_handler("response_surface", build_contour_plot, "export_fmt_surf")

  output$dl_merged_xlsx <- downloadHandler(
    filename = function() "C45E_merged_dataset.xlsx",
    content = function(file) {
      wb <- createWorkbook()
      addWorksheet(wb, "Merged_dataset"); writeData(wb, "Merged_dataset", raw_data())
      addWorksheet(wb, "Sound_ranking_all"); writeData(wb, "Sound_ranking_all", descriptive_sel())
      saveWorkbook(wb, file, overwrite = TRUE)
    })
  output$dl_ablation_xlsx <- downloadHandler(
    filename = function() sprintf("C45E_ablation_%s.xlsx", input$target_var),
    content = function(file) write_results_xlsx(ablation_results(), file))
  output$dl_xai_xlsx <- downloadHandler(
    filename = function() sprintf("C45E_XAI_%s_%s.xlsx", input$xai_scenario, input$target_var),
    content = function(file) {
      x <- xai_computed(); wb <- createWorkbook()
      addWorksheet(wb, "Global_importance"); writeData(wb, "Global_importance", x$xai$global)
      addWorksheet(wb, "Local_SHAP"); writeData(wb, "Local_SHAP", x$xai$local)
      addWorksheet(wb, "Model"); writeData(wb, "Model", data.frame(
        scenario = x$final$scenario, algorithm = x$final$algorithm, target = x$final$target,
        features = paste(x$final$feats, collapse = ", ")))
      saveWorkbook(wb, file, overwrite = TRUE)
    })
}

shinyApp(ui = ui, server = server)
