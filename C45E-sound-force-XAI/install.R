pkgs <- c("shiny", "bslib", "DT", "ggplot2", "caret", "randomForest", "xgboost", "e1071",
          "nnet", "DALEX", "openxlsx")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing)) install.packages(missing)
invisible(lapply(pkgs, library, character.only = TRUE))
cat("All packages available.\n")
