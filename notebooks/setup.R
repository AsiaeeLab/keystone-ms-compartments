# Knit each notebook from its own directory, including when opened in RStudio.
Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
           NUMEXPR_NUM_THREADS = "1", PYTHONDONTWRITEBYTECODE = "1",
           RETICULATE_USE_MANAGED_VENV = "no")
knitr::opts_chunk$set(dev = "png", dpi = 130, fig.width = 7, fig.height = 3.5,
                      message = FALSE, warning = FALSE, error = FALSE, comment = "#>")
project_dir <- normalizePath("..")
resolve_dir <- function(key, default) {
  value <- Sys.getenv(paste0("MSC_", key), unset = Sys.getenv(key, unset = default))
  normalizePath(value, mustWork = FALSE)
}
DATA_DIR <- resolve_dir("DATA_DIR", file.path(project_dir, "data"))
RESULTS_DIR <- resolve_dir("RESULTS_DIR", file.path(project_dir, "results"))
FIG_DIR <- resolve_dir("FIG_DIR", file.path(project_dir, "figures"))
DERIVED_DIR <- file.path(RESULTS_DIR, "derived")
dir.create(DERIVED_DIR, showWarnings = FALSE, recursive = TRUE)
Sys.setenv(MSC_DATA_DIR = DATA_DIR, MSC_RESULTS_DIR = RESULTS_DIR, MSC_FIG_DIR = FIG_DIR,
           RETICULATE_PYTHON = Sys.getenv("RETICULATE_PYTHON", unset = Sys.which("python3")))
library(reticulate)
library(ggplot2)
py_run_string("import os, sys\nsys.dont_write_bytecode = True\nfrom pathlib import Path\nsys.path.insert(0, str(Path('../src').resolve()))\nDATA_DIR = Path(os.environ['MSC_DATA_DIR'])\nDERIVED_DIR = Path(os.environ['MSC_RESULTS_DIR']) / 'derived'\nFIG_DIR = Path(os.environ['MSC_FIG_DIR'])")
tbl <- function(x, digits = 5, caption = NULL) {
  knitr::kable(x, format = "html", digits = digits, row.names = FALSE, caption = caption)
}
read_tsv <- function(path) {
  read.delim(path, check.names = FALSE, stringsAsFactors = FALSE, na.strings = c("", "NA"))
}


figure_href <- function(name) {
  source <- file.path(FIG_DIR, name)
  stopifnot(file.exists(source))
  if (normalizePath(FIG_DIR) == normalizePath(file.path(project_dir, "figures"))) {
    return(paste0("../figures/", name))
  }
  bytes <- readBin(source, "raw", n=file.info(source)$size)
  paste0("data:application/pdf;base64,", gsub("[[:space:]]", "", jsonlite::base64_enc(bytes)))
}
