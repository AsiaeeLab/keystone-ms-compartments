Sys.setenv(PYTHONDONTWRITEBYTECODE = "1", OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1", NUMEXPR_NUM_THREADS = "1")
files <- commandArgs(TRUE)
if (!length(files)) {
  files <- unlist(lapply(c(1:5, 0), function(i) {
    x <- Sys.glob(sprintf("notebooks/%02d_*.Rmd", i))
    stopifnot(length(x) == 1)
    x
  }))
}
for (file in files) {
  if (length(files) > 1L) {
    status <- system2(file.path(R.home("bin"), "Rscript"),
                      c("--no-save", "--no-restore", "scripts/render.R", shQuote(file)))
    stopifnot(status == 0L)
  } else {
    cat("Rendering", basename(file), "\n")
    rmarkdown::render(file, envir = new.env(), intermediates_dir = tempdir(), quiet = TRUE)
  }
}

