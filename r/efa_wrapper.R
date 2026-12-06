#!/usr/bin/env Rscript
# efa_wrapper.R
# Usage: Rscript efa_wrapper.R <csv_path> <json_output_path> [max_factors] [n_factors]
# Reads a CSV of items (header row required), runs KMO, Bartlett's test,
# parallel analysis + EFA, and writes a JSON result to <json_output_path>.
# n_factors, when given, overrides the parallel-analysis suggestion.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  write(jsonlite::toJSON(list(error = "Expected 2 args: <csv_path> <json_output_path>"), auto_unbox = TRUE), stdout())
  quit(status = 1)
}

csv_path <- args[1]
json_path <- args[2]

# Optional: max factors override
max_factors <- 10
if (length(args) >= 3 && !is.na(suppressWarnings(as.integer(args[3]))) ) {
  max_factors <- as.integer(args[3])
}
user_factors <- NA_integer_
if (length(args) >= 4 && !is.na(suppressWarnings(as.integer(args[4]))) ) {
  user_factors <- as.integer(args[4])
}
# "all": the caller already chose the item columns; skip the metadata filter
# (it would drop an item named, say, IDE1).
use_all_columns <- length(args) >= 5 && identical(args[5], "all")

# Missing packages are an install problem, not something to fix mid-request
# (installing from CRAN here hung a request for minutes).
for (pkg in c("psych", "jsonlite", "magrittr")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    write(paste0('{"error": "R package not installed: ', pkg, '"}'), json_path)
    quit(status = 1)
  }
}

library(psych)
library(magrittr)
library(jsonlite)

cols_to_use <- NULL
# Try to detect exclusion columns commonly sent from web apps.
ignore_prefixes <- c("id", "timestamp", "name", "email", "created", "completed")

tryCatch({
  raw <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
}, error = function(e) {
  out <- list(error = paste("CSV read failed:", e$message))
  write(toJSON(out, auto_unbox = TRUE), json_path)
  quit(status = 1)
})

# Select numeric columns that look like items (exclude obvious metadata)
numeric_cols <- vapply(raw, function(x) is.numeric(x) || is.integer(x), logical(1))
candidate_names <- names(raw)[numeric_cols]
lower_names <- tolower(candidate_names)
keep <- !vapply(lower_names, function(n) {
  any(grepl(paste0("^", ignore_prefixes, collapse = "|"), n))
}, logical(1))
items <- if (use_all_columns) candidate_names else candidate_names[keep]
if (length(items) == 0) items <- names(raw)[numeric_cols]
if (length(items) == 0) {
  out <- list(error = "No numeric item columns found in CSV.")
  write(toJSON(out, auto_unbox = TRUE), json_path)
  quit(status = 1)
}

# Parallel Analysis using fa.parallel
n_items <- length(items)
max_factors <- min(max(n_items, 2), max_factors, na.rm = TRUE)
max_iter <- min(max(500000, nrow(raw)), 500000)
df_items <- raw[, items, drop = FALSE]

kmo_overall <- NA_real_
kmo_items <- NULL
bartlett <- NULL
tryCatch({
  k <- KMO(df_items)
  kmo_overall <- round(as.numeric(k$MSA), 4)
  kmo_items <- as.list(round(k$MSAi, 4))
}, error = function(e) NULL)
tryCatch({
  b <- cortest.bartlett(cor(df_items, use = "pairwise.complete.obs"), n = nrow(df_items))
  bartlett <- list(chisq = round(as.numeric(b$chisq), 4), df = as.integer(b$df), p = as.numeric(b$p.value))
}, error = function(e) NULL)

par_suggest <- NA_integer_
cov_method <- "cov"
tryCatch({
  pa <- fa.parallel(df_items, nfactors = max_factors, n.obs = nrow(df_items), fa = "fa", sim = FALSE)
  par_suggest <- as.integer(pa$nfact[1])
  if (!is.finite(par_suggest) || is.na(par_suggest) || par_suggest < 1) par_suggest <- 1L
  if (par_suggest > n_items) par_suggest <- as.integer(n_items)
}, error = function(e) {
  par_suggest <- NA_integer_
})

# EFA with oblimin rotation; if PCA-like stability needed, switch to "minres"/"ml"
efa_factors <- if (is.finite(par_suggest) && !is.na(par_suggest)) par_suggest else min(3L, n_items)
if (!is.na(user_factors)) efa_factors <- user_factors
efa_factors <- min(max(efa_factors, 1L), n_items)

efa_fit <- NULL
rotation_used <- "oblimin"
extraction_used <- "minres"
efa_fit <- tryCatch(
  fa(df_items, nfactors = efa_factors, rotate = "oblimin", fm = "minres", scores = "none"),
  error = function(e) NULL)
if (is.null(efa_fit)) {
  rotation_used <- "varimax"
  efa_fit <- tryCatch(
    fa(df_items, nfactors = efa_factors, rotate = "varimax", fm = "minres", scores = "none"),
    error = function(e) NULL)
}

# Fallback to PCA if FA fails
if (is.null(efa_fit)) {
  extraction_used <- "pca"
  efa_fit <- tryCatch(principal(df_items, nfactors = efa_factors, rotate = "varimax"), error = function(e) NULL)
}

if (is.null(efa_fit)) {
  out <- list(error = "EFA/PCA failed on this dataset.", items = items, par_suggest = ifelse(is.finite(par_suggest) && !is.na(par_suggest), par_suggest, NA_real_))
  write(toJSON(out, auto_unbox = TRUE), json_path)
  quit(status = 1)
}

# Extract loadings
loadings <- as.matrix(efa_fit$loadings)

rmse_val <- tryCatch({
  v <- efa_fit$RMSEP
  if (is.null(v) || !is.numeric(v)) NA_real_ else as.numeric(round(v, 4))
}, error = function(e) NA_real_)

# Map item -> factor assignments by highest absolute loading
item_assignments <- list()
for (item in items) {
  if (!(item %in% rownames(loadings))) {
    item_assignments[[item]] <- list(factor = NA_integer_, loading = NA_real_)
    next
  }
  vals <- loadings[item, , drop = TRUE]
  if (length(vals) == 1) {
    best <- vals[1]
    if (abs(best) < 0.3) load_sign <- "weak" else load_sign <- ifelse(best >= 0, "positive", "negative")
    item_assignments[[item]] <- list(factor = 1L, loading = as.numeric(round(best, 4)), sign = load_sign)
  } else {
    idx <- which.max(abs(vals))
    best <- vals[idx]
    if (abs(best) < 0.3) load_sign <- "weak" else load_sign <- ifelse(best >= 0, "positive", "negative")
    item_assignments[[item]] <- list(factor = as.integer(idx), loading = as.numeric(round(best, 4)), sign = load_sign)
  }
}

communalities <- tryCatch(as.list(round(efa_fit$communality, 4)), error = function(e) NULL)
variance_explained <- tryCatch({
  va <- efa_fit$Vaccounted
  prop <- as.numeric(va["Proportion Var", ])
  list(proportion = setNames(as.list(round(prop, 4)), colnames(va)),
       cumulative = round(sum(prop), 4))
}, error = function(e) NULL)
factor_correlations <- tryCatch({
  phi <- efa_fit$Phi
  if (is.null(phi)) NULL else lapply(seq_len(nrow(phi)), function(i) setNames(as.list(round(phi[i, ], 4)), colnames(loadings))) %>% setNames(colnames(loadings))
}, error = function(e) NULL)

result <- list(
  items = items,
  kmo = kmo_overall,
  kmo_items = kmo_items,
  bartlett = bartlett,
  rotation = rotation_used,
  extraction = extraction_used,
  communalities = communalities,
  variance_explained = variance_explained,
  factor_correlations = factor_correlations,
  n = as.integer(nrow(df_items)),
  par_suggest = ifelse(is.finite(par_suggest) && !is.na(par_suggest), as.integer(par_suggest), NA_integer_),
  efa_factors = as.integer(efa_factors),
  rmse = rmse_val,
  # Extra summary fields
  loadings = lapply(rownames(loadings), function(rn) {
    setNames(as.list(round(loadings[rn, ], 4)), colnames(loadings))
  }) %>% setNames(rownames(loadings)),
  item_assignments = item_assignments
)

write(toJSON(result, auto_unbox = TRUE, na = "null"), json_path)
quit(status = 0)
