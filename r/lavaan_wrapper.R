#!/usr/bin/env Rscript
# lavaan_wrapper.R
# Usage: Rscript lavaan_wrapper.R <csv_path> <json_output_path> <spec_json_path>
# spec: {"measurement": {"f1": ["x1","x2",...], ...},
#        "structural": {"f2": ["f1"], ...} (optional; empty = CFA),
#        "estimator": "MLR" | "ML" | "WLSMV"}
# Names must already be syntactic (the Python side maps them to x1.., f1..).
# Writes fit measures, standardized estimates, R², modification indices and
# warnings (non-convergence, Heywood cases) as JSON.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  write(jsonlite::toJSON(list(error = "Expected 3 args: <csv_path> <json_output_path> <spec_json_path>"), auto_unbox = TRUE), stdout())
  quit(status = 1)
}
csv_path <- args[1]
json_path <- args[2]
spec_path <- args[3]

suppressPackageStartupMessages({
  library(jsonlite)
  library(lavaan)
})

fail <- function(msg) {
  write(toJSON(list(error = msg), auto_unbox = TRUE), json_path)
  quit(status = 1)
}

raw <- tryCatch(read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE),
                error = function(e) fail(paste("CSV read failed:", e$message)))
spec <- tryCatch(fromJSON(spec_path, simplifyVector = FALSE),
                 error = function(e) fail(paste("Spec read failed:", e$message)))

estimator <- if (is.null(spec$estimator)) "MLR" else as.character(spec$estimator)
meas <- spec$measurement
struct <- spec$structural
if (is.null(struct)) struct <- list()

lines <- c()
for (f in names(meas)) {
  lines <- c(lines, paste0(f, " =~ ", paste(unlist(meas[[f]]), collapse = " + ")))
}
for (dv in names(struct)) {
  ivs <- unlist(struct[[dv]])
  if (length(ivs) > 0) lines <- c(lines, paste0(dv, " ~ ", paste(ivs, collapse = " + ")))
}
model <- paste(lines, collapse = "\n")
items <- unique(unlist(meas))

warnings_out <- c()
fit <- withCallingHandlers(
  tryCatch({
    if (estimator == "WLSMV") {
      sem(model, data = raw[, items, drop = FALSE], estimator = "WLSMV", ordered = items, std.lv = FALSE)
    } else {
      sem(model, data = raw[, items, drop = FALSE], estimator = estimator, missing = if (estimator == "MLR") "ml" else "listwise")
    }
  }, error = function(e) fail(paste("lavaan failed:", conditionMessage(e)))),
  warning = function(w) {
    warnings_out <<- c(warnings_out, conditionMessage(w))
    invokeRestart("muffleWarning")
  })

converged <- isTRUE(lavInspect(fit, "converged"))
if (!converged) fail("模型沒有收斂（lavaan did not converge）。")

wanted <- c("chisq", "df", "pvalue", "cfi", "tli", "rmsea", "rmsea.ci.lower", "rmsea.ci.upper", "srmr",
            "chisq.scaled", "pvalue.scaled", "cfi.robust", "tli.robust", "rmsea.robust",
            "rmsea.ci.lower.robust", "rmsea.ci.upper.robust", "aic", "bic")
fm <- tryCatch(fitMeasures(fit), error = function(e) NULL)
fit_measures <- list()
if (!is.null(fm)) {
  for (k in wanted) if (k %in% names(fm)) fit_measures[[k]] <- unname(round(as.numeric(fm[[k]]), 4))
}

std <- standardizedSolution(fit, se = TRUE, zstat = TRUE, pvalue = TRUE, ci = TRUE)
row_of <- function(r) list(lhs = r$lhs, op = r$op, rhs = r$rhs, std = round(r$est.std, 4),
                           se = round(r$se, 4), z = round(r$z, 4), p = r$pvalue,
                           ci_lower = round(r$ci.lower, 4), ci_upper = round(r$ci.upper, 4))
pick <- function(op) {
  sub <- std[std$op == op, , drop = FALSE]
  lapply(seq_len(nrow(sub)), function(i) row_of(sub[i, ]))
}
loadings <- pick("=~")
regressions <- pick("~")
cov_rows <- std[std$op == "~~" & std$lhs != std$rhs & std$lhs %in% names(meas) & std$rhs %in% names(meas), , drop = FALSE]
factor_cov <- lapply(seq_len(nrow(cov_rows)), function(i) row_of(cov_rows[i, ]))

# Heywood cases: negative residual variances or standardized loadings > 1
pe <- parameterEstimates(fit)
neg_var <- pe[pe$op == "~~" & pe$lhs == pe$rhs & pe$est < 0, "lhs"]
big_load <- std[std$op == "=~" & abs(std$est.std) > 1, "rhs"]

r2 <- tryCatch(as.list(round(lavInspect(fit, "rsquare"), 4)), error = function(e) list())

mi <- tryCatch({
  m <- modindices(fit, sort. = TRUE, maximum.number = 10)
  lapply(seq_len(nrow(m)), function(i) list(lhs = m$lhs[i], op = m$op[i], rhs = m$rhs[i],
                                            mi = round(m$mi[i], 3), sepc_all = round(m$sepc.all[i], 3)))
}, error = function(e) list())

result <- list(
  estimator = estimator,
  n = as.integer(lavInspect(fit, "nobs")),
  converged = converged,
  fit_measures = fit_measures,
  loadings = loadings,
  regressions = regressions,
  factor_covariances = factor_cov,
  r2 = r2,
  modification_indices = mi,
  heywood = list(negative_variances = as.list(unique(neg_var)), loadings_above_1 = as.list(unique(big_load))),
  lavaan_warnings = as.list(unique(warnings_out)),
  lavaan_version = as.character(packageVersion("lavaan")),
  model_syntax = model
)
write(toJSON(result, auto_unbox = TRUE, na = "null", digits = NA), json_path)
quit(status = 0)
