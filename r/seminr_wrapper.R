#!/usr/bin/env Rscript
# seminr_wrapper.R
# Usage: Rscript seminr_wrapper.R <csv_path> <json_output_path> <model_spec_json> <boot_iterations> [mediation_spec_json] [moderation_spec_json] [formative_constructs_json] [higher_order_spec_json]
# model_spec_json: { measurement: { ConstructName: [items...], ... }, structural: { Dep: [Indep...], ... } }
# mediation_spec_json (optional, default "[]"): [ { from: "X", through: ["M"], to: "Y" }, ... ] --
# one specific-indirect-effect test per entry, via seminr's own specific_effect_significance().
# moderation_spec_json (optional, default "[]"): [ { iv: "X", moderator: "Z", dv: "Y" }, ... ] --
# one interaction_term() test per entry. Unlike mediation, each of these re-estimates and
# re-bootstraps its own augmented model (the interaction term must exist at estimation time),
# so this is the most expensive of the seminr-backed features -- see interaction_term()'s docs.
# formative_constructs_json (optional, default "[]"): ["ConstructName", ...] -- constructs in
# this list are built with composite(..., weights = mode_B) (regression/formative weights)
# instead of the default mode_A (correlation/reflective weights). AVE/alpha don't apply to
# these; outer_weights + validity.vif_items (both always computed regardless of mode) are
# the formative-appropriate numbers instead.
# higher_order_spec_json (optional, default "{}"): { ConstructName: { dimensions: ["D1","D2",...],
# formative: true|false }, ... } -- builds a second-order construct from first-order constructs
# already present in model_spec_json$measurement, via seminr's higher_composite(..., method =
# two_stage) (Becker et al., 2012). formative:true uses mode_B (regression) weights on the
# first-order dimensions (a formative second-order construct, e.g. an index formed by distinct
# sub-dimensions); default/false uses mode_A (correlation) weights (a reflective second-order
# construct, e.g. a general factor reflected by correlated sub-dimensions). NOTE: seminr's
# higher_reflective() is documented as CBSEM-only, not PLS -- this system only ever calls
# estimate_pls(), so higher_composite() (which supports both modes via the two-stage method)
# is the only higher-order path used here, never higher_reflective().
#
# NOTE on API: this targets seminr >= 2.5.0. estimate_pls()/bootstrap_model() replaced the
# older pls()/pls_model()/boot() names, composite() takes a plain item vector (no items()
# wrapper), and paths() must be wrapped in relationships() to produce a valid structural
# model object -- calling paths() alone returns a flat character vector, not a matrix, and
# will make estimate_pls() fail with "incorrect number of dimensions".
#
# SRMR is intentionally NOT computed here: seminr has no built-in SRMR function, and no
# independently-validated formula was available at the time this was written. Do not add
# an ad-hoc SRMR calculation without cross-checking the result against SmartPLS or another
# reference implementation first -- a silently wrong fit statistic is worse than a missing one.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  write(jsonlite::toJSON(list(error = "Expected at least 3 args: csv_path, json_output_path, model_spec_json, [boot_iterations]"), auto_unbox = TRUE), stdout())
  quit(status = 1)
}

csv_path <- args[1]
json_path <- args[2]
model_spec_json <- args[3]
boot_iterations <- if (length(args) >= 4) as.integer(args[4]) else 200L
# Optional 5th arg: JSON list of mediation requests, e.g.
# '[{"from":"TE","through":["ATT"],"to":"BI"}]'. Default "[]" keeps every
# pre-existing 4-arg caller working unchanged.
mediation_spec_json <- if (length(args) >= 5) args[5] else "[]"
moderation_spec_json <- if (length(args) >= 6) args[6] else "[]"
formative_constructs_json <- if (length(args) >= 7) args[7] else "[]"
higher_order_spec_json <- if (length(args) >= 8) args[8] else "{}"

suppressPackageStartupMessages({
  if (!requireNamespace("seminr", quietly = TRUE)) install.packages("seminr", repos = "https://cloud.r-project.org")
  if (!requireNamespace("jsonlite", quietly = TRUE)) install.packages("jsonlite", repos = "https://cloud.r-project.org")
})

library(seminr)
library(jsonlite)

matrix_to_nested_list <- function(m) {
  # Square validity/effect-size matrices (htmt, fSquare) -> {row: {col: value}}, dropping NA/"." cells.
  if (is.null(m)) return(list())
  out <- list()
  rn <- rownames(m)
  cn <- colnames(m)
  for (i in seq_along(rn)) {
    row_out <- list()
    for (j in seq_along(cn)) {
      v <- suppressWarnings(as.numeric(m[i, j]))
      if (!is.na(v)) row_out[[cn[j]]] <- round(v, 4)
    }
    if (length(row_out) > 0) out[[rn[i]]] <- row_out
  }
  out
}

out <- list(
  measurement_loadings = list(),
  reliability = list(),
  validity = list(htmt = list(), vif_items = list()),
  f_squared = list(),
  paths = list(),
  r_squared = list(),
  vif = list(),
  weights = list(),
  predictive = list(),
  composite_scores = list(),
  mediation = list(),
  moderation = list(),
  higher_order_constructs = list(),
  error = NULL
)

tryCatch({
  data <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)

  spec <- fromJSON(model_spec_json, simplifyVector = FALSE)
  if (!is.list(spec) || is.null(spec$measurement) || is.null(spec$structural)) {
    stop("model_spec_json must have 'measurement' and 'structural' lists")
  }
  formative_constructs <- unlist(fromJSON(formative_constructs_json, simplifyVector = FALSE))
  higher_order_spec <- fromJSON(higher_order_spec_json, simplifyVector = FALSE)

  # Build measurement model. A construct named in formative_constructs uses
  # regression (mode_B) weights -- its items are treated as causes of the
  # construct, not effects of it -- everything else keeps the default
  # correlation (mode_A) weights, so this is fully backward compatible with
  # every pre-existing caller that never passes this argument.
  construct_names <- names(spec$measurement)
  construct_list <- list()
  for (nm in construct_names) {
    items_vec <- unlist(spec$measurement[[nm]])
    if (length(items_vec) == 0 || any(is.na(items_vec))) stop(sprintf("Empty items for construct %s", nm))
    if (nm %in% formative_constructs) {
      construct_list[[nm]] <- composite(nm, items_vec, weights = mode_B)
    } else {
      construct_list[[nm]] <- composite(nm, items_vec)
    }
  }

  # Second-order (higher-order) constructs: built from first-order constructs
  # already declared above, via seminr's own higher_composite(..., method =
  # two_stage) (Becker et al., 2012). higher_reflective() exists in seminr
  # too but its own docs say it's CBSEM-only, not PLS -- this file only ever
  # calls estimate_pls(), so higher_composite() (which supports both
  # reflective/mode_A and formative/mode_B weighting of the dimensions via
  # the two-stage method) is the only higher-order path used here.
  # do.call(constructs, ...) does not require dimension constructs to appear
  # before the higher-order construct that references them in construct_list
  # -- order was verified not to matter.
  for (nm in names(higher_order_spec)) {
    entry <- higher_order_spec[[nm]]
    dims <- unlist(entry$dimensions)
    if (length(dims) < 2) stop(sprintf("Higher-order construct %s needs at least 2 dimensions", nm))
    missing_dims <- setdiff(dims, construct_names)
    if (length(missing_dims) > 0) {
      stop(sprintf("Higher-order construct %s references undeclared dimension(s): %s", nm, paste(missing_dims, collapse = ", ")))
    }
    is_formative <- isTRUE(entry$formative)
    if (is_formative) {
      construct_list[[nm]] <- higher_composite(nm, dims, method = two_stage, weights = mode_B)
    } else {
      construct_list[[nm]] <- higher_composite(nm, dims, method = two_stage)
    }
  }

  measurement_model <- do.call(constructs, construct_list)

  # Echo back which constructs are second-order and their dimensions, so the
  # caller (and ultimately the LLM) knows to read that construct's
  # reliability/weights as describing the RELATIONSHIP BETWEEN DIMENSIONS,
  # not between raw survey items -- a different thing than every other
  # construct in the same output.
  for (nm in names(higher_order_spec)) {
    out$higher_order_constructs[[nm]] <- list(
      dimensions = as.list(unlist(higher_order_spec[[nm]]$dimensions)),
      formative = isTRUE(higher_order_spec[[nm]]$formative)
    )
  }

  # Build structural paths: relationships() wraps one or more paths(from=, to=) calls.
  path_calls <- list()
  for (dep in names(spec$structural)) {
    indeps <- unlist(spec$structural[[dep]])
    if (length(indeps) == 0) next
    path_calls[[length(path_calls) + 1]] <- paths(from = indeps, to = dep)
  }
  if (length(path_calls) == 0) stop("structural model has no paths")
  structural_model <- do.call(relationships, path_calls)

  results <- estimate_pls(data = data, measurement_model = measurement_model, structural_model = structural_model)
  boot_results <- bootstrap_model(results, nboot = boot_iterations, seed = 123)
  s <- summary(results)
  boot_s <- summary(boot_results)

  # Real PLS-weighted composite scores (one value per respondent per
  # construct) -- these are the actual iterative-algorithm outer weights,
  # not an approximation. Used by /analyze/composite when a structural
  # model is supplied.
  cs <- results$construct_scores
  if (!is.null(cs)) {
    for (nm in colnames(cs)) {
      out$composite_scores[[nm]] <- round(as.numeric(cs[, nm]), 4)
    }
  }

  # Loadings
  loadings_df <- s$loadings
  out$measurement_loadings <- split(round(as.numeric(loadings_df), 4), rownames(loadings_df))

  # Reliability
  rel_df <- s$reliability
  for (i in seq_len(nrow(rel_df))) {
    rn <- rownames(rel_df)[i]
    out$reliability[[rn]] <- list(
      cronbach_alpha = round(as.numeric(rel_df[i, "alpha"]), 4),
      rho_a = round(as.numeric(rel_df[i, "rhoA"]), 4),
      composite_reliability = round(as.numeric(rel_df[i, "rhoC"]), 4),
      ave = round(as.numeric(rel_df[i, "AVE"]), 4)
    )
  }

  # HTMT (discriminant validity) -- s$validity$htmt is a lower-triangular matrix
  out$validity$htmt <- matrix_to_nested_list(s$validity$htmt)

  # Indicator-level VIF (s$validity$vif_items is a named list of named
  # vectors, one per construct, keyed by that construct's own item names --
  # this is always computed by summary() for every construct regardless of
  # mode, but is the formative-specific collinearity check: high VIF among a
  # formative construct's own indicators distorts its outer weight estimates,
  # a concern that doesn't apply the same way to reflective indicators).
  if (!is.null(s$validity$vif_items)) {
    for (construct_name in names(s$validity$vif_items)) {
      vif_vec <- s$validity$vif_items[[construct_name]]
      out$validity$vif_items[[construct_name]] <- as.list(round(as.numeric(vif_vec), 4))
      names(out$validity$vif_items[[construct_name]]) <- names(vif_vec)
    }
  }

  # Outer weights + bootstrap significance -- the formative-construct
  # equivalent of loadings for reflective constructs. Same column shape as
  # bootstrapped_paths, reused with the same parsing.
  weight_df <- boot_s$bootstrapped_weights
  if (!is.null(weight_df)) {
    for (i in seq_len(nrow(weight_df))) {
      rn <- trimws(rownames(weight_df)[i])  # e.g. "FI1  ->  F"
      p_value <- as.numeric(weight_df[i, "Bootstrap P Val"])
      out$weights[[rn]] <- list(
        weight = round(as.numeric(weight_df[i, "Original Est."]), 4),
        boot_mean = round(as.numeric(weight_df[i, "Bootstrap Mean"]), 4),
        std_err = round(as.numeric(weight_df[i, "Bootstrap SD"]), 4),
        t_stat = round(as.numeric(weight_df[i, "T Stat."]), 4),
        ci_2_5 = round(as.numeric(weight_df[i, "2.5% CI"]), 4),
        ci_97_5 = round(as.numeric(weight_df[i, "97.5% CI"]), 4),
        p_value = round(p_value, 6),
        significant = !is.na(p_value) && p_value < 0.05
      )
    }
  }

  # f-squared effect sizes -- rows = predictor, cols = outcome
  out$f_squared <- matrix_to_nested_list(s$fSquare)

  # Bootstrapped path coefficients + significance
  path_df <- boot_s$bootstrapped_paths
  for (i in seq_len(nrow(path_df))) {
    rn <- rownames(path_df)[i]  # e.g. "TRU  -> BI"
    out$paths[[trimws(rn)]] <- list(
      beta = round(as.numeric(path_df[i, "Original Est."]), 4),
      boot_mean = round(as.numeric(path_df[i, "Bootstrap Mean"]), 4),
      std_err = round(as.numeric(path_df[i, "Bootstrap SD"]), 4),
      t_stat = round(as.numeric(path_df[i, "T Stat."]), 4),
      ci_2_5 = round(as.numeric(path_df[i, "2.5% CI"]), 4),
      ci_97_5 = round(as.numeric(path_df[i, "97.5% CI"]), 4),
      p_value = round(as.numeric(path_df[i, "Bootstrap P Val"]), 6)
    )
  }

  # R-squared -- s$paths has "R^2"/"AdjR^2" rows, one column per dependent construct
  if (!is.null(s$paths) && "R^2" %in% rownames(s$paths)) {
    r2_row <- s$paths["R^2", , drop = FALSE]
    adj_row <- if ("AdjR^2" %in% rownames(s$paths)) s$paths["AdjR^2", , drop = FALSE] else NULL
    for (nm in colnames(r2_row)) {
      v <- suppressWarnings(as.numeric(r2_row[1, nm]))
      if (!is.na(v)) {
        entry <- list(r_squared = round(v, 4))
        if (!is.null(adj_row)) {
          av <- suppressWarnings(as.numeric(adj_row[1, nm]))
          if (!is.na(av)) entry$adj_r_squared <- round(av, 4)
        }
        out$r_squared[[nm]] <- entry
      }
    }
  }
  if (!is.null(s$vif_antecedents)) {
    for (dep in names(s$vif_antecedents)) {
      vif_vec <- s$vif_antecedents[[dep]]
      out$vif[[dep]] <- as.list(round(as.numeric(vif_vec), 4))
      names(out$vif[[dep]]) <- names(vif_vec)
    }
  }

  # Mediation: specific_effect_significance() operates on the already-
  # bootstrapped model (no re-estimation), so this piggybacks on the same
  # boot_results computed above rather than needing its own subprocess call.
  # Each request is independently tryCatch'd -- a typo'd construct name in
  # one mediation request must not blow up every other result in this
  # response.
  mediation_requests <- fromJSON(mediation_spec_json, simplifyVector = FALSE)
  for (req in mediation_requests) {
    from_construct <- req$from
    through_constructs <- unlist(req$through)
    to_construct <- req$to
    path_key <- paste(c(from_construct, through_constructs, to_construct), collapse = "->")
    med_result <- tryCatch({
      eff <- specific_effect_significance(boot_results, from = from_construct, through = through_constructs, to = to_construct, alpha = 0.05)
      row <- eff[1, ]
      beta <- as.numeric(row["Original Est."])
      p_value <- as.numeric(row["Bootstrap P Val"])
      list(
        beta = round(beta, 4),
        boot_mean = round(as.numeric(row["Bootstrap Mean"]), 4),
        std_err = round(as.numeric(row["Bootstrap SD"]), 4),
        t_stat = round(as.numeric(row["T Stat."]), 4),
        ci_2_5 = round(as.numeric(row["2.5% CI"]), 4),
        ci_97_5 = round(as.numeric(row["97.5% CI"]), 4),
        p_value = round(p_value, 6),
        significant = !is.na(p_value) && p_value < 0.05,
        error = NULL
      )
    }, error = function(e) {
      list(error = paste("mediation path", path_key, "failed:", e$message))
    })
    out$mediation[[path_key]] <- med_result
  }

  # Moderation: the interaction term must be part of the measurement model
  # AT ESTIMATION TIME (unlike mediation, which only post-processes the
  # already-bootstrapped model), so each request re-estimates and
  # re-bootstraps its own augmented model. Verified by hand before wiring
  # this in: a synthetic X, Z, Y with a known interaction coefficient (0.4)
  # in the data-generating process recovered a significant interaction_term()
  # path (0.464, p<0.001) of the same sign and comparable magnitude.
  moderation_requests <- fromJSON(moderation_spec_json, simplifyVector = FALSE)
  for (req in moderation_requests) {
    iv <- req$iv
    moderator <- req$moderator
    dv <- req$dv
    interaction_name <- paste(iv, moderator, sep = "*")
    result_key <- paste0(interaction_name, "->", dv)
    mod_result <- tryCatch({
      mod_construct_list <- c(construct_list, list(interaction_term(iv = iv, moderator = moderator, method = product_indicator)))
      mod_measurement_model <- do.call(constructs, mod_construct_list)

      # dv's predictor list gains iv/moderator/interaction if not already
      # present -- best practice is to always include both main effects
      # alongside an interaction term, not just the interaction alone.
      mod_structural_spec <- spec$structural
      dv_indeps <- unique(c(unlist(mod_structural_spec[[dv]]), iv, moderator, interaction_name))
      mod_structural_spec[[dv]] <- as.list(dv_indeps)

      mod_path_calls <- list()
      for (dep in names(mod_structural_spec)) {
        indeps <- unlist(mod_structural_spec[[dep]])
        if (length(indeps) == 0) next
        mod_path_calls[[length(mod_path_calls) + 1]] <- paths(from = indeps, to = dep)
      }
      mod_structural_model <- do.call(relationships, mod_path_calls)

      mod_model <- estimate_pls(data = data, measurement_model = mod_measurement_model, structural_model = mod_structural_model)
      mod_boot <- bootstrap_model(mod_model, nboot = boot_iterations, seed = 123)
      mod_s <- summary(mod_boot)
      row_name <- paste(interaction_name, dv, sep = "  ->  ")
      row <- mod_s$bootstrapped_paths[row_name, ]
      p_value <- as.numeric(row["Bootstrap P Val"])
      list(
        beta = round(as.numeric(row["Original Est."]), 4),
        boot_mean = round(as.numeric(row["Bootstrap Mean"]), 4),
        std_err = round(as.numeric(row["Bootstrap SD"]), 4),
        t_stat = round(as.numeric(row["T Stat."]), 4),
        ci_2_5 = round(as.numeric(row["2.5% CI"]), 4),
        ci_97_5 = round(as.numeric(row["97.5% CI"]), 4),
        p_value = round(p_value, 6),
        significant = !is.na(p_value) && p_value < 0.05,
        error = NULL
      )
    }, error = function(e) {
      list(error = paste("moderation", result_key, "failed:", e$message))
    })
    out$moderation[[result_key]] <- mod_result
  }

  # Q2predict / PLSpredict, following Shmueli et al. (2019): 10-fold cross-
  # validation repeated 10 times (predictions averaged over the repetitions,
  # as SmartPLS does), with a fixed seed so the same data always gives the
  # same numbers -- a single unseeded run moved Q2predict between 0.466 and
  # 0.480 from one report to the next. Each indicator compares PLS with the
  # linear-model benchmark on RMSE, or on MAE when its prediction errors are
  # highly skewed (|skewness| > 1).
  set.seed(123)
  pred <- tryCatch(
    predict_pls(results, technique = predict_DA, noFolds = 10, reps = 10),
    error = function(e) NULL
  )
  if (!is.null(pred) && !is.null(pred$items)) {
    out$predictive_settings <- list(folds = 10, repetitions = 10, seed = 123, technique = "direct antecedent (DA)")
    # Only endogenous (dependent) constructs' indicators get out-of-sample
    # predictions -- exogenous constructs have nothing upstream to predict them.
    items <- colnames(pred$items$PLS_out_of_sample_residuals)
    for (it in items) {
      actual <- pred$items$item_actuals[, it]
      pls_resid <- pred$items$PLS_out_of_sample_residuals[, it]
      lm_resid <- pred$items$lm_out_of_sample_residuals[, it]
      sse <- sum(pls_resid^2, na.rm = TRUE)
      sso <- sum((actual - mean(actual, na.rm = TRUE))^2, na.rm = TRUE)
      q2predict <- if (sso > 0) 1 - sse / sso else NA_real_
      rmse_pls <- sqrt(mean(pls_resid^2, na.rm = TRUE))
      rmse_lm <- sqrt(mean(lm_resid^2, na.rm = TRUE))
      mae_pls <- mean(abs(pls_resid), na.rm = TRUE)
      mae_lm <- mean(abs(lm_resid), na.rm = TRUE)
      r <- pls_resid[!is.na(pls_resid)] - mean(pls_resid, na.rm = TRUE)
      skew <- if (length(r) > 2 && sum(r^2) > 0) (mean(r^3)) / (mean(r^2)^1.5) else 0
      metric <- if (abs(skew) > 1) "MAE" else "RMSE"
      beats <- if (metric == "MAE") mae_pls < mae_lm else rmse_pls < rmse_lm
      out$predictive[[it]] <- list(
        q2predict = if (is.na(q2predict)) NULL else round(q2predict, 4),
        rmse_pls = round(rmse_pls, 4),
        rmse_lm_benchmark = round(rmse_lm, 4),
        mae_pls = round(mae_pls, 4),
        mae_lm_benchmark = round(mae_lm, 4),
        error_skewness = round(skew, 3),
        metric = metric,
        beats_lm_benchmark = beats
      )
    }
  }

}, error = function(e) {
  out$error <<- paste("seminr failed:", e$message)
})

write(toJSON(out, auto_unbox = TRUE, na = "null"), json_path)
quit(status = ifelse(is.null(out$error), 0L, 1L))
