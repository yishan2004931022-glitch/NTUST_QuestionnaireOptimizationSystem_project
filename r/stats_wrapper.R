#!/usr/bin/env Rscript
# stats_wrapper.R -- the 對話助手's general survey statistics, in R.
# Usage: Rscript stats_wrapper.R <csv_path> <json_output_path> <spec_json_path>
#
# spec$analysis is one of:
#   reliability  {groups: {g1: [x1, x2, ...], ...}}
#   compare      {method, levels: [...]}            data columns y, g
#   association  {}                                 data columns a, b
#   correlation  {vars: [...], method}
#   regression   {predictors: [...], controls: [...]}  data column y
# Column names are already syntactic (the Python side maps them). The data
# preparation (construct mean scores, value labels, dummy coding, complete
# cases) happens in Python; every statistic below is computed here.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  write('{"error": "Expected 3 args: <csv_path> <json_output_path> <spec_json_path>"}', stdout())
  quit(status = 1)
}
json_path <- args[2]

for (pkg in c("jsonlite", "psych")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    write(paste0('{"error": "R package not installed: ', pkg, '"}'), json_path)
    quit(status = 1)
  }
}
suppressPackageStartupMessages(library(jsonlite))

fail <- function(msg) {
  write(toJSON(list(error = msg), auto_unbox = TRUE), json_path)
  quit(status = 1)
}

raw <- tryCatch(read.csv(args[1], check.names = FALSE, stringsAsFactors = FALSE),
                error = function(e) fail(paste("CSV read failed:", conditionMessage(e))))
spec <- tryCatch(fromJSON(args[3], simplifyVector = TRUE),
                 error = function(e) fail(paste("Spec read failed:", conditionMessage(e))))

hedges_g <- function(a, b) {
  n1 <- length(a); n2 <- length(b)
  sp <- sqrt(((n1 - 1) * var(a) + (n2 - 1) * var(b)) / (n1 + n2 - 2))
  d <- (mean(a) - mean(b)) / sp
  list(d = d, g = d * (1 - 3 / (4 * (n1 + n2) - 9)))
}

# ─── reliability ───────────────────────────────────────────────────────
do_reliability <- function() {
  out <- list()
  for (gname in names(spec$groups)) {
    items <- unlist(spec$groups[[gname]])
    x <- na.omit(raw[, items, drop = FALSE])
    a <- suppressWarnings(suppressMessages(psych::alpha(x, check.keys = FALSE, warnings = FALSE)))
    alpha <- a$total$raw_alpha
    ci <- psych::alpha.ci(alpha, n.obs = nrow(x), n.var = ncol(x), digits = 6)
    f1 <- tryCatch(suppressWarnings(psych::fa(x, nfactors = 1, fm = "minres")), error = function(e) NULL)
    omega <- NA_real_
    if (!is.null(f1)) {
      lam <- as.numeric(f1$loadings[, 1])
      if (mean(lam) < 0) lam <- -lam
      omega <- sum(lam)^2 / (sum(lam)^2 + sum(1 - lam^2))
    }
    item_stats <- lapply(items, function(it) list(
      item = it,
      corrected_item_total_r = unname(a$item.stats[it, "r.drop"]),
      alpha_if_deleted = if (ncol(x) > 2) unname(a$alpha.drop[it, "raw_alpha"]) else NA_real_))
    out[[gname]] <- list(n = nrow(x), alpha = alpha,
                         alpha_ci95 = c(unname(ci[["lower.ci"]]), unname(ci[["upper.ci"]])),
                         omega = omega, item_statistics = item_stats)
  }
  list(reliability = out)
}

# ─── compare groups ────────────────────────────────────────────────────
games_howell <- function(y, g, lv) {
  k <- length(lv); res <- list()
  for (i in 1:(k - 1)) for (j in (i + 1):k) {
    a <- y[g == lv[i]]; b <- y[g == lv[j]]
    va <- var(a) / length(a); vb <- var(b) / length(b)
    diff <- mean(a) - mean(b); se <- sqrt(va + vb)
    df <- (va + vb)^2 / (va^2 / (length(a) - 1) + vb^2 / (length(b) - 1))
    p <- ptukey(abs(diff / se) * sqrt(2), k, df, lower.tail = FALSE)
    res[[length(res) + 1]] <- list(a = lv[i], b = lv[j], diff = diff, se = se, t = diff / se, df = df,
                                   p_adjusted = p, hedges_g = hedges_g(a, b)$g)
  }
  res
}

tukey <- function(y, g, lv) {
  th <- TukeyHSD(aov(y ~ g))$g
  res <- list()
  for (i in 1:(length(lv) - 1)) for (j in (i + 1):length(lv)) {
    key <- paste0(lv[j], "-", lv[i])   # TukeyHSD reports later - earlier
    a <- y[g == lv[i]]; b <- y[g == lv[j]]
    res[[length(res) + 1]] <- list(a = lv[i], b = lv[j], diff = -unname(th[key, "diff"]),
                                   p_adjusted = unname(th[key, "p adj"]), hedges_g = hedges_g(a, b)$g)
  }
  res
}

do_compare <- function() {
  lv <- as.character(spec$levels)
  y <- as.numeric(raw$y)
  g <- factor(as.character(raw$g), levels = lv)
  method <- spec$method
  desc <- lapply(lv, function(l) {
    v <- y[g == l]
    list(code = l, n = length(v), mean = mean(v), sd = if (length(v) > 1) sd(v) else NA_real_)
  })
  # Levene's test, median-centred (Brown-Forsythe)
  dev <- abs(y - ave(y, g, FUN = median))
  lev <- anova(lm(dev ~ g))
  out <- list(method = method, groups = desc,
              assumptions = list(levene_W = lev[["F value"]][1], levene_p = lev[["Pr(>F)"]][1]))
  if (method %in% c("welch_t", "student_t")) {
    a <- y[g == lv[1]]; b <- y[g == lv[2]]
    tt <- t.test(a, b, var.equal = (method == "student_t"))
    es <- hedges_g(a, b)
    out <- c(out, list(t = unname(tt$statistic), df = unname(tt$parameter), p = tt$p.value,
                       mean_diff_ci95 = as.numeric(tt$conf.int), cohens_d = es$d, hedges_g = es$g))
  } else if (method == "mann_whitney") {
    a <- y[g == lv[1]]; b <- y[g == lv[2]]
    w <- suppressWarnings(wilcox.test(a, b, exact = FALSE, correct = TRUE))
    U <- unname(w$statistic)
    out <- c(out, list(U = U, p = w$p.value, rank_biserial_r = 2 * U / (length(a) * length(b)) - 1))
  } else if (method %in% c("welch_anova", "anova")) {
    ow <- oneway.test(y ~ g, var.equal = (method == "anova"))
    fit <- anova(lm(y ~ g))
    ss_b <- fit[["Sum Sq"]][1]; ss_w <- fit[["Sum Sq"]][2]; ms_w <- fit[["Mean Sq"]][2]
    k <- length(lv)
    out <- c(out, list(F = unname(ow$statistic), df1 = unname(ow$parameter[1]), df2 = unname(ow$parameter[2]),
                       p = ow$p.value, eta_sq = ss_b / (ss_b + ss_w),
                       omega_sq = (ss_b - (k - 1) * ms_w) / (ss_b + ss_w + ms_w),
                       post_hoc = list(method = if (method == "welch_anova") "Games-Howell" else "Tukey HSD",
                                       pairs = if (method == "welch_anova") games_howell(y, g, lv) else tukey(y, g, lv))))
  } else if (method == "kruskal") {
    kw <- kruskal.test(y ~ g)
    n <- length(y); H <- unname(kw$statistic)
    out <- c(out, list(H = H, df = unname(kw$parameter), p = kw$p.value, epsilon_sq = H * (n + 1) / (n^2 - 1)))
  } else {
    fail(paste("unknown method", method))
  }
  out
}

# ─── association (chi-square) ──────────────────────────────────────────
do_association <- function() {
  tab <- table(as.character(raw$a), as.character(raw$b))
  cs <- suppressWarnings(chisq.test(tab, correct = FALSE))
  n <- sum(tab)
  observed <- lapply(rownames(tab), function(r) as.list(setNames(as.integer(tab[r, ]), colnames(tab))))
  names(observed) <- rownames(tab)
  out <- list(n = n, observed = observed, chi2 = unname(cs$statistic), df = unname(cs$parameter), p = cs$p.value,
              cramers_v = sqrt(unname(cs$statistic) / (n * (min(dim(tab)) - 1))),
              expected_below_5_share = mean(cs$expected < 5))
  if (all(dim(tab) == 2)) {
    fe <- fisher.test(tab)
    out$fisher_exact <- list(odds_ratio = unname(fe$estimate), p = fe$p.value)
  }
  out
}

# ─── correlation ───────────────────────────────────────────────────────
do_correlation <- function() {
  vars <- as.character(spec$vars)
  method <- spec$method
  desc <- lapply(vars, function(v) {
    x <- raw[[v]]
    list(var = v, mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE), n = sum(!is.na(x)))
  })
  pairs <- list()
  for (i in 1:(length(vars) - 1)) for (j in (i + 1):length(vars)) {
    ok <- complete.cases(raw[[vars[i]]], raw[[vars[j]]])
    x <- raw[[vars[i]]][ok]; y <- raw[[vars[j]]][ok]
    ct <- suppressWarnings(cor.test(x, y, method = method, exact = FALSE))
    r <- unname(ct$estimate); n <- length(x)
    z <- atanh(r); se <- 1 / sqrt(n - 3)
    pairs[[length(pairs) + 1]] <- list(a = vars[i], b = vars[j], n = n, r = r, p = ct$p.value,
                                       ci95 = c(tanh(z - qnorm(0.975) * se), tanh(z + qnorm(0.975) * se)))
  }
  holm <- p.adjust(sapply(pairs, function(p) p$p), method = "holm")
  for (k in seq_along(pairs)) pairs[[k]]$p_holm <- holm[k]
  list(method = method, descriptives = desc, pairs = pairs)
}

# ─── regression ────────────────────────────────────────────────────────
do_regression <- function() {
  preds <- as.character(spec$predictors)
  ctrls <- if (is.null(spec$controls)) character(0) else as.character(spec$controls)
  terms <- c(ctrls, preds)
  d <- raw[, c("y", terms), drop = FALSE]
  fit <- lm(reformulate(terms, response = "y"), data = d)
  s <- summary(fit)
  ci <- confint(fit)
  vif <- setNames(rep(NA_real_, length(terms)), terms)
  if (length(terms) > 1) {
    for (t in terms) {
      r2 <- summary(lm(reformulate(setdiff(terms, t), response = t), data = d))$r.squared
      vif[[t]] <- 1 / (1 - r2)
    }
  }
  coefs <- lapply(terms, function(t) list(
    term = t, B = unname(coef(fit)[t]), SE = s$coefficients[t, "Std. Error"],
    beta = unname(coef(fit)[t] * sd(d[[t]]) / sd(d$y)),
    t = s$coefficients[t, "t value"], p = s$coefficients[t, "Pr(>|t|)"],
    ci95 = unname(ci[t, ]), vif = unname(vif[[t]])))
  e <- residuals(fit)
  fs <- s$fstatistic
  out <- list(n = nrow(d), coefficients = coefs, r2 = s$r.squared, adj_r2 = s$adj.r.squared,
              F = unname(fs["value"]), df1 = unname(fs["numdf"]), df2 = unname(fs["dendf"]),
              p = unname(pf(fs["value"], fs["numdf"], fs["dendf"], lower.tail = FALSE)),
              durbin_watson = sum(diff(e)^2) / sum(e^2),
              influential_cases = sum(cooks.distance(fit) > 4 / nrow(d)))
  if (length(ctrls) > 0) {
    base <- lm(reformulate(ctrls, response = "y"), data = d)
    cmp <- anova(base, fit)
    out$hierarchical <- list(step1_r2 = summary(base)$r.squared, delta_r2 = s$r.squared - summary(base)$r.squared,
                             F_change = cmp[["F"]][2], df1 = cmp[["Df"]][2], df2 = cmp[["Res.Df"]][2],
                             p = cmp[["Pr(>F)"]][2])
  }
  out
}

result <- tryCatch(switch(spec$analysis,
  reliability = do_reliability(),
  compare = do_compare(),
  association = do_association(),
  correlation = do_correlation(),
  regression = do_regression(),
  fail(paste("unknown analysis", spec$analysis))),
  error = function(e) fail(paste("R statistics failed:", conditionMessage(e))))
result$r_version <- paste(R.version$major, R.version$minor, sep = ".")
write(toJSON(result, auto_unbox = TRUE, na = "null", digits = NA), json_path)
quit(status = 0)
