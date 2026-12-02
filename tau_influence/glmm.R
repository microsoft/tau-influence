# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Mixed-effects logistic regressions for tau_influence.analysis (preregistration section 6).
# Usage: Rscript glmm.R IN.json OUT.json
# IN: {key: [{y, x, task, seed}, ...]}. For each key fits
#   glmer(y ~ x + (1 | task) + (1 | seed), family = binomial)
# and writes {key: {status, beta, se, z, p, or, var_task, var_seed, icc_task, singular, warnings}}.
# A fit that errors is written with status "error" and its message; nothing is substituted.
suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
input <- fromJSON(args[[1]], simplifyDataFrame = TRUE)
out <- list()
for (key in names(input)) {
  d <- as.data.frame(input[[key]])
  d$task <- factor(d$task)
  d$seed <- factor(d$seed)
  warns <- character(0)
  fit <- tryCatch(
    withCallingHandlers(
      glmer(y ~ x + (1 | task) + (1 | seed), data = d, family = binomial,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
      warning = function(w) {
        warns <<- c(warns, conditionMessage(w))
        invokeRestart("muffleWarning")
      }),
    error = function(e) e)
  if (inherits(fit, "error")) {
    out[[key]] <- list(status = "error", reason = conditionMessage(fit))
    next
  }
  co <- summary(fit)$coefficients
  vc <- as.data.frame(VarCorr(fit))
  vt <- vc$vcov[vc$grp == "task"]
  vs <- vc$vcov[vc$grp == "seed"]
  conv <- fit@optinfo$conv$lme4$messages
  out[[key]] <- list(
    status = "ok",
    n = nrow(d),
    beta = unname(co["x", "Estimate"]),
    se = unname(co["x", "Std. Error"]),
    z = unname(co["x", "z value"]),
    p = unname(co["x", "Pr(>|z|)"]),
    or = exp(unname(co["x", "Estimate"])),
    var_task = vt,
    var_seed = vs,
    icc_task = vt / (vt + vs + pi^2 / 3),
    singular = isSingular(fit),
    warnings = c(warns, if (is.null(conv)) character(0) else conv)
  )
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), args[[2]],
           useBytes = TRUE)
