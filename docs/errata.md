# Errata and known issues

Known problems with the templates, the configuration and the study's instrument. Each entry
will say what to do about it.

## 2026-11-20: missing MDE without a stated reason

**Problem.** Item 16.8 of the pre-registration says that when no minimum detectable effect
(MDE) is reported, the reason is stated. `analysis.py` stated a reason only when the mixed
model failed or gave no task ICC. When the power search itself found no MDE, the output had
`mde: null` and `mde_reason: null`. The usual cause is a reference rate near the bound in
the predicted direction: for H2 on completion (predicted increase) with a high baseline
completion rate, every increase that keeps the treated rate at or below 1 has power below
0.8 once group sizes are divided by the design effect. An empty reference group also left
both fields null.

**Fix.** `mde_search` now returns the reason with the missing value, and
`analyze_contrasts` records it:

- `no detectable increase below the ceiling: reference rate R, room 1 − R` (direction +1)
  or `no detectable decrease above the floor: reference rate R, room R` (direction −1);
- `empty group` when either group has no episodes;
- `no detectable difference up to 1.0: reference rate R` if the search ends without
  reaching a bound (only possible with extreme design effects).

Reasons for failed fits are unchanged. MDE values that were already computed are unchanged;
no estimate, p-value, CI or verdict changes.

**What to do.** Analyses run before this fix can be regenerated with the same inputs; the
outputs differ only in `mde_reason`.
