# Review of the elastic-net skill applied by an AI agent

**Protocol.** A fresh Claude subagent received only three things: `skill/SKILL.md`, the path to the
processed event table, and a one-line task. The task was to predict `rev_30` and a top-quartile
"big reversal" flag for `5m_only` events in the pre-TWAP regime. It was told only that
`fwd_*`/`rev_*` columns are measured after t. We compared its output (`skill_run/v1/`) with our own
§4 analysis (`src/supervised.py`), revised the skill, and reran it once with the identical task
(`skill_run/v2/`). The v1 skill is preserved as `skill_run/SKILL_v1.md`.

## Run 1 (skill v1): what it got right

| Check | Result |
|---|---|
| Leakage: drop post-t columns | Correct. Dropped every `fwd_*`/`rev_*` column, including `rev_30_flow`, which is easy to miss. Kept only pre-t columns. |
| Time-aware CV | Correct. Held out the last 18 days as the test set. Used forward-chaining `TimeSeriesSplit(5, gap=1)` over **day blocks**, the same as our design. |
| Threshold inside folds | Correct. A wrapper estimator recomputes the 75th-percentile cut-off on each training fold, and validation labels use that cut-off. |
| Preprocessing in the pipeline | Correct. Winsorising (0.5/99.5%) and scaling are fitted per fold. |
| Grid edges | Extended the grid automatically if the optimum was on an edge. Reported the 1-SE alternative. |
| Uncertainty | Day-block bootstrap of test metrics (2000 resamples). |
| Stability | 100 day-block bootstrap refits, with selection frequency, sign consistency and 95% intervals. Interpreted only stable features. |
| Non-linear comparison | GBM with the same folds; paired AUC difference with CI. |
| Data checks | Found that `rev_30` falls back to the sign of the imbalance when `ret_10 = 0`, added a `ret10_is_zero` flag, and listed correlated feature groups. |
| Robustness to the environment | Noticed that `events.parquet` was rewritten mid-run (our response fix). It discarded its first results, reran, and recorded the file hash. |

**Numbers vs. ours (5m_only pre):** test R² 0.013 [0.005, 0.021] for the elastic net (ours 0.013
[0.007, 0.019]). AUC 0.666 (ours 0.662). The agent's numbers agree with our pipeline to within
sampling noise.

## Run 1: what was wrong or missing

1. **Units misread (interpretation error).** The agent described `rev_30` as the "next 30-minute
   move", `nflow_30` as "30-minute net flow" and `imb_5` as "5-minute imbalance". All of these are
   **seconds**. The skill never asked it to establish units and horizons, so it guessed.
2. **Volatility confound not tested.** The agent noted that most classification AUC comes from
   volatility and activity features (`rv_300`, `count_10`, `|ret_10|`) that predict the *size* of
   the move, not its direction. It still reported AUC 0.67 as the headline result, with no
   scale-free target and no volatility-only baseline. Our own analysis found that a
   volatility-standardised label gives a much lower AUC (≈0.58).
3. **No negative control.** The scientific question is whether predictability is *specific* to
   settlement times before the switch. Skill on one subset says nothing about that without the
   placebo or post cells. Our cell comparison shows that the placebo-pre R² is ≈0 while the
   5m_only-pre R² is 1.3%. The skill did not mention comparison subsets.
4. **Mass points in the target, partly handled.** The agent investigated `ret_10 = 0` but did
   not flag that 6.8% of `rev_30` values are exactly zero (no price change in 30 s).
5. **Cost.** 100 saga logistic bootstrap refits took most of a 12-minute run.
6. **Minor.** It used `penalty="elasticnet"`, which is deprecated in the installed scikit-learn.

## Revisions to SKILL.md (v1 → v2)
- §0: a **data dictionary with units and horizons**, inferred and flagged if not given. Never state an unverified horizon.
- §0: list **nuisance (scale/exposure) features** up front.
- §2: for threshold labels on signed, heteroskedastic quantities, also fit a **scale-free target**. Check the target for mass points and explain them.
- §5: report **incremental skill over a nuisance-only baseline** with a paired block-bootstrap CI.
- §5: run a **negative-control / comparison subset** when the claim concerns a subgroup.
- §6: cost control for the stability bootstrap (fixed tuned hyper-parameters, warm starts, B guidance).
- §4: the scikit-learn ≥ 1.8 elastic-net logistic API note.
- §8 checklist: data hash, verified units, incremental-skill baseline, negative control.

## Run 2 (skill v2)

With skill v2 and the identical one-line task, the agent (`skill_run/v2/`, 318 s runtime):

- **Units:** it inferred that horizons are in **seconds** from the data (exact-zero shares fall with window
  length, and return SDs scale like sqrt(window)). It stated its confidence and flagged columns it could not document.
  The unit error from v1 is gone.
- **Mass points:** it reported that 5.6% of `rev_30` values are exact zeros, concentrated in quiet periods, and
  traced their cause. It noticed the base-rate shift in the test period (20.7% vs 25%).
- **Scale-free target and nuisance baselines:** it added a volatility-standardised label and two nuisance-only
  baselines (volatility/activity, and all direction-free size features). The scale-free AUC is 0.587 [0.564, 0.607],
  against our 0.583. The incremental AUC over volatility is +0.041 [0.021, 0.060]. The raw-label AUC of 0.683 is now
  correctly described as mostly volatility.
- **Negative control:** it ran the identical pipeline on placebo/pre. The day-paired R² difference (5m_only minus
  placebo) is +0.012 [0.004, 0.021], and the AUC differences are not significant. This is the same conclusion we
  reached in §4 with our own cell design.
- **Stable coefficients:** aligned 30 s flow (+), 10 s volume spike (+), aligned 5 s imbalance (−) and prior
  volatility (+). These are consistent with our elastic-net coefficients (volume spike is the largest positive term
  in both).

**Remaining issues in run 2 (not revised further, logged for future versions):** it tuned gradient boosting over only
3 settings; its unit inferences were not cross-checked against raw data, which it could not access; and it compared
against placebo/pre but not against the post-switch cells. None of these changes its conclusions.

**Verdict.** The v1 skill already produced a leakage-free, correctly validated analysis whose numbers matched ours.
The failures were in *interpretation* (units, the volatility confound, no control). The v2 revisions fixed all three,
and run 2 independently reproduced our main supervised conclusion: small but real regression skill that is specific to
settlement boundaries, and classification skill that is mostly generic.
