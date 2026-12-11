# AI assistance log

Running log of the work done by Claude (Anthropic) in a Claude Code session, following `PROJECT_BRIEF.md`.
Steps are listed in order; all work was done on 2026-12-10.

| # | Step |
|---|---|
| 1 | Environment check (cloud container: Python 3.13, Binance reachable, no LaTeX, so TeX Live was installed). Created the venv and repo layout. |
| 2 | `src/download_binance.py`: downloaded 273 daily 1s BTCUSDT files (Feb 1 - Oct 31 2026) with SHA-256 checks; all in microsecond units; no missing seconds. |
| 3 | Web search for the TWAP effective date (~5 min): news reports give 2026-08-07 00:00 UTC (30s TWAP for 5m markets), widened to 60s on 2026-08-14. Could not open Polymarket's changelog directly. Kept the default windows (post starts Aug 22). |
| 4 | `src/build_events.py`: 157,234 events (5m_only / 15m / hour / placebo), 120-s flow and return profiles, pre-t features, responses; +/-1 s alignment variants. |
| 5 | Pilot diagnostic on the full sample (the download was fast enough to skip the 2-week pilot): clear pre-settlement |flow| build-up at 5-min boundaries before the switch, absent at placebo and after the switch; flow-return correlation negative (reversal) only pre-switch at boundaries. Unexpected: a post-switch one-second spike at t-1. |
| 6 | `src/eda.py`: event-count table, headline event-study figure, post-t drift figure, daily spike series with a least-squares break-point (estimated 2026-08-04). |
| 7 | `src/unsupervised.py`: PCA on signed profiles (PC2 = pre-settlement component). Clustering on signed profiles was dominated by direction and outliers, so we switched to clustering |flow| (intensity) profiles. k-means (silhouette, k=2) and GMM (BIC, k=8). |
| 8 | `src/did.py`: DiD with day-clustered SEs; triple interaction -0.22 bps (p=0.003), robust to +/-1 s. |
| 9 | `src/supervised.py`: 3 model families x 6 cells, day-blocked forward-chaining CV, block-bootstrap CIs. Found that the raw "big reversal" target is confounded by volatility, so added a volatility-standardised target. |
| 10 | Found that 18% of events had r_{t-10,t} = 0 exactly, making rev_30 mechanically 0. Redefined the direction to fall back to the sign of pre-t flow; rebuilt events and reran the supervised models. |
| 11 | Wrote `skill/SKILL.md` v1 and launched a fresh subagent with only the skill, the data path and a one-line task (`skill_run/v1/`). |
| 12 | Drafted `report/main.tex` and `refs.bib`; verified literature citations via web search. |
| 13 | Optional Polymarket check (`src/polymarket_meta.py`, Gamma API): first 5m BTC market on 2026-02-12. TWAP wording starts with the window opening 2026-08-07 00:00 UTC. The start price is still described as "the price at the beginning of that range". |
| 14 | Skill run v1 finished (agent). Reviewed against §4 and found: horizons misread as minutes, volatility confound unaddressed, no negative control, slow bootstrap. Revised SKILL.md to v2 and relaunched the agent with the identical task (`skill_run/v2/`). |
| 15 | Supervised results: R² > 0 only in pre-switch 5m/15m cells (placebo ~0). Raw-label AUC is high in every cell (volatility); standardised AUC is modestly higher pre-switch, but the placebo is similar. Updated figures and tables; draft compiles at 12 pages. |
| 16 | Skill run v2: fixed units, added scale-free target, nuisance baselines and a placebo control; reproduced our cell-comparison conclusion. Wrote `skill_run/review.md` and the report section; final compile and `report.zip`. |
| 15 | Submission to GitHub (`ec-03/stat432-fall2026`): `project/final-report.pdf`, `project/supplementary.pdf` (built from the code, results, review log and the appended skill) and `project/SKILL.md`; `.gitignore` allowlists updated to course skill v1.1. |
| 16 | Added this `project-materials/` folder (code, outputs, report source, skill runs, logs). Updated the report's file paths to `project/SKILL.md` and `project-materials/...`. |
