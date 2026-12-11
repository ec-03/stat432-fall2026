# Final project materials

Supporting code, outputs and logs for the STAT 432 final project
"Settlement-Time Order Flow Around Polymarket's 5-Minute Bitcoin Contracts"
(Eric Chen, ericc13; Caleb Goodman, calebsg3). The graded submission is in `../project/`
(`final-report.pdf`, `supplementary.pdf`, `SKILL.md`).

| Path | Contents |
|---|---|
| `run_all.sh` | Reproduces everything: venv, data download, events, EDA, unsupervised, supervised, DiD, Polymarket check, report build |
| `src/` | Analysis code (`download_binance.py`, `build_events.py`, `eda.py`, `unsupervised.py`, `supervised.py`, `did.py`, `polymarket_meta.py`, `common.py`) |
| `outputs/` | Figures (PDF/PNG) and tables (LaTeX/CSV) produced by the scripts |
| `report/` | LaTeX source of the final report (`main.tex`, `refs.bib`, figures, tables) |
| `skill/SKILL.md` | Final (v2) elastic-net analysis skill; identical to `../project/SKILL.md` |
| `skill_run/` | AI-agent applications of the skill: `SKILL_v1.md`, run 1 (`v1/`), run 2 (`v2/`), and `review.md` (our review log) |
| `ai_log.md` | Log of the AI-assisted steps |
| `PROJECT_BRIEF.md` | Summary of the project brief |

## Reproducing

```bash
bash run_all.sh
```

This needs Python 3 and internet access to `data.binance.vision`, which supplies about 600 MB of raw data
into `data/` (not tracked). `polymarket_meta.py` also calls `gamma-api.polymarket.com`.
Compute time is about 15-30 minutes on 4 cores. The scripts in `skill_run/v1/` and `skill_run/v2/` are kept
as the agents wrote them; they read the event table from an absolute path in the original environment
(`/home/user/data/processed/events.parquet`), so edit that path to rerun them.
