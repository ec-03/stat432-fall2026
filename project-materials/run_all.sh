#!/usr/bin/env bash
# Reproduce everything: download -> events -> EDA -> unsupervised -> supervised -> DiD -> report figures.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
cd src
../.venv/bin/python download_binance.py          # ~273 daily files, Feb 1 - Oct 31 2026
../.venv/bin/python build_events.py 0 -1 1       # events + profiles (main + +/-1s alignment)
../.venv/bin/python eda.py
../.venv/bin/python unsupervised.py
../.venv/bin/python supervised.py
../.venv/bin/python did.py
../.venv/bin/python polymarket_meta.py || true   # optional Gamma API metadata check
cd ..
# Optional: rebuild the LaTeX report if its source is present (report/main.tex, refs.bib).
if [ -f report/main.tex ]; then
  mkdir -p report/figures report/tables
  cp outputs/figures/*.pdf report/figures/
  cp outputs/tables/*.tex report/tables/
  (cd report && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null && latexmk -c >/dev/null) || echo "LaTeX build skipped/failed"
fi
