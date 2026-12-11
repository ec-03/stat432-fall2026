# STAT 432 Final Project: Handoff Brief

The full brief was given to the Claude Code session as its opening instruction. Summary:

- **Question:** replicate and extend Dai, Jia & Yu (arXiv 2606.31675), "Settlement Manipulation in Prediction Markets". Did BTC spot order flow spike and reverse around Polymarket 5-minute settlement boundaries before the TWAP switch, and not after?
- **Data:** Binance spot BTCUSDT 1-second klines (data.binance.vision); optional Polymarket Gamma metadata.
- **Windows:** pre = 2026-05-01 to 07-31; post = 2026-08-22 to 10-31; Aug 1-21 excluded.
- **Events:** 5m_only / 15m / hour / placebo (t+150 s); features computed strictly before t; response rev_30 and big_reversal.
- **Analyses (rubric):** question and background; data prep and EDA; unsupervised (PCA, k-means, GMM); supervised (elastic net, HGB, kNN; day-blocked CV; per-cell tests; DiD); analysis skill (elastic net) applied by an AI agent and reviewed; conclusions.
- **Report:** LaTeX, at most 20 pages; authors Eric [LASTNAME] and Caleb Goodman; Eric writes Team Contributions and edits the AI-assistance paragraph.
