# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Quantitative research project investigating whether Swedish insider trading signals (from Finansinspektionen/FI) predict positive stock returns, and how they compare to pure momentum/technical strategies on the Swedish stock market.

## Setup

```bash
pip install pandas numpy yfinance ta matplotlib
```

No build system. Each script in `scripts/` is self-contained and runs independently:

```bash
python scripts/06_kdj_rsi_test.py
```

## Architecture

### Data Flow

```
data/transactions.json (FI insider data, 76 MB)
    ↓
config.py       ← all constants and paths
    ↓
utils.py        ← shared data loading, filtering, caching, yfinance wrappers
    ↓
scripts/XX_*.py ← individual hypothesis tests, output CSVs to results/
```

### Core Modules

**`config.py`** — single source of truth for all configuration:
- File paths (`BASE_DIR`, `DATA_DIR`, `CACHE_DIR`, `RESULTS_DIR`)
- Time range: 2017-01-01 to 2026-05-01
- Market cap thresholds: Large Cap ≥ 11 B SEK, Mid Cap ≥ 1.7 B SEK
- Trading parameters: 0.25% commission, 90-day holding, 15% target return, MIN_AMOUNT_SEK, CLUSTER_WINDOW_DAYS

**`utils.py`** — core utility library:
- `load_transactions()` — parses FI JSON into DataFrame with computed `amount_sek`
- `filter_pure_buys/sells()` — applies domain filters (Acquisition/Disposal, shares only, no closely-associated, SEK currency, price ≥ 5)
- `resolve_ticker_from_isin()` — maps ISIN codes to Yahoo Finance `.ST` tickers, results cached
- `fetch_prices()` — yfinance wrapper with local caching
- `add_technical_indicators()` — computes RSI and KDJ/J stochastic oscillator via `ta.momentum`
- `cap_tier()` — classifies tickers as Large/Mid/Small cap using `marketcap_cache.json`

**`scripts/`** — independent hypothesis test scripts (numbered sequentially). Only `06_kdj_rsi_test.py` is currently active.

### Caching

Two JSON caches under `cache/` protect against expensive repeated API calls:
- `isin_ticker_cache.json` — ~520 ISIN → Yahoo ticker mappings
- `marketcap_cache.json` — ~150 ticker → market cap in SEK

**Do not delete these caches** — they are expensive to regenerate (hundreds of yfinance requests).

### Results

`results/` contains 13 CSVs from prior analyses. Key ones:
- `all_signals_outcomes.csv` — 4225 insider signals with price-action tracking
- `outcomes_with_cap.csv` — signals segmented by market cap tier
- `kdj_rsi_classical_trades.csv` — KDJ+RSI backtested trades from script 06
- `group_A_insider_momentum.csv` / `group_B_pure_momentum.csv` — insider vs. momentum comparison

## Research Findings (Known Negatives)

Avoid re-testing these — they have already been ruled out:
- KDJ+RSI as entry filter: no alpha over buy-and-hold
- Discount-to-insider-price entry strategy: harmful
- Chairman buys: reverse signal (−3 to −7%)
- Cluster size > 2: no improvement
- Mid Cap insider strategy: weakest performing segment
- Pure momentum returns nearly identical to insider+momentum (insider signals do not add alpha)

Promising but unvalidated signals (small effect, needs more data):
- Large Cap + CFO cash buy: 79.8% hit rate at 8% target
- Large Cap + single trade > 10 M SEK: 65.4% hit rate at 10% target
