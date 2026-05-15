# Swedish Insider Trading Research

## Project structure

```
insider_research/
├── data/              # Raw data
│   └── transactions.json    # FI insider trading data (10 years)
├── cache/             # API caches (don't delete, expensive to regenerate)
│   ├── isin_ticker_cache.json    # ISIN → Yahoo ticker mapping
│   └── marketcap_cache.json      # Ticker → market cap (SEK)
├── results/           # Generated CSVs and plots
│   ├── all_signals_outcomes.csv
│   ├── outcomes_with_cap.csv
│   ├── aggregate_monthly.csv
│   └── ...
├── scripts/           # Analysis scripts (run as needed)
│   ├── 01_extract_signals.py        # Insider signal extraction
│   ├── 02_alpha_analysis.py         # vs random baseline
│   ├── 03_cap_segmented.py          # By market cap
│   ├── 04_decisive_test.py          # Insider vs pure momentum
│   ├── 05_aggregate_signal.py       # Market timing
│   └── 06_kdj_rsi_test.py           # Technical indicators (independent of insider)
└── config.py          # Shared paths and constants
```

## Key conclusions so far (research log)

### What didn't work
- KDJ + RSI as entry filter on insider buys: no alpha
- Discount-to-insider-price entry: actively harmful (catches falling knives)
- Chairman buys: reverse signal (-3 to -7% final return)
- Cluster size > 2: no improvement over single buys
- Mid Cap insider strategy: weakest of all market caps
- Aggregate insider buying as OMX timing signal: r ≈ 0.17 in older periods, ≈ 0 in 2023-2026
- CFO factor in mid/small cap: noise

### What might work (but small effect, needs out-of-sample)
- Large Cap + CFO cash buy: n=99, hit_8% = 79.8%, final +8.18%
- Large Cap + single trade > 10M SEK: n=78, hit_10% = 65.4%, final +7.80%

### Critical finding
- Pure momentum (past 14 days +2-15%) gives nearly identical performance to insider+momentum
- Conclusion: insider buying doesn't add alpha beyond what momentum already provides

## Setup (local)

```bash
pip install pandas numpy yfinance ta matplotlib
```

## Running scripts

Each script is independent. Just `python scripts/05_aggregate_signal.py` etc.

The first time you run anything that needs price data, it'll be slow (yfinance fetches).
After that, market cap and ISIN mappings are cached, so it's fast.
