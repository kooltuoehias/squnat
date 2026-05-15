"""
Sector breakdown for J<0/RSI<30 entry, J>100/RSI>70 exit strategy.
Fetches sector via yfinance.Ticker.info with local caching.

Usage: python scripts/08_jextreme_sector.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pandas as pd
import numpy as np
import yfinance as yf

from config import COMMISSION, MID_CAP_THRESHOLD, CACHE_DIR, RESULTS_DIR
from utils import load_mcap_cache, fetch_prices, add_technical_indicators

MAX_HOLDING_DAYS = 90
SECTOR_CACHE_PATH = os.path.join(CACHE_DIR, 'sector_cache.json')


# ===========================================================
# 1. Sector cache helpers
# ===========================================================

def load_sector_cache():
    if os.path.exists(SECTOR_CACHE_PATH):
        with open(SECTOR_CACHE_PATH) as f:
            return json.load(f)
    return {}


def save_sector_cache(cache):
    with open(SECTOR_CACHE_PATH, 'w') as f:
        json.dump(cache, f, indent=2)


def get_sector(ticker, cache):
    if ticker in cache:
        return cache[ticker]
    try:
        info = yf.Ticker(ticker).info
        sector = info.get('sector') or info.get('industry') or 'Unknown'
    except Exception:
        sector = 'Unknown'
    cache[ticker] = sector
    return sector


# ===========================================================
# 2. Build ticker pool
# ===========================================================

mcap_cache = load_mcap_cache()
target_tickers = sorted(
    t for t, m in mcap_cache.items() if m is not None and m >= MID_CAP_THRESHOLD
)
print(f"Large + Mid Cap targets: {len(target_tickers)}")

print("Fetching sector info...")
sector_cache = load_sector_cache()
ticker_sector = {}
for i, t in enumerate(target_tickers):
    if i % 50 == 0:
        print(f"  {i}/{len(target_tickers)}")
    ticker_sector[t] = get_sector(t, sector_cache)
save_sector_cache(sector_cache)

sector_counts = pd.Series(ticker_sector).value_counts()
print("\nSector distribution:")
print(sector_counts.to_string())

print("\nFetching prices...")
ticker_data = {}
for i, t in enumerate(target_tickers):
    if i % 50 == 0:
        print(f"  {i}/{len(target_tickers)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    ticker_data[t] = add_technical_indicators(p)
print(f"  Valid tickers: {len(ticker_data)}")


# ===========================================================
# 3. Run J extreme strategy
# ===========================================================

all_trades = []
for ticker, prices in ticker_data.items():
    in_position = False
    entry_date = entry_price = None

    for date, bar in prices.iterrows():
        if pd.isna(bar.get('rsi')) or pd.isna(bar.get('j')):
            continue

        if not in_position:
            if bar['rsi'] < 30 and bar['j'] < 0:
                in_position = True
                entry_date = date
                entry_price = bar['close']
        else:
            days_held = (date - entry_date).days
            if bar['j'] > 100 or bar['rsi'] > 70 or days_held >= MAX_HOLDING_DAYS:
                gross = (bar['close'] - entry_price) / entry_price
                all_trades.append({
                    'ticker':       ticker,
                    'sector':       ticker_sector.get(ticker, 'Unknown'),
                    'entry_date':   entry_date,
                    'exit_date':    date,
                    'holding_days': days_held,
                    'gross_return': gross,
                    'net_return':   gross - 2 * COMMISSION,
                })
                in_position = False

df = pd.DataFrame(all_trades)
print(f"\nTotal trades: {len(df)}")


# ===========================================================
# 4. Sector breakdown
# ===========================================================

def summarise(sub, label):
    if len(sub) == 0:
        return None
    return {
        'sector':      label,
        'n_trades':    len(sub),
        'n_tickers':   sub['ticker'].nunique(),
        'win_rate':    (sub['net_return'] > 0).mean(),
        'avg_gross':   sub['gross_return'].mean(),
        'avg_net':     sub['net_return'].mean(),
        'median_net':  sub['net_return'].median(),
        'avg_days':    sub['holding_days'].mean(),
    }

rows = []
for sector, grp in df.groupby('sector'):
    r = summarise(grp, sector)
    if r:
        rows.append(r)

# Overall row
rows.append(summarise(df, 'OVERALL'))

results = pd.DataFrame(rows).sort_values('avg_net', ascending=False)


# ===========================================================
# 5. Print and save
# ===========================================================

print(f"\n{'='*90}")
print("J<0/RSI<30 entry  |  J>100/RSI>70 exit  — by sector (sorted by avg net)")
print(f"{'='*90}")
print(f"{'Sector':<30} {'n':>5} {'tickers':>7} {'win':>7} {'avg gross':>10} "
      f"{'avg net':>9} {'median net':>11} {'avg days':>9}")
print("-" * 90)
for _, r in results.iterrows():
    print(f"{r['sector']:<30} {int(r['n_trades']):>5} {int(r['n_tickers']):>7} "
          f"{r['win_rate']:>7.1%} {r['avg_gross']:>+9.2%} {r['avg_net']:>+8.2%} "
          f"{r['median_net']:>+10.2%} {r['avg_days']:>8.1f}")

out = os.path.join(RESULTS_DIR, 'jextreme_by_sector.csv')
results.to_csv(out, index=False)
print(f"\nSaved: {out}")
