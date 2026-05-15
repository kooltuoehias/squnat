"""
Per-ticker breakdown for Healthcare, Financial Services, Technology, and Industrials
under the J<0/RSI<30 entry, J>100/RSI>70 exit strategy.

Usage: python scripts/09_jextreme_focus.py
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
FOCUS_SECTORS = {'Healthcare', 'Financial Services', 'Technology', 'Industrials'}


# ===========================================================
# 1. Load caches and build pool
# ===========================================================

mcap_cache = load_mcap_cache()
with open(SECTOR_CACHE_PATH) as f:
    sector_cache = json.load(f)

target_tickers = sorted(
    t for t, m in mcap_cache.items()
    if m is not None and m >= MID_CAP_THRESHOLD
    and sector_cache.get(t, 'Unknown') in FOCUS_SECTORS
)
print(f"Tickers in focus sectors: {len(target_tickers)}")

print("Fetching prices...")
ticker_data = {}
for i, t in enumerate(target_tickers):
    if i % 40 == 0:
        print(f"  {i}/{len(target_tickers)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    ticker_data[t] = add_technical_indicators(p)
print(f"  Valid tickers: {len(ticker_data)}")


# ===========================================================
# 2. Run J extreme strategy per ticker
# ===========================================================

def run_strategy(prices):
    trades = []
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
                trades.append({
                    'entry_date':   entry_date,
                    'holding_days': days_held,
                    'gross_return': gross,
                    'net_return':   gross - 2 * COMMISSION,
                })
                in_position = False
    return trades


all_rows = []
for ticker, prices in ticker_data.items():
    trades = run_strategy(prices)
    if not trades:
        continue
    tdf = pd.DataFrame(trades)
    all_rows.append({
        'ticker':     ticker,
        'sector':     sector_cache.get(ticker, 'Unknown'),
        'mcap_bn':    round(mcap_cache.get(ticker, 0) / 1e9, 1),
        'n':          len(tdf),
        'win_rate':   (tdf['net_return'] > 0).mean(),
        'avg_net':    tdf['net_return'].mean(),
        'median_net': tdf['net_return'].median(),
        'avg_days':   tdf['holding_days'].mean(),
    })

df = pd.DataFrame(all_rows)


# ===========================================================
# 3. Print per-sector tables
# ===========================================================

def print_sector(sector_name, sub):
    sub = sub.sort_values('avg_net', ascending=False)
    print(f"\n{'='*85}")
    print(f"  {sector_name}  ({len(sub)} tickers, {int(sub['n'].sum())} trades)")
    print(f"{'='*85}")
    print(f"{'Ticker':<14} {'mcap(Bn)':>9} {'n':>5} {'win':>7} "
          f"{'avg net':>9} {'median net':>11} {'avg days':>9}")
    print("-" * 65)
    for _, r in sub.iterrows():
        print(f"{r['ticker']:<14} {r['mcap_bn']:>9.1f} {int(r['n']):>5} "
              f"{r['win_rate']:>7.1%} {r['avg_net']:>+8.2%} "
              f"{r['median_net']:>+10.2%} {r['avg_days']:>8.1f}")
    # sector summary line
    print("-" * 65)
    print(f"{'SECTOR AVG':<14} {'':>9} {int(sub['n'].sum()):>5} "
          f"{(sub['n'] * sub['win_rate']).sum() / sub['n'].sum():>7.1%} "
          f"{(sub['n'] * sub['avg_net']).sum() / sub['n'].sum():>+8.2%} "
          f"{sub['median_net'].median():>+10.2%} "
          f"{(sub['n'] * sub['avg_days']).sum() / sub['n'].sum():>8.1f}")


for sector in ['Healthcare', 'Financial Services', 'Technology', 'Industrials']:
    sub = df[df['sector'] == sector].copy()
    if sub.empty:
        print(f"\n{sector}: no data")
        continue
    print_sector(sector, sub)


# ===========================================================
# 4. Save
# ===========================================================

out = os.path.join(RESULTS_DIR, 'jextreme_focus_sectors.csv')
df.sort_values(['sector', 'avg_net'], ascending=[True, False]).to_csv(out, index=False)
print(f"\n\nSaved: {out}")
