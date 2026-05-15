"""
Time stability test for J<0/RSI<30 entry, J>100/RSI>70 exit strategy.
Breaks results into 3-year periods and per-year.

Usage: python scripts/07_jextreme_stability.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from config import START_DATE, END_DATE, COMMISSION, MID_CAP_THRESHOLD, RESULTS_DIR
from utils import load_mcap_cache, fetch_prices, add_technical_indicators

MAX_HOLDING_DAYS = 90


# ===========================================================
# 1. Build ticker pool
# ===========================================================

mcap_cache = load_mcap_cache()
target_tickers = {t for t, m in mcap_cache.items()
                  if m is not None and m >= MID_CAP_THRESHOLD}
print(f"Large + Mid Cap targets: {len(target_tickers)}")

print("Fetching prices...")
ticker_data = {}
for i, t in enumerate(sorted(target_tickers)):
    if i % 50 == 0:
        print(f"  {i}/{len(target_tickers)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    ticker_data[t] = add_technical_indicators(p)
print(f"  Valid tickers: {len(ticker_data)}")


# ===========================================================
# 2. Run J extreme strategy across all tickers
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
                    'entry_date':   entry_date,
                    'exit_date':    date,
                    'entry_price':  entry_price,
                    'exit_price':   bar['close'],
                    'holding_days': days_held,
                    'gross_return': gross,
                    'net_return':   gross - 2 * COMMISSION,
                })
                in_position = False

df = pd.DataFrame(all_trades)
df['entry_date'] = pd.to_datetime(df['entry_date'])
df['year'] = df['entry_date'].dt.year
print(f"\nTotal trades: {len(df)}")


# ===========================================================
# 3. Summarise helper
# ===========================================================

def summarise(sub, label):
    if len(sub) == 0:
        return {'period': label, 'n': 0, 'win_rate': float('nan'),
                'avg_gross': float('nan'), 'avg_net': float('nan'),
                'median_net': float('nan'), 'avg_days': float('nan')}
    return {
        'period':    label,
        'n':         len(sub),
        'win_rate':  (sub['net_return'] > 0).mean(),
        'avg_gross': sub['gross_return'].mean(),
        'avg_net':   sub['net_return'].mean(),
        'median_net': sub['net_return'].median(),
        'avg_days':  sub['holding_days'].mean(),
    }


# ===========================================================
# 4. Period and per-year breakdown
# ===========================================================

rows = []

# 3-year periods
for label, y0, y1 in [('2017-2019', 2017, 2019),
                       ('2020-2022', 2020, 2022),
                       ('2023-2026', 2023, 2026)]:
    rows.append(summarise(df[df['year'].between(y0, y1)], label))

# separator row
rows.append({k: '' for k in rows[0]})

# per year
for yr in sorted(df['year'].unique()):
    rows.append(summarise(df[df['year'] == yr], str(yr)))

results = pd.DataFrame(rows)


# ===========================================================
# 5. Print and save
# ===========================================================

print(f"\n{'='*80}")
print("J<0/RSI<30 entry  |  J>100/RSI>70 exit  |  max hold 90 days")
print(f"{'='*80}")
print(f"{'Period':<12} {'n':>5} {'win':>7} {'avg gross':>10} {'avg net':>9} {'median net':>11} {'avg days':>9}")
print("-" * 65)
for _, r in results.iterrows():
    if r['period'] == '':
        print()
        continue
    n = r['n']
    if n == 0:
        print(f"{r['period']:<12}  {'0':>5}   {'—':>7}")
        continue
    print(f"{r['period']:<12} {int(n):>5} {r['win_rate']:>7.1%} "
          f"{r['avg_gross']:>+9.2%} {r['avg_net']:>+8.2%} "
          f"{r['median_net']:>+10.2%} {r['avg_days']:>8.1f}")

out = os.path.join(RESULTS_DIR, 'jextreme_stability.csv')
results.to_csv(out, index=False)
print(f"\nSaved: {out}")
