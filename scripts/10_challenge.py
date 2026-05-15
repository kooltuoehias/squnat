"""
Challenge research for the selected 8-stock basket.

Step 1 — Walk-forward: in-sample 2017-2021, out-of-sample 2022-2026.
Step 2 — Random bootstrap: 500 random 8-stock baskets vs our basket (OOS period).

Usage: python scripts/10_challenge.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import random
import pandas as pd
import numpy as np

from config import COMMISSION, MID_CAP_THRESHOLD, CACHE_DIR, RESULTS_DIR
from utils import load_mcap_cache, fetch_prices, add_technical_indicators

random.seed(42)
np.random.seed(42)

MAX_HOLDING_DAYS = 90
SPLIT_DATE       = '2022-01-01'
BASKET           = ['AMBEA.ST', 'VIMIAN.ST', 'SWED-A.ST', 'AZA.ST',
                    'NCAB.ST',  'HEXA-B.ST', 'MILDEF.ST', 'ADDT-B.ST']
N_BOOTSTRAP      = 500


# ===========================================================
# helpers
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
                entry_date  = date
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
    return pd.DataFrame(trades)


def basket_stats(ticker_data, tickers):
    """Run strategy on a set of tickers, return aggregate stats."""
    all_trades = []
    for t in tickers:
        if t not in ticker_data:
            continue
        td = run_strategy(ticker_data[t])
        if len(td):
            all_trades.append(td)
    if not all_trades:
        return None
    df = pd.concat(all_trades, ignore_index=True)
    return {
        'n':          len(df),
        'win_rate':   (df['net_return'] > 0).mean(),
        'avg_net':    df['net_return'].mean(),
        'median_net': df['net_return'].median(),
        'avg_days':   df['holding_days'].mean(),
    }


def fmt(s):
    if s is None:
        return '  no trades'
    return (f"  n={s['n']}  win={s['win_rate']:.1%}  "
            f"avg net={s['avg_net']:+.2%}  median={s['median_net']:+.2%}  "
            f"avg days={s['avg_days']:.1f}")


# ===========================================================
# 1. Load prices — full universe for bootstrap
# ===========================================================

mcap_cache = load_mcap_cache()
universe = sorted(t for t, m in mcap_cache.items()
                  if m is not None and m >= MID_CAP_THRESHOLD)
print(f"Universe: {len(universe)} tickers")
print("Fetching prices (full universe)...")

all_prices = {}
for i, t in enumerate(universe):
    if i % 50 == 0:
        print(f"  {i}/{len(universe)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    all_prices[t] = add_technical_indicators(p)
print(f"  Valid: {len(all_prices)}")

# split by date
def split(ticker_data, before, from_):
    ins  = {t: df[df.index <  before] for t, df in ticker_data.items()}
    oos  = {t: df[df.index >= from_]  for t, df in ticker_data.items()}
    ins  = {t: df for t, df in ins.items()  if len(df) >= 50}
    oos  = {t: df for t, df in oos.items()  if len(df) >= 50}
    return ins, oos

insample_data, oos_data = split(all_prices, SPLIT_DATE, SPLIT_DATE)
print(f"\nIn-sample  tickers with data: {len(insample_data)}")
print(f"Out-of-sample tickers with data: {len(oos_data)}")


# ===========================================================
# Step 1 — Walk-forward on the 8-stock basket
# ===========================================================

print(f"\n{'='*65}")
print("STEP 1 — Walk-forward validation")
print(f"  Basket: {', '.join(BASKET)}")
print(f"{'='*65}")

ins_stats  = basket_stats(insample_data, BASKET)
oos_stats  = basket_stats(oos_data,      BASKET)

print(f"\nIn-sample  2017–2021:{fmt(ins_stats)}")
print(f"Out-of-sample 2022–2026:{fmt(oos_stats)}")

# per-ticker OOS breakdown
print(f"\nPer-ticker OOS breakdown:")
print(f"  {'Ticker':<14} {'n':>4} {'win':>7} {'avg net':>9} {'median net':>11}")
print("  " + "-"*48)
for t in BASKET:
    if t not in oos_data:
        print(f"  {t:<14}  no data")
        continue
    td = run_strategy(oos_data[t])
    if len(td) == 0:
        print(f"  {t:<14}  0 trades")
        continue
    print(f"  {t:<14} {len(td):>4} {(td['net_return']>0).mean():>7.1%} "
          f"{td['net_return'].mean():>+8.2%} {td['net_return'].median():>+10.2%}")


# ===========================================================
# Step 2 — Random bootstrap (OOS period only)
# ===========================================================

print(f"\n{'='*65}")
print("STEP 2 — Random basket bootstrap (OOS 2022–2026, n=500)")
print(f"{'='*65}")

oos_universe = [t for t in oos_data if len(oos_data[t]) >= 50]
boot_results = []
for _ in range(N_BOOTSTRAP):
    sample = random.sample(oos_universe, 8)
    s = basket_stats(oos_data, sample)
    if s:
        boot_results.append(s)

boot_df = pd.DataFrame(boot_results)
our_avg_net    = oos_stats['avg_net']    if oos_stats else float('nan')
our_median_net = oos_stats['median_net'] if oos_stats else float('nan')
our_win_rate   = oos_stats['win_rate']   if oos_stats else float('nan')

pct_avg    = (boot_df['avg_net']    < our_avg_net).mean()
pct_median = (boot_df['median_net'] < our_median_net).mean()
pct_win    = (boot_df['win_rate']   < our_win_rate).mean()

print(f"\nRandom basket distribution (avg net, 500 samples):")
print(f"  Mean:   {boot_df['avg_net'].mean():+.2%}")
print(f"  Median: {boot_df['avg_net'].median():+.2%}")
print(f"  p25:    {boot_df['avg_net'].quantile(0.25):+.2%}")
print(f"  p75:    {boot_df['avg_net'].quantile(0.75):+.2%}")
print(f"  p95:    {boot_df['avg_net'].quantile(0.95):+.2%}")

print(f"\nOur basket OOS performance vs random distribution:")
print(f"  avg net    {our_avg_net:+.2%}  →  beats {pct_avg:.1%} of random baskets")
print(f"  median net {our_median_net:+.2%}  →  beats {pct_median:.1%} of random baskets")
print(f"  win rate   {our_win_rate:.1%}   →  beats {pct_win:.1%} of random baskets")


# ===========================================================
# Save
# ===========================================================

rows = []

# walk-forward rows
for label, s in [('WF_insample_2017-2021', ins_stats),
                 ('WF_oos_2022-2026',      oos_stats)]:
    if s:
        rows.append({'group': label, **s})

# per-ticker OOS
for t in BASKET:
    if t not in oos_data:
        continue
    td = run_strategy(oos_data[t])
    if len(td) == 0:
        continue
    rows.append({
        'group':      f'OOS_ticker_{t}',
        'n':          len(td),
        'win_rate':   (td['net_return'] > 0).mean(),
        'avg_net':    td['net_return'].mean(),
        'median_net': td['net_return'].median(),
        'avg_days':   td['holding_days'].mean(),
    })

# bootstrap summary
rows.append({
    'group':      'bootstrap_random_mean',
    'n':          int(boot_df['n'].mean()),
    'win_rate':   boot_df['win_rate'].mean(),
    'avg_net':    boot_df['avg_net'].mean(),
    'median_net': boot_df['median_net'].mean(),
    'avg_days':   boot_df['avg_days'].mean(),
})
rows.append({
    'group':      'bootstrap_p95',
    'n':          int(boot_df['n'].quantile(0.95)),
    'win_rate':   boot_df['win_rate'].quantile(0.95),
    'avg_net':    boot_df['avg_net'].quantile(0.95),
    'median_net': boot_df['median_net'].quantile(0.95),
    'avg_days':   boot_df['avg_days'].quantile(0.95),
})

out = os.path.join(RESULTS_DIR, 'challenge_results.csv')
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\nSaved: {out}")
