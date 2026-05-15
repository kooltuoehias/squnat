"""
Multi-timeframe KDJ backtest.
Tests whether adding weekly and/or monthly J filters improves the
daily J<0/RSI<30 entry signal on the 8-stock basket and the full universe.

Usage: python scripts/12_multiframe_kdj.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import yfinance as yf

from config import COMMISSION, MID_CAP_THRESHOLD, RESULTS_DIR
from utils import load_mcap_cache, fetch_prices, add_technical_indicators

MAX_HOLDING_DAYS = 90
BASKET = ['AMBEA.ST', 'VIMIAN.ST', 'SWED-A.ST', 'AZA.ST',
          'NCAB.ST',  'MILDEF.ST', 'ADDT-B.ST']


# ===========================================================
# 1. KDJ helpers
# ===========================================================

def _ema_smooth(arr, alpha=1/3, init=50.0):
    out = np.empty(len(arr))
    prev = init
    for i, v in enumerate(arr):
        if np.isnan(v):
            out[i] = np.nan
        else:
            prev = (1 - alpha) * prev + alpha * v
            out[i] = prev
    return out


def compute_j(df, kdj_period=9):
    low_min  = df['low'].rolling(kdj_period, min_periods=1).min()
    high_max = df['high'].rolling(kdj_period, min_periods=1).max()
    denom    = (high_max - low_min).values
    rsv      = np.where(denom > 0,
                        (df['close'].values - low_min.values) / denom * 100,
                        50.0)
    k = _ema_smooth(rsv)
    d = _ema_smooth(k)
    return pd.Series(3 * k - 2 * d, index=df.index)


def fetch_higher_tf(ticker, interval):
    """Fetch weekly or monthly OHLCV and return J series."""
    try:
        raw = yf.download(ticker, start='2015-01-01', interval=interval,
                          progress=False, auto_adjust=True)
        if raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0].lower() for c in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]
        return compute_j(raw)
    except Exception:
        return None


# ===========================================================
# 2. Load universe
# ===========================================================

mcap_cache = load_mcap_cache()
universe = sorted(t for t, m in mcap_cache.items()
                  if m is not None and m >= MID_CAP_THRESHOLD)
print(f"Universe: {len(universe)} tickers")
print("Fetching daily prices + indicators...")

daily_data = {}
for i, t in enumerate(universe):
    if i % 50 == 0:
        print(f"  {i}/{len(universe)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    daily_data[t] = add_technical_indicators(p)
print(f"  Valid: {len(daily_data)}")

print("Fetching weekly J...")
weekly_j = {}
for i, t in enumerate(universe):
    if i % 50 == 0:
        print(f"  {i}/{len(universe)}")
    j = fetch_higher_tf(t, '1wk')
    if j is not None:
        weekly_j[t] = j
print(f"  Valid: {len(weekly_j)}")

print("Fetching monthly J...")
monthly_j = {}
for i, t in enumerate(universe):
    if i % 50 == 0:
        print(f"  {i}/{len(universe)}")
    j = fetch_higher_tf(t, '1mo')
    if j is not None:
        monthly_j[t] = j
print(f"  Valid: {len(monthly_j)}")


# ===========================================================
# 3. Strategy with multi-timeframe filter
# ===========================================================

def run_strategy(ticker, wk_thresh=None, mo_thresh=None):
    prices = daily_data.get(ticker)
    if prices is None:
        return []

    wj = weekly_j.get(ticker)
    mj = monthly_j.get(ticker)

    # Resample higher-tf J to daily index (forward-fill)
    if wj is not None:
        wj_daily = wj.reindex(prices.index, method='ffill')
    if mj is not None:
        mj_daily = mj.reindex(prices.index, method='ffill')

    trades = []
    in_pos = False
    entry_date = entry_price = None

    for date, bar in prices.iterrows():
        if pd.isna(bar.get('rsi')) or pd.isna(bar.get('j')):
            continue

        if not in_pos:
            # Base signal
            if not (bar['j'] < 0 and bar['rsi'] < 30):
                continue
            # Weekly filter
            if wk_thresh is not None and wj is not None:
                wval = wj_daily.get(date)
                if pd.isna(wval) or wval >= wk_thresh:
                    continue
            # Monthly filter
            if mo_thresh is not None and mj is not None:
                mval = mj_daily.get(date)
                if pd.isna(mval) or mval >= mo_thresh:
                    continue
            in_pos      = True
            entry_date  = date
            entry_price = bar['close']
        else:
            days = (date - entry_date).days
            if bar['j'] > 100 or bar['rsi'] > 70 or days >= MAX_HOLDING_DAYS:
                gross = (bar['close'] - entry_price) / entry_price
                trades.append({
                    'ticker':       ticker,
                    'entry_date':   entry_date,
                    'holding_days': days,
                    'gross_return': gross,
                    'net_return':   gross - 2 * COMMISSION,
                })
                in_pos = False
    return trades


def basket_run(tickers, wk_thresh=None, mo_thresh=None):
    all_trades = []
    for t in tickers:
        all_trades.extend(run_strategy(t, wk_thresh, mo_thresh))
    if not all_trades:
        return None
    df = pd.DataFrame(all_trades)
    return {
        'n':          len(df),
        'win_rate':   (df['net_return'] > 0).mean(),
        'avg_net':    df['net_return'].mean(),
        'median_net': df['net_return'].median(),
        'avg_days':   df['holding_days'].mean(),
    }


# ===========================================================
# 4. Run all filter combinations
# ===========================================================

filter_sets = [
    {'label': 'Baseline (daily only)',       'wk': None, 'mo': None},
    {'label': '+ Weekly J < 50',             'wk': 50,   'mo': None},
    {'label': '+ Weekly J < 20',             'wk': 20,   'mo': None},
    {'label': '+ Weekly J < 0',              'wk':  0,   'mo': None},
    {'label': '+ Monthly J < 50',            'wk': None, 'mo': 50},
    {'label': '+ Weekly J<50 + Monthly J<50','wk': 50,   'mo': 50},
]

def print_table(label, rows):
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")
    print(f"{'Filter':<35} {'n':>5} {'win':>7} {'avg net':>9} {'median':>8} {'days':>6}")
    print("-" * 70)
    for r in rows:
        if r['stats'] is None:
            print(f"{r['label']:<35}  no trades")
            continue
        s = r['stats']
        print(f"{r['label']:<35} {s['n']:>5} {s['win_rate']:>7.1%} "
              f"{s['avg_net']:>+8.2%} {s['median_net']:>+7.2%} {s['avg_days']:>5.1f}")

# --- 8-stock basket ---
basket_rows = []
for fs in filter_sets:
    basket_rows.append({
        'label': fs['label'],
        'stats': basket_run(BASKET, fs['wk'], fs['mo'])
    })
print_table("8-STOCK BASKET", basket_rows)

# --- Full universe ---
universe_rows = []
for fs in filter_sets:
    universe_rows.append({
        'label': fs['label'],
        'stats': basket_run(list(daily_data.keys()), fs['wk'], fs['mo'])
    })
print_table("FULL UNIVERSE (221 stocks)", universe_rows)


# ===========================================================
# 5. Save
# ===========================================================

rows = []
for scope, result_rows in [('basket', basket_rows), ('universe', universe_rows)]:
    for r in result_rows:
        if r['stats']:
            rows.append({'scope': scope, 'filter': r['label'], **r['stats']})

out = os.path.join(RESULTS_DIR, 'multiframe_kdj.csv')
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\nSaved: {out}")
