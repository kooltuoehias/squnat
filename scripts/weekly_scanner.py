"""
Weekly signal scanner for Financial Services + cleaned Industrials.
Entry: weekly J < 0 AND weekly RSI < 30
Also shows tickers approaching the signal (J < 10 AND RSI < 40).

Usage: python scripts/weekly_scanner.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import pandas as pd
import numpy as np
import yfinance as yf
from ta.momentum import RSIIndicator
from config import MID_CAP_THRESHOLD, CACHE_DIR
from utils import load_mcap_cache

mcap   = load_mcap_cache()
scache = json.load(open(os.path.join(CACHE_DIR, 'sector_cache.json')))

FINANCE_REMOVE = {'INTRUM.ST'}
FINANCE_TICKERS = sorted(
    t for t, m in mcap.items()
    if m and m >= MID_CAP_THRESHOLD
    and scache.get(t) == 'Financial Services'
    and t not in FINANCE_REMOVE
)

INDUSTRIALS_REMOVE = {
    'BYGGP.ST','ITAB.ST','STOR-B.ST','FG.ST','TROAX.ST',
    'COOR.ST','FAG.ST','ALIG.ST','ABSO.ST','INWI.ST',
    'BERG-B.ST','VESTUM.ST'
}
INDUSTRIAL_TICKERS = sorted(
    t for t, m in mcap.items()
    if m and m >= MID_CAP_THRESHOLD
    and scache.get(t) == 'Industrials'
    and t not in INDUSTRIALS_REMOVE
)


def _ema(arr, alpha=1/3, init=50.0):
    out = np.empty(len(arr))
    prev = init
    for i, v in enumerate(arr):
        prev = prev if np.isnan(v) else (1 - alpha) * prev + alpha * v
        out[i] = np.nan if np.isnan(v) else prev
    return out


def get_weekly_signal(ticker):
    try:
        raw = yf.download(ticker, start='2020-01-01', interval='1wk',
                          progress=False, auto_adjust=True)
        if raw.empty or len(raw) < 20:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0].lower() for c in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]
        raw['rsi'] = RSIIndicator(close=raw['close'], window=14).rsi()
        lo  = raw['low'].rolling(9, min_periods=1).min()
        hi  = raw['high'].rolling(9, min_periods=1).max()
        d   = (hi - lo).values
        rsv = np.where(d > 0, (raw['close'].values - lo.values) / d * 100, 50.0)
        k   = _ema(rsv)
        dk  = _ema(k)
        raw['j'] = 3 * k - 2 * dk
        # Use last row with a valid close (avoids incomplete current-week bar)
        raw = raw[raw['close'].notna()]
        if len(raw) < 20:
            return None
        last = raw.iloc[-1]
        return {
            'ticker':   ticker,
            'week_end': raw.index[-1].date(),
            'close':    round(float(last['close']), 2),
            'rsi':      round(float(last['rsi']), 1),
            'j':        round(float(last['j']), 2),
            'buy':      bool(last['j'] < 0 and last['rsi'] < 30),
            'sell':     bool(last['j'] > 100 or last['rsi'] > 70),
            'watch':    bool(last['j'] < 10 and last['rsi'] < 40),
        }
    except Exception:
        return None


SEP = '=' * 68
SEP2 = '-' * 68

print("Weekly Signal Scanner — Financial Services + Industrials (cleaned)")
print("Entry : weekly J < 0  AND  weekly RSI < 30")
print("Exit  : weekly J > 100  OR  weekly RSI > 70")
print("Scanning...")

results = []
all_tickers = (
    [('Financial Services', t) for t in FINANCE_TICKERS] +
    [('Industrials',        t) for t in INDUSTRIAL_TICKERS]
)
for i, (sector, t) in enumerate(all_tickers):
    if i % 20 == 0:
        print(f"  {i}/{len(all_tickers)}")
    s = get_weekly_signal(t)
    if s:
        results.append({**s, 'sector': sector})

df = pd.DataFrame(results)
HDR = f"  {'Ticker':<14} {'Sector':<22} {'Close':>8} {'RSI':>7} {'J':>8}"

# BUY signals
buys = df[df['buy']]
print()
print(SEP)
print(f"  BUY SIGNALS  (weekly J<0 AND RSI<30)  [{len(buys)} found]")
print(SEP)
if buys.empty:
    print("  None triggered this week.")
else:
    print(HDR)
    print("  " + SEP2)
    for _, r in buys.sort_values('j').iterrows():
        print(f"  {r['ticker']:<14} {r['sector']:<22} {r['close']:>8.2f}"
              f" {r['rsi']:>7.1f} {r['j']:>8.2f}  *** BUY ***")

# APPROACHING
near = df[~df['buy'] & df['watch']].sort_values('j')
print()
print(SEP)
print(f"  APPROACHING  (weekly J<10 AND RSI<40)  [{len(near)} found]")
print(SEP)
if near.empty:
    print("  None approaching.")
else:
    print(HDR)
    print("  " + SEP2)
    for _, r in near.iterrows():
        print(f"  {r['ticker']:<14} {r['sector']:<22} {r['close']:>8.2f}"
              f" {r['rsi']:>7.1f} {r['j']:>8.2f}  → watch")

# Full table
print()
print(SEP)
print(f"  FULL WATCHLIST  ({len(df)} tickers, sorted by J)")
print(SEP)
print(HDR + "  Status")
print("  " + SEP2)
for _, r in df.sort_values('j').iterrows():
    if r['buy']:
        status = '*** BUY ***'
    elif r['sell']:
        status = 'SELL zone'
    elif r['watch']:
        status = '→ watch'
    else:
        status = ''
    print(f"  {r['ticker']:<14} {r['sector']:<22} {r['close']:>8.2f}"
          f" {r['rsi']:>7.1f} {r['j']:>8.2f}  {status}")

print()
print(f"Data as of week ending: {df['week_end'].max()}")
