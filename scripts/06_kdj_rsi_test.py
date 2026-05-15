"""
KDJ + RSI strategy test (independent of insider trading).
Tests if classical mean-reversion technical strategy beats buy-and-hold.

Usage: python scripts/06_kdj_rsi_test.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import random

from config import (
    START_DATE, END_DATE, COMMISSION, MID_CAP_THRESHOLD,
    RESULTS_DIR
)
from utils import (
    load_mcap_cache,
    fetch_prices, add_technical_indicators,
)

random.seed(42)
np.random.seed(42)

MAX_HOLDING_DAYS = 90


# ===========================================================
# 1. Build target ticker pool
# ===========================================================

print("="*65)
print("Loading Large + Mid Cap pool")
print("="*65)

mcap_cache = load_mcap_cache()
target_tickers = {t for t, m in mcap_cache.items()
                   if m is not None and m >= MID_CAP_THRESHOLD}
print(f"Large + Mid Cap targets: {len(target_tickers)}")


# ===========================================================
# 2. Fetch prices and compute indicators
# ===========================================================

print("\nFetching prices...")
ticker_data = {}
for i, t in enumerate(sorted(target_tickers)):
    if i % 30 == 0:
        print(f"  {i}/{len(target_tickers)}")
    p = fetch_prices(t)
    if p is None or len(p) < 100:
        continue
    ticker_data[t] = add_technical_indicators(p)
print(f"  Valid tickers: {len(ticker_data)}")


# ===========================================================
# 3. Strategy functions
# ===========================================================

def kdj_rsi_strategy(prices, rsi_buy, rsi_sell, j_buy, j_sell, max_days=90):
    trades = []
    in_position = False
    entry_date = None
    entry_price = None
    
    for date, bar in prices.iterrows():
        if pd.isna(bar.get('rsi')) or pd.isna(bar.get('j')):
            continue
        
        if not in_position:
            if bar['rsi'] < rsi_buy and bar['j'] < j_buy:
                in_position = True
                entry_date = date
                entry_price = bar['close']
        else:
            days_held = (date - entry_date).days
            if bar['rsi'] > rsi_sell or bar['j'] > j_sell or days_held >= max_days:
                trades.append({
                    'entry_date': entry_date,
                    'entry_price': entry_price,
                    'exit_date': date,
                    'exit_price': bar['close'],
                    'holding_days': days_held,
                    'gross_return': (bar['close'] - entry_price) / entry_price,
                })
                in_position = False
    
    return trades


def buy_and_hold(prices):
    if len(prices) < 2:
        return None
    entry = prices.iloc[0]['close']
    exit_ = prices.iloc[-1]['close']
    days = (prices.index[-1] - prices.index[0]).days
    return {'gross_return': (exit_ - entry) / entry, 'holding_days': days}


def random_strategy(prices, n_trades, avg_holding_days):
    avg_holding_days = int(avg_holding_days) if avg_holding_days > 0 else 30
    if len(prices) < avg_holding_days * 2:
        return []
    trades = []
    for _ in range(n_trades):
        entry_idx = random.randint(0, len(prices) - avg_holding_days - 1)
        exit_idx = entry_idx + max(1, int(np.random.exponential(avg_holding_days)))
        exit_idx = min(exit_idx, len(prices) - 1)
        entry = prices.iloc[entry_idx]['close']
        exit_ = prices.iloc[exit_idx]['close']
        trades.append({
            'entry_date': prices.index[entry_idx],
            'entry_price': entry,
            'exit_date': prices.index[exit_idx],
            'exit_price': exit_,
            'holding_days': (prices.index[exit_idx] - prices.index[entry_idx]).days,
            'gross_return': (exit_ - entry) / entry,
        })
    return trades


def apply_commission(trades):
    for t in trades:
        t['net_return'] = t['gross_return'] - 2 * COMMISSION
    return trades


def summarize(trades, label):
    if not trades:
        return None
    df = pd.DataFrame(trades)
    return {
        'label': label,
        'n_trades': len(df),
        'win_rate_net': (df.get('net_return', df['gross_return']) > 0).mean(),
        'avg_gross': df['gross_return'].mean(),
        'avg_net': df.get('net_return', df['gross_return']).mean(),
        'median_gross': df['gross_return'].median(),
        'avg_days': df['holding_days'].mean(),
    }


# ===========================================================
# 4. Run parameter sets
# ===========================================================

print(f"\n{'='*70}")
print("KDJ+RSI strategies (after 0.25% commission)")
print(f"{'='*70}")

param_sets = [
    {'rsi_buy': 30, 'rsi_sell': 70, 'j_buy': 20, 'j_sell': 80, 'name': 'Classic 30/70 + 20/80'},
    {'rsi_buy': 25, 'rsi_sell': 75, 'j_buy': 10, 'j_sell': 90, 'name': 'Strict 25/75 + 10/90'},
    {'rsi_buy': 35, 'rsi_sell': 65, 'j_buy': 30, 'j_sell': 70, 'name': 'Loose 35/65 + 30/70'},
    {'rsi_buy': 30, 'rsi_sell': 70, 'j_buy': 100, 'j_sell': -100, 'name': 'RSI only 30/70'},
    {'rsi_buy': 100, 'rsi_sell': -100, 'j_buy': 20, 'j_sell': 80, 'name': 'KDJ only 20/80'},
    # J extreme: buy when J<0 AND RSI<30, sell when J>100 OR RSI>70
    {'rsi_buy': 30, 'rsi_sell': 70, 'j_buy': 0, 'j_sell': 100, 'name': 'J extreme 0/100 + RSI 30/70'},
]

all_results = {}
for ps in param_sets:
    all_trades = []
    for ticker, prices in ticker_data.items():
        trades = kdj_rsi_strategy(
            prices, ps['rsi_buy'], ps['rsi_sell'],
            ps['j_buy'], ps['j_sell'], max_days=MAX_HOLDING_DAYS
        )
        for t in trades:
            t['ticker'] = ticker
        all_trades.extend(trades)
    all_trades = apply_commission(all_trades)
    summary = summarize(all_trades, ps['name'])
    all_results[ps['name']] = (summary, all_trades)


# ===========================================================
# 5. Baselines
# ===========================================================

bh_returns = []
for ticker, prices in ticker_data.items():
    bh = buy_and_hold(prices)
    if bh:
        bh_returns.append(bh['gross_return'])

bh_avg = np.mean(bh_returns)
bh_median = np.median(bh_returns)
print(f"\nBuy & Hold baseline (9 years):")
print(f"  Average: {bh_avg:+.2%}  (skewed by extreme winners)")
print(f"  Median:  {bh_median:+.2%}  (typical stock)")

omx = fetch_prices('^OMX')
omx_total = 0
if omx is not None and len(omx) > 0:
    omx_total = (omx['close'].iloc[-1] - omx['close'].iloc[0]) / omx['close'].iloc[0]
    days = (omx.index[-1] - omx.index[0]).days
    omx_annualized = (1 + omx_total) ** (365/days) - 1
    print(f"\nOMX30 same period: {omx_total:+.2%} (annualized {omx_annualized:+.2%})")

print(f"\nRandom entry/exit baseline:")
classical_trades = all_results['Classic 30/70 + 20/80'][1]
n_classic = len(classical_trades)
avg_days = float(np.mean([t['holding_days'] for t in classical_trades])) if classical_trades else 30.0
avg_days = int(avg_days) if avg_days > 0 else 30

random_all = []
n_per_ticker = max(1, n_classic // len(ticker_data))
for ticker, prices in ticker_data.items():
    rt = random_strategy(prices, n_per_ticker, avg_days)
    for t in rt:
        t['ticker'] = ticker
    random_all.extend(rt)

random_all = apply_commission(random_all)
random_summary = summarize(random_all, 'Random')
print(f"  n={random_summary['n_trades']}, win rate {random_summary['win_rate_net']:.1%}, "
      f"net {random_summary['avg_net']:+.2%}")


# ===========================================================
# 6. Summary
# ===========================================================

print(f"\n{'='*90}")
print("Strategy comparison (per-trade after commission)")
print(f"{'='*90}")
print(f"{'Strategy':<28} {'n':>6} {'win':>8} {'gross':>10} {'net':>10} {'days':>6}")
print("-" * 75)

for ps in param_sets:
    s = all_results[ps['name']][0]
    if s is None:
        continue
    print(f"{s['label']:<28} {s['n_trades']:>6} "
          f"{s['win_rate_net']:>7.1%} "
          f"{s['avg_gross']:>+9.2%} "
          f"{s['avg_net']:>+9.2%} "
          f"{s['avg_days']:>5.0f}")

print(f"{random_summary['label']:<28} {random_summary['n_trades']:>6} "
      f"{random_summary['win_rate_net']:>7.1%} "
      f"{random_summary['avg_gross']:>+9.2%} "
      f"{random_summary['avg_net']:>+9.2%} "
      f"{random_summary['avg_days']:>5.0f}")


# ===========================================================
# 7. Time stability
# ===========================================================

print(f"\n{'='*70}")
print("Time stability (Classic 30/70 strategy)")
print(f"{'='*70}")

classical_trades_all = all_results['Classic 30/70 + 20/80'][1]
df_classic = pd.DataFrame(classical_trades_all)
df_classic['entry_date'] = pd.to_datetime(df_classic['entry_date'])
df_classic['year'] = df_classic['entry_date'].dt.year

periods = [
    ('2017-2019', df_classic[df_classic['year'].between(2017, 2019)]),
    ('2020-2022', df_classic[df_classic['year'].between(2020, 2022)]),
    ('2023-2026', df_classic[df_classic['year'].between(2023, 2026)]),
]

print(f"\n{'Period':<14} {'n':>6} {'win':>8} {'gross':>10} {'net':>10}")
for label, sub in periods:
    if len(sub) < 10:
        continue
    print(f"{label:<14} {len(sub):>6} "
          f"{(sub['net_return'] > 0).mean():>7.1%} "
          f"{sub['gross_return'].mean():>+9.2%} "
          f"{sub['net_return'].mean():>+9.2%}")


# ===========================================================
# 8. Compound estimate
# ===========================================================

print(f"\n{'='*70}")
print("Compound upper bound (assumes always full position)")
print(f"{'='*70}")
print(f"vs Buy & Hold median {bh_median:+.2%}, OMX30 {omx_total:+.2%}\n")

print(f"{'Strategy':<28} {'avg net':>10} {'trades/stk':>12} {'9y compound':>14}")
print("-" * 70)
for ps in param_sets:
    s = all_results[ps['name']][0]
    if s is None or s['n_trades'] == 0:
        continue
    trades_per_ticker = s['n_trades'] / len(ticker_data)
    compound = (1 + s['avg_net']) ** trades_per_ticker - 1
    print(f"{s['label']:<28} {s['avg_net']:>+9.2%} "
          f"{trades_per_ticker:>11.1f} "
          f"{compound:>+13.1%}")


# Save
all_trades_df = pd.DataFrame(all_results['Classic 30/70 + 20/80'][1])
if len(all_trades_df) > 0:
    out = os.path.join(RESULTS_DIR, 'kdj_rsi_classical_trades.csv')
    all_trades_df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
