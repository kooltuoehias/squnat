"""
Shared utility functions used across scripts.
"""

import os, json
import pandas as pd
import numpy as np
import yfinance as yf
from ta.momentum import RSIIndicator

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TRANSACTIONS_JSON, TICKER_CACHE, MCAP_CACHE,
    START_DATE, END_DATE,
    LARGE_CAP_THRESHOLD, MID_CAP_THRESHOLD,
)


# ===========================================================
# Data loading
# ===========================================================

def load_transactions():
    """Load FI insider trading JSON, return cleaned DataFrame."""
    with open(TRANSACTIONS_JSON, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    df = pd.DataFrame(raw)
    df['publicationDate'] = pd.to_datetime(df['publicationDate'], dayfirst=True)
    df['transactionDate'] = pd.to_datetime(df['transactionDate'], dayfirst=True)
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['amount_sek'] = df['volume'] * df['price']
    return df


def filter_pure_buys(df):
    """Standard filter for clean market-buy signals."""
    df = df[df['nature'] == 'Acquisition'].copy()
    df = df[df['instrumentType'] == 'Share']
    df = df[df['closelyAssociated'] == False]
    df = df[df['currency'] == 'SEK']
    df = df[df['price'] >= 5]
    df = df[df['amount_sek'] > 0]
    return df


def filter_pure_sells(df):
    """Same but for clean market-sell signals (excludes Exercise decrease)."""
    df = df[df['nature'] == 'Disposal'].copy()
    df = df[df['instrumentType'] == 'Share']
    df = df[df['closelyAssociated'] == False]
    df = df[df['currency'] == 'SEK']
    df = df[df['price'] >= 5]
    df = df[df['amount_sek'] > 0]
    return df


# ===========================================================
# Caches
# ===========================================================

def load_ticker_cache():
    if os.path.exists(TICKER_CACHE):
        with open(TICKER_CACHE, 'r') as f:
            return json.load(f)
    return {}


def save_ticker_cache(cache):
    with open(TICKER_CACHE, 'w') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def load_mcap_cache():
    if os.path.exists(MCAP_CACHE):
        with open(MCAP_CACHE, 'r') as f:
            return json.load(f)
    return {}


def save_mcap_cache(cache):
    with open(MCAP_CACHE, 'w') as f:
        json.dump(cache, f, indent=2)


# ===========================================================
# yfinance helpers
# ===========================================================

def fetch_prices(ticker, start=None, end=None):
    """Fetch daily prices for a ticker."""
    start = start or START_DATE
    end = end or END_DATE
    try:
        df = yf.download(ticker, start=start, end=end,
                         progress=False, auto_adjust=True)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [c.lower() for c in df.columns]
        return df
    except Exception:
        return None


def _ema_smooth(arr, alpha=1/3, init=50.0):
    """Exponential smoothing matching TradingView's KDJ (alpha=1/3, init=50)."""
    out = np.empty(len(arr))
    prev = init
    for i, v in enumerate(arr):
        if np.isnan(v):
            out[i] = np.nan
        else:
            prev = (1 - alpha) * prev + alpha * v
            out[i] = prev
    return out


def add_technical_indicators(df, rsi_period=14, kdj_period=9):
    """Add RSI and KDJ columns. KDJ uses TradingView default: 9-period RSV,
    exponential smoothing alpha=1/3 (same as Pine Script ta.stoch), init=50."""
    df = df.copy()
    df['rsi'] = RSIIndicator(close=df['close'], window=rsi_period).rsi()

    low_min = df['low'].rolling(kdj_period, min_periods=1).min()
    high_max = df['high'].rolling(kdj_period, min_periods=1).max()
    denom = (high_max - low_min).values
    rsv = np.where(denom > 0,
                   (df['close'].values - low_min.values) / denom * 100,
                   50.0)

    df['k'] = _ema_smooth(rsv, alpha=1/3, init=50.0)
    df['d'] = _ema_smooth(df['k'].values, alpha=1/3, init=50.0)
    df['j'] = 3 * df['k'] - 2 * df['d']
    return df


def resolve_ticker_from_isin(isin, issuer, cache=None):
    """Look up Yahoo ticker for an ISIN, with caching."""
    if cache is None:
        cache = load_ticker_cache()
    
    if isin in cache:
        return cache[isin]
    
    found = None
    try:
        s = yf.Search(isin, max_results=3)
        for q in (s.quotes or []):
            sym = q.get('symbol', '')
            if sym.endswith('.ST'):
                found = sym
                break
    except Exception:
        pass
    
    if not found:
        try:
            clean = (issuer.replace('(publ)', '').replace('AB', '')
                     .replace('Aktiebolag', '').strip())
            s = yf.Search(clean, max_results=5)
            for q in (s.quotes or []):
                sym = q.get('symbol', '')
                if sym.endswith('.ST'):
                    found = sym
                    break
        except Exception:
            pass
    
    cache[isin] = found
    save_ticker_cache(cache)
    return found


def get_market_cap(ticker, cache=None):
    """Get current market cap, with caching."""
    if cache is None:
        cache = load_mcap_cache()
    if ticker in cache:
        return cache[ticker]
    
    try:
        info = yf.Ticker(ticker).info
        mcap = info.get('marketCap') or info.get('enterpriseValue')
        cache[ticker] = mcap if mcap and mcap > 0 else None
    except Exception:
        cache[ticker] = None
    
    save_mcap_cache(cache)
    return cache[ticker]


def cap_tier(mcap):
    """Classify market cap into tier."""
    if mcap is None:
        return 'unknown'
    if mcap >= LARGE_CAP_THRESHOLD:
        return 'Large'
    if mcap >= MID_CAP_THRESHOLD:
        return 'Mid'
    return 'Small'
