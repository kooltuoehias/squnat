"""
Shared configuration for all scripts.
Edit BASE if you move the project.
"""

import os

# ===========================================================
# Paths
# ===========================================================

# Project root (auto-detect)
BASE = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE, 'data')
CACHE_DIR = os.path.join(BASE, 'cache')
RESULTS_DIR = os.path.join(BASE, 'results')

# Make sure they exist
for d in [DATA_DIR, CACHE_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Common files
TRANSACTIONS_JSON = os.path.join(DATA_DIR, 'transactions.json')
TICKER_CACHE = os.path.join(CACHE_DIR, 'isin_ticker_cache.json')
MCAP_CACHE = os.path.join(CACHE_DIR, 'marketcap_cache.json')


# ===========================================================
# Time range
# ===========================================================

START_DATE = '2017-01-01'
END_DATE = '2026-05-01'


# ===========================================================
# Market cap thresholds (SEK)
# ===========================================================

LARGE_CAP_THRESHOLD = 11_000_000_000  # ~1B EUR
MID_CAP_THRESHOLD = 1_700_000_000     # ~150M EUR


# ===========================================================
# Trading costs (Avanza retail)
# ===========================================================

COMMISSION = 0.0025  # 0.25% one side


# ===========================================================
# Common signal parameters
# ===========================================================

HOLDING_DAYS = 90
TARGET_RETURN = 0.15
MIN_AMOUNT_SEK = 500_000
MIN_SINGLE_TRADE_SEK = 5_000_000
CLUSTER_WINDOW_DAYS = 14
MIN_INSIDERS_IN_CLUSTER = 2
