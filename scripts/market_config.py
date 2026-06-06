"""
標的市場設定載入器
==================
從專案根目錄 symbol_config.py 讀取 ACTIVE_SYMBOL，
並提供各標的的 yfinance 代號、手續費模型、預設資金等設定。
"""
from __future__ import annotations

import os
import sys
from typing import Any

import backtrader as bt
import pandas as pd
import yfinance as yf

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from symbol_config import ACTIVE_SYMBOL as _ACTIVE_SYMBOL

DATA_DIR = os.path.join(ROOT_DIR, "data")


def normalize_symbol(symbol: str) -> str:
    return symbol.upper().strip()

# ---------------------------------------------------------------------------
# 標的預設參數（新增標的時在此擴充）
# ---------------------------------------------------------------------------
SYMBOL_PRESETS: dict[str, dict[str, Any]] = {
    "0050": {
        "market": "tw_stock",
        "display_name": "元大台灣50",
        "yfinance_ticker": "0050.TW",
        "currency_label": "TWD",
        "initial_cash": 10_000,
        "earliest_start": None,
        "us_filter_ticker": "QQQ",
        "use_us_filter": True,
        "supports_1min": True,
        "commission": 0.001425,
        "min_comm": 1.0,
        "tax_rate": 0.001,
        "slippage": 0.001,
    },
    "00946": {
        "market": "tw_stock",
        "display_name": "群益台灣ESG低碳高息",
        "yfinance_ticker": "00946.TW",
        "currency_label": "TWD",
        "initial_cash": 10_000,
        "earliest_start": "2024-06-01",
        "us_filter_ticker": "QQQ",
        "use_us_filter": True,
        "supports_1min": True,
        "commission": 0.001425,
        "min_comm": 1.0,
        "tax_rate": 0.001,
        "slippage": 0.001,
    },
    "BTC-USD": {
        "market": "crypto",
        "display_name": "比特幣",
        "yfinance_ticker": "BTC-USD",
        "currency_label": "USD",
        "initial_cash": 10_000,
        "earliest_start": "2017-01-01",
        "us_filter_ticker": "QQQ",
        "use_us_filter": True,
        "supports_1min": False,
        "commission": 0.001,
        "min_comm": 0.0,
        "tax_rate": 0.0,
        "slippage": 0.001,
    },
    "ETH-USD": {
        "market": "crypto",
        "display_name": "乙太幣",
        "yfinance_ticker": "ETH-USD",
        "currency_label": "USD",
        "initial_cash": 10_000,
        "earliest_start": "2017-07-01",
        "us_filter_ticker": "QQQ",
        "use_us_filter": True,
        "supports_1min": False,
        "commission": 0.001,
        "min_comm": 0.0,
        "tax_rate": 0.0,
        "slippage": 0.001,
    },
}

SYMBOL_EARLIEST_START = {
    sym: cfg["earliest_start"]
    for sym, cfg in SYMBOL_PRESETS.items()
    if cfg.get("earliest_start")
}


def get_active_symbol() -> str:
    """讀取 symbol_config.py 中的 ACTIVE_SYMBOL。"""
    return normalize_symbol(_ACTIVE_SYMBOL)


def resolve_symbol(cli_symbol: str | None = None) -> str:
    """CLI --symbol 優先，否則使用 symbol_config.py 的 ACTIVE_SYMBOL。"""
    if cli_symbol:
        return normalize_symbol(cli_symbol)
    return get_active_symbol()


def get_symbol_config(symbol: str | None = None) -> dict[str, Any]:
    """取得標的完整設定；未知代號時以台股預設處理。"""
    sym = normalize_symbol(symbol or get_active_symbol())
    if sym in SYMBOL_PRESETS:
        return {"symbol": sym, **SYMBOL_PRESETS[sym]}
    # 自訂台股代號（未在預設表中）
    return {
        "symbol": sym,
        "market": "tw_stock",
        "display_name": sym,
        "yfinance_ticker": f"{sym}.TW",
        "currency_label": "TWD",
        "initial_cash": 10_000,
        "earliest_start": SYMBOL_EARLIEST_START.get(sym),
        "us_filter_ticker": "QQQ",
        "use_us_filter": True,
        "supports_1min": True,
        "commission": 0.001425,
        "min_comm": 1.0,
        "tax_rate": 0.001,
        "slippage": 0.001,
    }


def adjust_start_date(symbol: str, start: str) -> str:
    """若標的上市較晚，自動調整回測起始日。"""
    cfg = get_symbol_config(symbol)
    earliest = cfg.get("earliest_start")
    if earliest and start < earliest:
        print(f"[提示] {symbol} 可用資料較晚，起始日由 {start} 調整為 {earliest}")
        return earliest
    return start


def us_filter_csv_path(symbol: str | None = None) -> str:
    cfg = get_symbol_config(symbol)
    ticker = cfg["us_filter_ticker"]
    return os.path.join(DATA_DIR, f"{ticker}_daily.csv")


def _parse_yfinance_ohlcv(raw: pd.DataFrame, label: str) -> pd.DataFrame:
    if raw.empty:
        raise ValueError(f"{label} 數據為空，請確認代號、起始日與網路連線。")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index.name = "datetime"
    return df.dropna(subset=["close"])


def fetch_primary_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """下載主標的日K（台股 ETF 或加密貨幣）。"""
    cfg = get_symbol_config(symbol)
    ticker = cfg["yfinance_ticker"]
    print(f"[yfinance] 下載 {ticker} ({cfg['display_name']}) {start} ~ {end} ...")
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    return _parse_yfinance_ohlcv(raw, ticker)


def fetch_us_filter_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """下載美股濾網標的日K（預設 QQQ）並計算前日漲跌幅。"""
    cfg = get_symbol_config(symbol)
    ticker = cfg["us_filter_ticker"]
    print(f"[yfinance] 下載 {ticker} {start} ~ {end} ...")
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df = _parse_yfinance_ohlcv(raw, ticker)
    df["pct_change"] = df["close"].pct_change() * 100
    return df


def strip_timezone(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tzinfo is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def configure_cerebro(cerebro: bt.Cerebro, symbol: str, initial_cash: float) -> bt.Cerebro:
    """依標的市場類型設定手續費、滑價與部位計算器。"""
    from strategies.tw_commission import (
        TWStockCommission,
        FixedCapitalSizer,
        CryptoCommission,
        FractionalSizer,
    )

    cfg = get_symbol_config(symbol)
    cerebro.broker.setcash(initial_cash)

    if cfg["market"] == "crypto":
        cerebro.broker.addcommissioninfo(
            CryptoCommission(commission=cfg["commission"])
        )
        cerebro.addsizer(
            FractionalSizer,
            ratio=0.95,
            max_cash=initial_cash,
            precision=6,
        )
    else:
        cerebro.broker.addcommissioninfo(
            TWStockCommission(
                commission=cfg["commission"],
                min_comm=cfg["min_comm"],
                tax_rate=cfg["tax_rate"],
            )
        )
        cerebro.addsizer(
            FixedCapitalSizer,
            ratio=0.95,
            max_cash=initial_cash,
        )

    cerebro.broker.set_slippage_perc(
        perc=cfg["slippage"],
        slip_open=True,
        slip_match=True,
    )
    return cerebro


def final_asset_label(symbol: str | None = None) -> str:
    return f"最終資產 ({get_symbol_config(symbol)['currency_label']})"
