"""
ML 訓練資料集建立腳本（特徵工程 + Meta-Labeling）
=========================================================
執行此腳本會：
1. 讀取 data/0050_daily.csv 與 data/QQQ_daily.csv
2. 計算技術指標作為 Features（RSI, ATR, 成交量比值, 乖離率等）
3. 執行策略三（20MA+美股濾網）的 Backtrader 回測，取得每筆交易的損益標籤
4. 將特徵與標籤對齊合併，產出 data/ml_dataset.csv

輸出的 ml_dataset.csv 只包含「策略有產生買進訊號」的日期，
每一列代表一次交易機會，欄位包含進場當下的市場狀態（Features）
與最終損益正負（Label: 1=獲利, 0=虧損）。

執行方式：
    python scripts/build_ml_dataset.py
    python scripts/build_ml_dataset.py --symbol 00946
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

# 讓腳本可以引用上層目錄的 strategies 模組
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.symbol_paths import DATA_DIR, ml_dataset_csv, tw_daily_csv
from scripts.market_config import (
    resolve_symbol,
    get_symbol_config,
    us_filter_csv_path,
    strip_timezone,
    configure_cerebro,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# ============================================================
#  技術指標計算（純 pandas 實作，不依賴 TA-Lib 或 pandas-ta）
# ============================================================

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI（與 TradingView / TA-Lib 結果一致）"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR（真實波動幅度）"""
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def build_features(df_tw: pd.DataFrame, df_us: pd.DataFrame) -> pd.DataFrame:
    """
    從台股與美股日K DataFrame 計算所有技術指標特徵。

    Args:
        df_tw: 台股 0050 日K（open/high/low/close/volume）
        df_us: 美股 QQQ 日K（close）

    Returns:
        包含所有特徵欄位的 DataFrame，index 為日期（只含台股交易日）
    """
    feat = df_tw[["open", "high", "low", "close", "volume"]].copy()

    # --- 均線與乖離率 ---
    feat["ma20"] = feat["close"].rolling(20).mean()
    feat["ma60"] = feat["close"].rolling(60).mean()
    # 收盤對 20MA 的偏離程度（正值 = 在均線之上）
    feat["close_vs_ma20"] = feat["close"] / feat["ma20"] - 1
    # 收盤對 60MA 的偏離程度（中期趨勢）
    feat["close_vs_ma60"] = feat["close"] / feat["ma60"] - 1
    # 今日收盤 / 今日高點（尾盤強度）
    feat["close_vs_high"] = feat["close"] / feat["high"]

    # --- 動能與振幅 ---
    feat["rsi14"] = calc_rsi(feat["close"], 14)
    feat["atr14"] = calc_atr(feat["high"], feat["low"], feat["close"], 14)
    # ATR 標準化（波動率相對於價格的比例）
    feat["atr14_pct"] = feat["atr14"] / feat["close"]
    # 今日漲跌幅
    feat["daily_return"] = feat["close"].pct_change() * 100
    # 昨日漲跌幅（動能延續）
    feat["prev_return"] = feat["daily_return"].shift(1)

    # --- 成交量特徵 ---
    vol_ma5 = feat["volume"].rolling(5).mean()
    vol_ma20 = feat["volume"].rolling(20).mean()
    feat["vol_ratio5"] = feat["volume"] / vol_ma5     # 今日量 / 5日均量
    feat["vol_ratio20"] = feat["volume"] / vol_ma20   # 今日量 / 20日均量

    # --- 跳空特徵 ---
    feat["gap_pct"] = (feat["open"] - feat["close"].shift(1)) / feat["close"].shift(1) * 100
    # 跳空幅度相對於 ATR（策略二的核心概念）
    feat["gap_atr_ratio"] = (feat["open"] - feat["close"].shift(1)) / feat["atr14"]

    # --- 趨勢強度特徵 ---
    # 今日收盤是否高於 5 日前收盤（短期上升趨勢）
    feat["price_vs_5d_ago"] = feat["close"] / feat["close"].shift(5) - 1
    # 布林通道寬度（相對波動性）
    rolling_std = feat["close"].rolling(20).std()
    feat["bb_width"] = (2 * rolling_std) / feat["ma20"]

    # --- 美股聯動特徵 ---
    # 將美股 QQQ 對齊台股交易日（美股可能有台灣沒有的假日，需向前填充）
    us_close = df_us["close"].reindex(feat.index, method="ffill")
    feat["qqq_return"] = us_close.pct_change() * 100        # 美股當日漲跌幅
    feat["qqq_prev_return"] = feat["qqq_return"].shift(1)   # 美股前日漲跌幅（進場時已知）
    # 台美相對強弱（今日台股漲跌 - 昨日美股漲跌）
    feat["tw_vs_us"] = feat["daily_return"] - feat["qqq_prev_return"]

    return feat


# ============================================================
#  Meta-Labeling：執行 Backtrader 回測取得交易標籤
# ============================================================

def get_trade_labels(df_tw: pd.DataFrame, df_us: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    執行策略三（20MA+美股濾網）的 Backtrader 回測，
    擷取每筆交易的進場日期與最終損益（pnlcomm），
    回傳包含 entry_date 與 label 的 DataFrame。

    label = 1 → 此次交易淨利 > 0（獲利）
    label = 0 → 此次交易淨利 <= 0（虧損或平手）
    """
    import backtrader as bt
    from strategies.data_feed import TWDailyData, USDailyData

    class LabelingStrategy(bt.Strategy):
        """專門用於收集交易標籤的策略，邏輯與策略三完全一致。"""
        params = (
            ("ma_period", 20),
            ("us_gain_limit", 1.5),
            ("us_loss_limit", -3.0),
            ("max_hold_days", 2),
        )

        def __init__(self):
            self.order = None
            self.entry_bar = 0
            self.entry_date = None
            self.ma20 = bt.indicators.SMA(self.data.close, period=self.p.ma_period)
            self.labels = []  # [(entry_date, pnlcomm), ...]

        def notify_order(self, order):
            if order.status in [order.Submitted, order.Accepted]:
                return
            if order.status == order.Completed:
                if order.isbuy():
                    self.entry_bar = len(self)
                    self.entry_date = self.data.datetime.date(0).isoformat()
            self.order = None

        def notify_trade(self, trade):
            if trade.isclosed:
                self.labels.append({
                    "entry_date": self.entry_date,
                    "pnlcomm": trade.pnlcomm,
                    "label": 1 if trade.pnlcomm > 0 else 0,
                })

        def next(self):
            if self.order:
                return
            if self.position:
                if len(self) - self.entry_bar >= self.p.max_hold_days:
                    self.order = self.close()
                return
            if len(self) <= self.p.ma_period:
                return
            if self.data.close[0] <= self.ma20[0]:
                return

            if len(self.datas) > 1:
                us = self.datas[1]
                try:
                    us_pct = (us.close[0] / us.close[-1] - 1) * 100 if us.close[-1] > 0 else 0.0
                except Exception:
                    us_pct = 0.0
                if us_pct > self.p.us_gain_limit or us_pct < self.p.us_loss_limit:
                    return

            self.order = self.buy()

    # 準備 DataFeed
    def _make_feed(df, cls):
        d = df.copy()
        if hasattr(d.index, "tzinfo") and d.index.tzinfo is not None:
            d.index = d.index.tz_localize(None)
        return cls(dataname=d, timeframe=bt.TimeFrame.Days, compression=1)

    tw_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df_tw.columns]
    us_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df_us.columns]

    cfg = get_symbol_config(symbol)
    initial_cash = cfg["initial_cash"]
    cerebro = bt.Cerebro()
    configure_cerebro(cerebro, symbol, initial_cash)

    cerebro.adddata(_make_feed(df_tw[tw_cols], TWDailyData))
    cerebro.adddata(_make_feed(df_us[us_cols], USDailyData))
    cerebro.addstrategy(LabelingStrategy)

    result = cerebro.run()
    labels_df = pd.DataFrame(result[0].labels)

    if labels_df.empty:
        raise ValueError("回測未產生任何交易，請確認數據範圍是否正確。")

    labels_df["entry_date"] = pd.to_datetime(labels_df["entry_date"])
    labels_df = labels_df.set_index("entry_date")
    print(f"[標籤] 共 {len(labels_df)} 筆交易，"
          f"獲利 {labels_df['label'].sum()} 筆，"
          f"虧損 {(labels_df['label'] == 0).sum()} 筆，"
          f"勝率 {labels_df['label'].mean() * 100:.1f}%")
    return labels_df


# ============================================================
#  主程式：合併特徵與標籤
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="建立 ML 訓練資料集")
    parser.add_argument("--symbol", default=None,
                        help="標的代號（預設讀取 symbol_config.py 的 ACTIVE_SYMBOL）")
    args = parser.parse_args()
    symbol = resolve_symbol(args.symbol)
    cfg = get_symbol_config(symbol)

    print("=" * 60)
    print(f"  ML 訓練資料集建立中（{symbol} - {cfg['display_name']}）...")
    print("=" * 60)

    # 讀取原始數據
    tw_path = tw_daily_csv(symbol)
    us_path = us_filter_csv_path(symbol)

    for p in [tw_path, us_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"找不到 {p}，請先執行以下指令下載數據：\n"
                f"  python run_backtest.py --mode daily --use-yfinance --symbol {symbol}"
            )

    df_tw = strip_timezone(pd.read_csv(tw_path, index_col="datetime", parse_dates=True))
    df_us = strip_timezone(pd.read_csv(us_path, index_col="datetime", parse_dates=True))

    print(f"[數據] {symbol} 日K：{len(df_tw)} 筆 ({df_tw.index[0].date()} ~ {df_tw.index[-1].date()})")
    print(f"[數據] {cfg['us_filter_ticker']} 日K：{len(df_us)} 筆")

    # 計算特徵
    print("\n[特徵工程] 計算技術指標...")
    features = build_features(df_tw, df_us)
    print(f"  已計算 {len([c for c in features.columns if c not in df_tw.columns])} 個特徵")

    # 執行回測取得標籤
    print("\n[Meta-Labeling] 執行 Backtrader 回測取得交易標籤...")
    labels = get_trade_labels(df_tw, df_us, symbol)

    # 合併特徵與標籤（只保留有產生交易的日期）
    feature_cols = [
        "close", "ma20", "close_vs_ma20", "close_vs_ma60",
        "close_vs_high", "rsi14", "atr14_pct",
        "daily_return", "prev_return",
        "vol_ratio5", "vol_ratio20",
        "gap_pct", "gap_atr_ratio",
        "price_vs_5d_ago", "bb_width",
        "qqq_prev_return", "tw_vs_us",
    ]
    feat_subset = features[feature_cols].copy()

    # 對齊：以 labels 的 entry_date 為主，從 features 取對應當天的特徵
    ml_data = labels.join(feat_subset, how="left")
    ml_data = ml_data.dropna()

    print(f"\n[資料集] 最終 ML 資料集：{len(ml_data)} 筆（含 {len(feature_cols)} 個特徵 + label）")
    print(f"  特徵欄位：{feature_cols}")

    # 儲存
    out_path = ml_dataset_csv(symbol)
    ml_data.to_csv(out_path)
    print(f"\n[儲存] 已儲存至 {out_path}")

    # 簡單統計
    print("\n[特徵統計摘要]")
    print(ml_data[feature_cols].describe().round(4).to_string())

    return ml_data


if __name__ == "__main__":
    main()
