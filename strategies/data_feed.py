"""
自訂 Backtrader DataFeed 模組
支援從本地 CSV 讀取台灣股市的 1 分K 與日K 數據，
並提供合併多個 DataFeed 的輔助函數（如同時載入 0050 1分K 與 QQQ 日K）。
"""
import os
import pandas as pd
import backtrader as bt


class TW1MinData(bt.feeds.PandasData):
    """
    台灣 1 分K DataFeed。
    從 scripts/fetch_data.py 產生的 CSV 格式讀取數據。

    CSV 欄位格式：
        datetime (index), open, high, low, close, volume
    時區：Asia/Taipei（UTC+8），Backtrader 內部轉為 UTC 處理。
    """

    params = (
        ("dtformat", "%Y-%m-%d %H:%M:%S%z"),
        ("datetime", None),  # index 即為 datetime
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),  # 無未平倉量欄位，設為 -1 讓 BT 忽略
    )


class TWDailyData(bt.feeds.PandasData):
    """
    台灣日K DataFeed。
    格式同上，但 timeframe 為日線級別。
    """

    params = (
        ("dtformat", "%Y-%m-%d"),
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
    )


class USDailyData(bt.feeds.PandasData):
    """
    美股日K DataFeed（供策略三美股聯動濾網使用）。
    從 scripts/fetch_us_data.py 產生的 CSV 讀取。

    注意：pct_change 不作為自訂 line 載入（Backtrader PandasData 自訂 line 語法複雜）。
    策略內部直接用 (close[0] / close[-1] - 1) * 100 計算前日漲跌幅，更簡潔可靠。
    """

    params = (
        ("dtformat", "%Y-%m-%d"),
        ("datetime", None),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("openinterest", -1),
    )


def load_tw_1min(data_dir: str, stock_id: str = "0050") -> TW1MinData:
    """
    從本地 CSV 載入台股 1 分K 數據並回傳 Backtrader DataFeed。

    Args:
        data_dir: CSV 檔案所在資料夾路徑
        stock_id: 股票代號（預設 "0050"）

    Returns:
        TW1MinData 實例，可直接加入 cerebro.adddata()
    """
    filepath = os.path.join(data_dir, f"{stock_id}_1min.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"找不到 {filepath}，請先執行 scripts/fetch_data.py 下載數據。"
        )

    df = pd.read_csv(filepath, index_col="datetime", parse_dates=True)
    df = df[["open", "high", "low", "close", "volume"]].dropna()

    # 若 index 含時區資訊，移除讓 Backtrader 正確處理
    if df.index.tzinfo is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    return TW1MinData(
        dataname=df,
        timeframe=bt.TimeFrame.Minutes,
        compression=1,
        name=stock_id,
    )


def load_tw_daily(data_dir: str, stock_id: str = "0050") -> TWDailyData:
    """
    從本地 CSV 載入台股日K 數據並回傳 Backtrader DataFeed。
    """
    filepath = os.path.join(data_dir, f"{stock_id}_daily.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"找不到 {filepath}，請先執行 scripts/fetch_data.py 下載數據。"
        )

    df = pd.read_csv(filepath, index_col="datetime", parse_dates=True)
    df = df[["open", "high", "low", "close", "volume"]].dropna()

    if df.index.tzinfo is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    return TWDailyData(
        dataname=df,
        timeframe=bt.TimeFrame.Days,
        compression=1,
        name=stock_id,
    )


def load_us_daily(data_dir: str, ticker: str = "QQQ") -> USDailyData:
    """
    從本地 CSV 載入美股日K 數據並回傳 Backtrader DataFeed。
    pct_change 欄位不載入 DataFeed，策略內直接計算。
    """
    filepath = os.path.join(data_dir, f"{ticker}_daily.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"找不到 {filepath}，請先執行 scripts/fetch_us_data.py 下載數據。"
        )

    df = pd.read_csv(filepath, index_col="datetime", parse_dates=True)
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])

    if df.index.tzinfo is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    return USDailyData(
        dataname=df,
        timeframe=bt.TimeFrame.Days,
        compression=1,
        name=ticker,
    )
