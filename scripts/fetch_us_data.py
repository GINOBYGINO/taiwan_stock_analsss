"""
美股數據獲取腳本（策略三：美股聯動濾網使用）
使用 yfinance 免費抓取 QQQ（那斯達克100）與 SMH（半導體）ETF 的日K數據。

無需帳號，可直接執行。
"""
import os
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)


def fetch_us_daily(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    使用 yfinance 下載美股日K數據。

    Args:
        ticker: 美股代號（如 "QQQ", "SMH"）
        start_date: 起始日期 "YYYY-MM-DD"
        end_date: 結束日期 "YYYY-MM-DD"

    Returns:
        包含 open/high/low/close/volume 與 pct_change 欄位的 DataFrame
    """
    print(f"[yfinance] 下載 {ticker} {start_date} ~ {end_date} ...")
    raw = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)

    if raw.empty:
        raise ValueError(f"未取得 {ticker} 數據，請確認代號與網路連線。")

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index.name = "datetime"

    # 計算前日漲跌幅（百分比），作為策略三的核心特徵
    df["pct_change"] = df["close"].pct_change() * 100

    df = df.dropna(subset=["close"])
    return df


def main():
    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

    tickers = ["QQQ", "SMH"]
    for ticker in tickers:
        df = fetch_us_daily(ticker, start_date, end_date)
        filepath = os.path.join(DATA_DIR, f"{ticker}_daily.csv")
        df.to_csv(filepath)
        print(f"[儲存] {ticker} 已儲存至 {filepath}，共 {len(df)} 筆")

    print("\n美股數據下載完成！")


if __name__ == "__main__":
    main()
