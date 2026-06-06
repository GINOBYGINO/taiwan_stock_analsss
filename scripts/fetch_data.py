"""
Shioaji API 數據獲取腳本
用途：抓取台灣 ETF 的 1 分K / 日K 歷史數據，並儲存為本地 CSV 供回測使用。

使用前請先：
1. 複製 .env.example 為 .env，填入你的永豐金 API 憑證
2. 確保已在永豐金 API 申請開通歷史數據下載權限

執行方式：
    python scripts/fetch_data.py
    python scripts/fetch_data.py --symbol 00946
"""
import argparse
import os
import sys
import time
import shioaji as sj
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.market_config import resolve_symbol, get_symbol_config, adjust_start_date

load_dotenv()

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# 較新上市 ETF 的建議日K起始日
SYMBOL_EARLIEST_START = {
    "00946": "2024-06-01",
}


def login_shioaji() -> sj.Shioaji:
    """登入永豐金 Shioaji API"""
    api = sj.Shioaji()
    api.login(
        api_key=os.getenv("SHIOAJI_API_KEY"),
        secret_key=os.getenv("SHIOAJI_SECRET_KEY"),
    )
    print(f"[Shioaji] 登入成功")
    return api


def fetch_1min_kbars(
    api: sj.Shioaji,
    stock_id: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    抓取指定期間的 1 分K數據。
    Shioaji 單次查詢有日期範圍限制，此函式會分批分段查詢再合併。

    Args:
        api: 已登入的 Shioaji 實例
        stock_id: 股票代號（如 "0050"）
        start_date: 起始日期，格式 "YYYY-MM-DD"
        end_date: 結束日期，格式 "YYYY-MM-DD"

    Returns:
        包含 open/high/low/close/volume 的 DataFrame，index 為 DatetimeIndex（台灣時區）
    """
    contract = api.Contracts.ETFs[stock_id]
    if contract is None:
        # 若不在 ETF 列表，嘗試從股票尋找
        contract = api.Contracts.Stocks[stock_id]

    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    all_kbars = []
    current = start_dt

    # Shioaji 建議每次查詢不超過 30 天，分批處理
    batch_days = 30
    while current < end_dt:
        batch_end = min(current + timedelta(days=batch_days), end_dt)
        print(f"[fetch] 下載 {current.strftime('%Y-%m-%d')} ~ {batch_end.strftime('%Y-%m-%d')} ...")
        try:
            kbars = api.kbars(
                contract=contract,
                start=current.strftime("%Y-%m-%d"),
                end=batch_end.strftime("%Y-%m-%d"),
                timeframe=sj.constant.Exchange.TSE,  # 使用分K需透過 kbars 的 timeframe 參數
            )
            df_batch = pd.DataFrame({**kbars})
            all_kbars.append(df_batch)
        except Exception as e:
            print(f"[WARNING] 下載失敗 ({current.strftime('%Y-%m-%d')}): {e}")
        current = batch_end + timedelta(days=1)
        time.sleep(0.5)  # 避免 API 限流

    if not all_kbars:
        raise ValueError("未取得任何數據，請確認帳號權限與日期範圍。")

    df = pd.concat(all_kbars, ignore_index=True)

    # 統一整理 columns 與 index
    df = df.rename(columns={
        "ts": "datetime",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    # 將時間欄位轉為 datetime 並設為 index
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
        df.index = df.index.tz_localize("Asia/Taipei") if df.index.tzinfo is None else df.index

    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df = df.drop_duplicates()

    # 過濾非交易時段（台股盤中 09:00 ~ 13:30）
    df = df.between_time("09:00", "13:30")

    return df


def fetch_daily_kbars(
    api: sj.Shioaji,
    stock_id: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    抓取日K數據，作為回測的備用資料集（低需求時使用）。
    """
    contract = api.Contracts.ETFs.get(stock_id) or api.Contracts.Stocks[stock_id]
    kbars = api.kbars(
        contract=contract,
        start=start_date,
        end=end_date,
    )
    df = pd.DataFrame({**kbars})
    df = df.rename(columns={"ts": "datetime", "Open": "open", "High": "high",
                             "Low": "low", "Close": "close", "Volume": "volume"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    return df


def save_to_csv(df: pd.DataFrame, filename: str) -> str:
    """將 DataFrame 儲存為 CSV，並回傳檔案路徑。"""
    filepath = os.path.join(DATA_DIR, filename)
    df.to_csv(filepath)
    print(f"[儲存] 已儲存至 {filepath}，共 {len(df)} 筆")
    return filepath


def main():
    """主程式：登入、抓取數據、儲存。"""
    parser = argparse.ArgumentParser(description="Shioaji ETF 數據下載")
    parser.add_argument("--symbol", default=None, help="標的代號（預設讀取 symbol_config.py）")
    args = parser.parse_args()
    stock_id = resolve_symbol(args.symbol)
    cfg = get_symbol_config(stock_id)
    if cfg["market"] == "crypto":
        raise ValueError(
            f"{stock_id} 為加密貨幣，請改用：\n"
            f"  python run_backtest.py --mode daily --use-yfinance --symbol {stock_id}"
        )

    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date_1min = (datetime.today() - timedelta(days=180)).strftime("%Y-%m-%d")
    start_date_daily = (datetime.today() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    start_date_daily = adjust_start_date(stock_id, start_date_daily)
    start_date_1min = adjust_start_date(stock_id, start_date_1min)

    api = login_shioaji()

    try:
        # 抓取 1 分K（近 6 個月）
        print(f"\n== 開始抓取 {stock_id} 1分K 數據 ==")
        df_1min = fetch_1min_kbars(api, stock_id, start_date_1min, end_date)
        save_to_csv(df_1min, f"{stock_id}_1min.csv")

        # 抓取日K
        print(f"\n== 開始抓取 {stock_id} 日K 數據 ==")
        df_daily = fetch_daily_kbars(api, stock_id, start_date_daily, end_date)
        save_to_csv(df_daily, f"{stock_id}_daily.csv")

        print("\n所有數據下載完成！")
    finally:
        api.logout()


if __name__ == "__main__":
    main()
