"""
主回測執行腳本
================
整合所有策略，進行多策略比較回測，輸出：
    1. 每個策略的績效指標表格（總報酬、年化報酬、最大回撤、勝率、夏普比）
    2. 所有策略的累積報酬率折線圖（儲存至 results/ 目錄）
    3. 每個策略的 ML 特徵矩陣 CSV（供後續 Ensemble ML 使用）

使用方式（日K模式，無需 API 即可快速驗證）：
    python run_backtest.py --mode daily --use-yfinance
    python run_backtest.py --mode daily --use-yfinance --symbol 00946 --start 2024-06-01

使用方式（1分K模式，需要先執行 scripts/fetch_data.py）：
    python run_backtest.py --mode 1min --symbol 00946

參數說明：
    --symbol        台股 ETF 代號（預設 0050）
    --mode          回測時間框架，"daily" 或 "1min"（預設 daily）
    --use-yfinance  使用 yfinance 抓取日K數據（僅限 daily 模式，無需 Shioaji 帳號）
    --initial-cash  初始資金（預設 10000，即 1 萬台幣）
    --start         回測起始日期，格式 YYYY-MM-DD（預設 3 年前）
    --end           回測結束日期，格式 YYYY-MM-DD（預設今天）
"""
import os
import sys
import argparse
import math
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 無 GUI 環境下也能儲存圖檔
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import backtrader as bt
import yfinance as yf

# --- 引入自訂模組 ---
sys.path.insert(0, os.path.dirname(__file__))
from scripts.chart_style import apply_chinese_style
apply_chinese_style()
from strategies.data_feed import load_tw_daily, load_us_daily, TWDailyData, USDailyData
from scripts.market_config import (
    resolve_symbol,
    get_symbol_config,
    adjust_start_date,
    fetch_primary_daily,
    fetch_us_filter_daily,
    us_filter_csv_path,
    strip_timezone,
    configure_cerebro,
    final_asset_label,
)
from strategies.strategy_1_closing_momentum import ClosingMomentumStrategy
from strategies.strategy_2_gap_trading import GapTradingStrategy
from strategies.strategy_3_us_filter import BaselineMA20Strategy

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================
#  工具函數
# ============================================================

def tw_daily_csv_path(symbol: str) -> str:
    return os.path.join(DATA_DIR, f"{symbol}_daily.csv")


def tw_1min_csv_path(symbol: str) -> str:
    return os.path.join(DATA_DIR, f"{symbol}_1min.csv")


def fetch_tw_etf_from_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    """向後相容別名，實際邏輯見 scripts/market_config.py"""
    return fetch_primary_daily(symbol, start, end)


def fetch_0050_from_yfinance(start: str, end: str) -> pd.DataFrame:
    """向後相容別名"""
    return fetch_primary_daily("0050", start, end)


def fetch_qqq_from_yfinance(start: str, end: str) -> pd.DataFrame:
    """向後相容別名"""
    return fetch_us_filter_daily("0050", start, end)


def make_bt_daily_feed(df: pd.DataFrame, name: str) -> TWDailyData:
    """將 DataFrame 轉為 Backtrader 日K DataFeed"""
    df = df.copy()
    if df.index.tzinfo is not None:
        df.index = df.index.tz_localize(None)
    return TWDailyData(
        dataname=df,
        timeframe=bt.TimeFrame.Days,
        compression=1,
        name=name,
    )


def make_bt_us_feed(df: pd.DataFrame, name: str) -> USDailyData:
    """將 DataFrame 轉為 Backtrader 美股 DataFeed（標準 OHLCV，pct_change 由策略內計算）"""
    df = df[["open", "high", "low", "close", "volume"]].copy()
    if df.index.tzinfo is not None:
        df.index = df.index.tz_localize(None)
    return USDailyData(
        dataname=df,
        timeframe=bt.TimeFrame.Days,
        compression=1,
        name=name,
    )


def setup_cerebro(initial_cash: float = 10000.0, symbol: str = "0050") -> bt.Cerebro:
    """建立並設定 Cerebro 引擎（依標的市場自動選擇手續費與部位計算）。"""
    cerebro = bt.Cerebro()
    configure_cerebro(cerebro, symbol, initial_cash)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.02)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="time_return")
    return cerebro


def extract_metrics(strategy, initial_cash: float, symbol: str = "0050") -> dict:
    """從 Backtrader 策略執行結果提取績效指標"""
    sharpe_analysis = strategy.analyzers.sharpe.get_analysis()
    dd_analysis = strategy.analyzers.drawdown.get_analysis()
    trade_analysis = strategy.analyzers.trades.get_analysis()
    returns_analysis = strategy.analyzers.returns.get_analysis()

    total_trades = trade_analysis.get("total", {}).get("closed", 0)
    won_trades = trade_analysis.get("won", {}).get("total", 0)
    win_rate = (won_trades / total_trades * 100) if total_trades > 0 else 0.0

    final_value = strategy.broker.getvalue()
    total_return = (final_value - initial_cash) / initial_cash * 100

    return {
        final_asset_label(symbol): f"{final_value:.2f}",
        "總報酬率 (%)": f"{total_return:.2f}",
        "年化報酬率 (%)": f"{returns_analysis.get('rnorm100', 0.0):.2f}",
        "最大回撤 (%)": f"{dd_analysis.get('max', {}).get('drawdown', 0.0):.2f}",
        "夏普比率": f"{sharpe_analysis.get('sharperatio', 0.0) or 0.0:.3f}",
        "總交易次數": total_trades,
        "勝率 (%)": f"{win_rate:.2f}",
    }


def run_strategy(
    strategy_class,
    strategy_name: str,
    tw_df: pd.DataFrame,
    us_df: pd.DataFrame,
    strategy_kwargs: dict,
    initial_cash: float,
    symbol: str = "0050",
) -> tuple:
    """
    執行單一策略回測。每次傳入原始 DataFrame，在函數內建立全新的 DataFeed，
    避免 Backtrader DataFeed 物件不能重複使用的問題。

    Args:
        strategy_class: 策略類別
        strategy_name: 策略名稱（用於顯示）
        tw_df: 台股 DataFrame（含 open/high/low/close/volume）
        us_df: 美股 DataFrame（含 open/high/low/close/volume/pct_change）
        strategy_kwargs: 策略參數字典
        initial_cash: 初始資金

    Returns:
        (metrics_dict, time_return_dict, strategy_instance)
    """
    print(f"\n{'='*50}")
    print(f"  執行策略：{strategy_name}")
    print(f"{'='*50}")

    cerebro = setup_cerebro(initial_cash, symbol=symbol)

    # 每次建立全新的 DataFeed（Backtrader 不允許重複 adddata 同一物件）
    tw_feed = make_bt_daily_feed(tw_df, symbol)
    cerebro.adddata(tw_feed)

    # 若策略需要美股聯動濾網，加入第二個 DataFeed
    if us_df is not None and strategy_kwargs.get("use_us_filter", False):
        us_feed = make_bt_us_feed(us_df, "QQQ")
        cerebro.adddata(us_feed)

    cerebro.addstrategy(strategy_class, **strategy_kwargs)

    results = cerebro.run()
    strat = results[0]

    metrics = extract_metrics(strat, initial_cash, symbol=symbol)
    time_return = strat.analyzers.time_return.get_analysis()

    print(f"  [{strategy_name}] 總報酬率: {metrics['總報酬率 (%)']}%  "
          f"勝率: {metrics['勝率 (%)']}%  夏普: {metrics['夏普比率']}")

    return metrics, time_return, strat


def build_cumulative_returns(time_return_dict: dict) -> pd.Series:
    """將 Backtrader 的 TimeReturn 分析器結果轉為累積報酬率 Series"""
    if not time_return_dict:
        return pd.Series(dtype=float)
    sr = pd.Series(time_return_dict).sort_index()
    cum = (1 + sr).cumprod()
    return cum


# ============================================================
#  比較圖表繪製
# ============================================================

def plot_comparison(cumulative_dict: dict, initial_cash: float, save_path: str,
                    symbol: str = "0050"):
    """
    繪製所有策略的累積報酬率比較折線圖。

    Args:
        cumulative_dict: {策略名稱: pd.Series（累積報酬率）}
        initial_cash: 初始資金（用於標題顯示）
        save_path: 圖片儲存路徑
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(
        f"{symbol} ETF 多策略回測比較（初始資金 NT${initial_cash:,.0f}）",
        fontsize=14, fontweight="bold"
    )

    ax1 = axes[0]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#607D8B"]
    for i, (name, cum_series) in enumerate(cumulative_dict.items()):
        if cum_series.empty:
            continue
        color = colors[i % len(colors)]
        ax1.plot(cum_series.index, cum_series.values, label=name, color=color, linewidth=2)

    ax1.axhline(y=1.0, color="black", linestyle="--", alpha=0.3, linewidth=1)
    ax1.set_ylabel("累積報酬率（1.0 = 起始）")
    ax1.set_title("累積報酬率走勢比較")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)

    # 下半部：回撤圖
    ax2 = axes[1]
    for i, (name, cum_series) in enumerate(cumulative_dict.items()):
        if cum_series.empty:
            continue
        color = colors[i % len(colors)]
        rolling_max = cum_series.cummax()
        drawdown = (cum_series - rolling_max) / rolling_max * 100
        ax2.fill_between(
            drawdown.index, drawdown.values, 0,
            alpha=0.3, color=color, label=f"{name} 回撤"
        )
        ax2.plot(drawdown.index, drawdown.values, color=color, linewidth=1, alpha=0.7)

    ax2.set_ylabel("回撤幅度 (%)")
    ax2.set_title("策略回撤比較")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n[圖表] 已儲存至 {save_path}")
    plt.close()


def print_metrics_table(all_metrics: dict):
    """在終端機以表格形式輸出所有策略的績效指標"""
    print("\n" + "=" * 80)
    print("  策略績效比較報告")
    print("=" * 80)

    metrics_df = pd.DataFrame(all_metrics).T
    print(metrics_df.to_string())
    print("=" * 80)


def save_feature_log(strategy_instances: dict):
    """
    將各策略記錄的特徵日誌儲存為 CSV（供 ML 特徵工程使用）。
    """
    for name, strat in strategy_instances.items():
        if hasattr(strat, "feature_log") and strat.feature_log:
            df = pd.DataFrame(strat.feature_log)
            filepath = os.path.join(RESULTS_DIR, f"features_{name.replace(' ', '_')}.csv")
            df.to_csv(filepath, index=False)
            print(f"[ML特徵] {name} 的特徵矩陣已儲存至 {filepath}，共 {len(df)} 筆")


# ============================================================
#  主程式
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="台股 ETF 短線量化回測")
    parser.add_argument("--symbol", default=None,
                        help="標的代號（預設讀取 symbol_config.py 的 ACTIVE_SYMBOL）")
    parser.add_argument("--mode", default="daily", choices=["daily", "1min"],
                        help="回測時間框架（daily / 1min）")
    parser.add_argument("--use-yfinance", action="store_true",
                        help="使用 yfinance 下載日K數據（daily 模式才有效）")
    parser.add_argument("--initial-cash", type=float, default=10000.0,
                        help="初始資金（元，預設 10000）")
    parser.add_argument("--start", type=str,
                        default=(datetime.today() - timedelta(days=365 * 3)).strftime("%Y-%m-%d"),
                        help="回測起始日期")
    parser.add_argument("--end", type=str,
                        default=datetime.today().strftime("%Y-%m-%d"),
                        help="回測結束日期")
    args = parser.parse_args()
    symbol = resolve_symbol(args.symbol)
    cfg = get_symbol_config(symbol)

    if args.mode == "1min" and not cfg.get("supports_1min", True):
        raise ValueError(
            f"{symbol} 不支援 1 分K 模式，請改用 --mode daily --use-yfinance"
        )

    start = adjust_start_date(symbol, args.start)
    cash = args.initial_cash if args.initial_cash != 10000.0 else cfg["initial_cash"]

    print(f"\n[設定] 標的={symbol}（{cfg['display_name']}）, 市場={cfg['market']}, "
          f"模式={args.mode}, 資金={cfg['currency_label']}${cash:,.0f}, "
          f"期間={start} ~ {args.end}")

    # ---- 載入數據（統一保存為 DataFrame，每個策略回測時再建立 DataFeed）----
    if args.mode == "daily":
        if args.use_yfinance:
            df_tw = fetch_primary_daily(symbol, start, args.end)
            df_us = fetch_us_filter_daily(symbol, start, args.end)
            df_tw.to_csv(tw_daily_csv_path(symbol))
            df_us.to_csv(us_filter_csv_path(symbol))
        else:
            daily_path = tw_daily_csv_path(symbol)
            us_path = us_filter_csv_path(symbol)
            if not os.path.exists(daily_path):
                raise FileNotFoundError(
                    f"找不到 {daily_path}，請先執行：\n"
                    f"  python run_backtest.py --mode daily --use-yfinance --symbol {symbol}"
                )
            df_tw = pd.read_csv(daily_path, index_col="datetime", parse_dates=True)
            df_us = pd.read_csv(us_path, index_col="datetime", parse_dates=True)
    else:
        min_path = tw_1min_csv_path(symbol)
        if not os.path.exists(min_path):
            raise FileNotFoundError(
                f"找不到 {min_path}，請先執行：\n"
                f"  python scripts/fetch_data.py --symbol {symbol}"
            )
        df_tw = pd.read_csv(min_path, index_col="datetime", parse_dates=True)
        df_us = pd.read_csv(
            us_filter_csv_path(symbol),
            index_col="datetime", parse_dates=True
        )

    df_tw = strip_timezone(df_tw)
    df_us = strip_timezone(df_us)

    # ---- 定義各策略設定 ----
    # 每個 tuple：(策略類別, 策略名稱, 策略參數)
    strategy_configs = [
        (
            BaselineMA20Strategy,
            "基準：20MA無濾網",
            {"ma_period": 20, "use_us_filter": False},
        ),
        (
            BaselineMA20Strategy,
            "策略三：20MA+美股濾網",
            {"ma_period": 20, "use_us_filter": True},
        ),
        (
            BaselineMA20Strategy,
            "組合：20MA+美股+尾盤",
            {
                "ma_period": 20,
                "use_us_filter": True,
                "closing_boost": True,
                "close_pct": 0.90,
            },
        ),
        (
            ClosingMomentumStrategy,
            "策略一：尾盤動能",
            {"mode": "daily", "use_us_filter": False},  # 日K降級模式
        ),
        (
            GapTradingStrategy,
            "策略二：順勢跳空",
            {"gap_mode": "continuation", "mode": "daily"},
        ),
        (
            GapTradingStrategy,
            "策略二：逆勢回補",
            {"gap_mode": "fill", "mode": "daily"},
        ),
    ]

    # ---- 執行所有策略 ----
    all_metrics = {}
    all_cumulative = {}
    all_strategy_instances = {}

    for strategy_class, strategy_name, strategy_kwargs in strategy_configs:
        try:
            metrics, time_return, strat = run_strategy(
                strategy_class=strategy_class,
                strategy_name=strategy_name,
                tw_df=df_tw,
                us_df=df_us,
                strategy_kwargs=strategy_kwargs,
                initial_cash=cash,
                symbol=symbol,
            )
            all_metrics[strategy_name] = metrics
            cum = build_cumulative_returns(time_return)
            if not cum.empty:
                all_cumulative[strategy_name] = cum
            all_strategy_instances[strategy_name] = strat
        except Exception as e:
            print(f"[ERROR] {strategy_name} 執行失敗：{e}")
            import traceback
            traceback.print_exc()

    if not all_metrics:
        print("[ERROR] 所有策略均執行失敗，請檢查數據與設定。")
        return

    # ---- 輸出績效表格 ----
    print_metrics_table(all_metrics)

    # ---- 儲存績效 CSV ----
    metrics_path = os.path.join(RESULTS_DIR, f"performance_summary_{symbol}.csv")
    pd.DataFrame(all_metrics).T.to_csv(metrics_path)
    print(f"\n[報表] 績效摘要已儲存至 {metrics_path}")

    # ---- 繪製比較圖 ----
    chart_path = os.path.join(RESULTS_DIR, f"strategy_comparison_{symbol}.png")
    if all_cumulative:
        plot_comparison(all_cumulative, cash, chart_path, symbol=symbol)

    # ---- 儲存 ML 特徵矩陣 ----
    save_feature_log(all_strategy_instances)

    print("\n回測完成！結果儲存在 results/ 目錄。")


if __name__ == "__main__":
    main()
