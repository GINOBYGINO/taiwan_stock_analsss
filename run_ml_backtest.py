"""
ML Meta-Labeling 比較回測腳本
================================
比較三個策略在相同測試期間（後 20% 資料）的表現：
    1. Buy & Hold（0050 純持有基準）
    2. 策略三：20MA + 美股濾網（無 ML）
    3. 策略四：20MA + 美股濾網 + ML 濾網

重要：此腳本的回測期間設定為「ML 模型的測試集期間」，
      確保比較的是在 ML 從未見過的資料上，濾網是否真正有效。

輸出至 results/：
    - ml_comparison.png         → 三策略累積報酬率 + 回撤圖
    - ml_performance_report.csv → 績效指標對比表
    - ml_decision_log.csv       → ML 每次決策記錄（機率值）

執行方式：
    python run_ml_backtest.py
    python run_ml_backtest.py --symbol 00946
    python run_ml_backtest.py --use-yfinance --symbol 00946 --start 2024-06-01
"""
import os
import sys
import argparse
import pickle
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import backtrader as bt
import yfinance as yf

sys.path.insert(0, os.path.dirname(__file__))
from scripts.chart_style import apply_chinese_style
apply_chinese_style()
from strategies.data_feed import TWDailyData, USDailyData
from strategies.strategy_3_us_filter import BaselineMA20Strategy
from strategies.strategy_4_ml_filter import MLFilterStrategy
from scripts.symbol_paths import (
    DATA_DIR, RESULTS_DIR, MODELS_DIR,
    ml_dataset_csv, ml_model_pkl, tw_daily_csv,
)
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

os.makedirs(RESULTS_DIR, exist_ok=True)

INITIAL_CASH = 10000.0


# ============================================================
#  輔助函數（部分與 run_backtest.py 相同）
# ============================================================

def load_dataframes(symbol: str):
    """讀取本地 CSV 並回傳 DataFrame"""
    tw_path = tw_daily_csv(symbol)
    us_path = us_filter_csv_path(symbol)
    for p in [tw_path, us_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"找不到 {p}，請先執行：\n"
                f"  python run_backtest.py --mode daily --use-yfinance --symbol {symbol}"
            )
    df_tw = pd.read_csv(tw_path, index_col="datetime", parse_dates=True)
    df_us = pd.read_csv(us_path, index_col="datetime", parse_dates=True)
    return strip_timezone(df_tw), strip_timezone(df_us)


def get_test_period(df_tw: pd.DataFrame, symbol: str) -> tuple:
    """
    取得與 ML 訓練腳本一致的測試期間起訖日期（後 20% 數據中的交易日）。
    使用 ml_dataset_{symbol}.csv 的分割點來確保一致性。
    """
    dataset_path = ml_dataset_csv(symbol)
    if os.path.exists(dataset_path):
        ml_df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        ml_df = ml_df.sort_index()
        split_idx = int(len(ml_df) * 0.8)
        test_start = ml_df.index[split_idx]
        return test_start, ml_df.index[-1]
    # 退化：取最後 20% 的台股交易日
    split_idx = int(len(df_tw) * 0.8)
    return df_tw.index[split_idx], df_tw.index[-1]


def make_bt_feed(df: pd.DataFrame, cls, name: str):
    d = df.copy()
    if hasattr(d.index, "tzinfo") and d.index.tzinfo is not None:
        d.index = d.index.tz_localize(None)
    return cls(dataname=d, timeframe=bt.TimeFrame.Days, compression=1, name=name)


def setup_cerebro(symbol: str) -> bt.Cerebro:
    cerebro = bt.Cerebro()
    configure_cerebro(cerebro, symbol, INITIAL_CASH)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.02)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="time_return")
    return cerebro


def extract_metrics(strat, symbol: str) -> dict:
    sharpe = strat.analyzers.sharpe.get_analysis().get("sharperatio", 0) or 0
    dd = strat.analyzers.drawdown.get_analysis().get("max", {}).get("drawdown", 0)
    trades = strat.analyzers.trades.get_analysis()
    total_t = trades.get("total", {}).get("closed", 0)
    won_t = trades.get("won", {}).get("total", 0)
    win_rate = (won_t / total_t * 100) if total_t > 0 else 0.0
    rnorm = strat.analyzers.returns.get_analysis().get("rnorm100", 0) or 0
    final = strat.broker.getvalue()
    total_ret = (final - INITIAL_CASH) / INITIAL_CASH * 100
    return {
        final_asset_label(symbol): f"{final:.2f}",
        "總報酬率 (%)": f"{total_ret:.2f}",
        "年化報酬率 (%)": f"{rnorm:.2f}",
        "最大回撤 (%)": f"{dd:.2f}",
        "夏普比率": f"{sharpe:.3f}",
        "總交易次數": total_t,
        "勝率 (%)": f"{win_rate:.2f}",
    }


def build_cumulative(time_return: dict) -> pd.Series:
    if not time_return:
        return pd.Series(dtype=float)
    sr = pd.Series(time_return).sort_index()
    return (1 + sr).cumprod()


def compute_buyhold(df_tw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """計算 Buy & Hold 的累積報酬率（初始資金 INITIAL_CASH）"""
    mask = (df_tw.index >= start) & (df_tw.index <= end)
    prices = df_tw.loc[mask, "close"]
    ret = prices.pct_change().fillna(0)
    return (1 + ret).cumprod()


# ============================================================
#  回測執行
# ============================================================

def run_single(strategy_class, strategy_kwargs: dict,
               df_tw: pd.DataFrame, df_us: pd.DataFrame,
               start: pd.Timestamp, end: pd.Timestamp,
               symbol: str = "0050") -> tuple:
    """執行單一策略的回測，只在 [start, end] 期間進行"""
    # 過濾測試期間數據（需要保留足夠的預熱數據）
    # 預熱：往前取 120 個交易日，確保指標計算穩定
    tw_start_idx = df_tw.index.searchsorted(start)
    warmup_start = df_tw.index[max(0, tw_start_idx - 120)]

    tw_slice = df_tw.loc[warmup_start:end].copy()
    us_slice = df_us.loc[warmup_start:end].copy()

    tw_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in tw_slice.columns]
    us_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in us_slice.columns]

    cerebro = setup_cerebro(symbol)
    cerebro.adddata(make_bt_feed(tw_slice[tw_cols], TWDailyData, symbol))
    if strategy_kwargs.get("use_us_filter", True):
        cerebro.adddata(make_bt_feed(us_slice[us_cols], USDailyData, "QQQ"))
    cerebro.addstrategy(strategy_class, **strategy_kwargs)

    results = cerebro.run()
    strat = results[0]
    metrics = extract_metrics(strat, symbol)
    time_return = strat.analyzers.time_return.get_analysis()

    # 只取測試期間的 time_return（過濾掉預熱期）
    tr_filtered = {k: v for k, v in time_return.items() if pd.Timestamp(k) >= start}
    cum = build_cumulative(tr_filtered)
    return metrics, cum, strat


# ============================================================
#  繪圖
# ============================================================

def plot_comparison(cumulative_dict: dict, save_path: str,
                    test_start: pd.Timestamp, test_end: pd.Timestamp,
                    symbol: str = "0050"):
    """三策略比較圖：累積報酬率 + 回撤"""
    bh_label = f"Buy & Hold（{symbol}）"
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(
        f"{symbol} ML Meta-Labeling 效果驗證（測試期間：{test_start.date()} ~ {test_end.date()}）\n"
        f"初始資金 NT${INITIAL_CASH:,.0f}",
        fontsize=13, fontweight="bold"
    )

    colors = {
        bh_label: "#9E9E9E",
        "策略三：20MA+美股（無ML）": "#2196F3",
        "策略四：20MA+美股+ML濾網": "#E91E63",
    }
    linestyles = {
        bh_label: "--",
        "策略三：20MA+美股（無ML）": "-",
        "策略四：20MA+美股+ML濾網": "-",
    }

    ax1 = axes[0]
    for name, cum in cumulative_dict.items():
        if cum.empty:
            continue
        ax1.plot(cum.index, cum.values,
                 label=name,
                 color=colors.get(name, "gray"),
                 linestyle=linestyles.get(name, "-"),
                 linewidth=2.5 if "ML" in name else 1.8)

    ax1.axhline(y=1.0, color="black", linestyle=":", alpha=0.3)
    ax1.set_ylabel("累積報酬率（1.0 = 起始）")
    ax1.set_title("累積報酬率：加入 ML 濾網前後比較")
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)

    ax2 = axes[1]
    for name, cum in cumulative_dict.items():
        if cum.empty or name.startswith("Buy & Hold"):
            continue
        rolling_max = cum.cummax()
        dd = (cum - rolling_max) / rolling_max * 100
        color = colors.get(name, "gray")
        ax2.fill_between(dd.index, dd.values, 0, alpha=0.25, color=color)
        ax2.plot(dd.index, dd.values, color=color,
                 linewidth=1.5, label=f"{name} 回撤")

    ax2.set_ylabel("回撤幅度 (%)")
    ax2.set_title("回撤比較（ML 濾網應降低回撤深度）")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[圖表] 已儲存至 {save_path}")
    plt.close()


def print_comparison_table(all_metrics: dict):
    """終端機輸出對比表格"""
    print("\n" + "=" * 90)
    print("  ML Meta-Labeling 績效比較報告（測試集期間）")
    print("=" * 90)
    df = pd.DataFrame(all_metrics).T
    print(df.to_string())
    print("=" * 90)

    # 計算 ML 改善幅度
    if "策略三：20MA+美股（無ML）" in all_metrics and "策略四：20MA+美股+ML濾網" in all_metrics:
        base = all_metrics["策略三：20MA+美股（無ML）"]
        ml = all_metrics["策略四：20MA+美股+ML濾網"]
        print("\n  ML 濾網改善幅度：")
        try:
            ret_diff = float(ml["總報酬率 (%)"]) - float(base["總報酬率 (%)"])
            dd_diff = float(ml["最大回撤 (%)"]) - float(base["最大回撤 (%)"])
            wr_diff = float(ml["勝率 (%)"]) - float(base["勝率 (%)"])
            trade_diff = int(ml["總交易次數"]) - int(base["總交易次數"])
            print(f"    總報酬率：{ret_diff:+.2f}%")
            print(f"    最大回撤：{dd_diff:+.2f}%（負值代表回撤更小）")
            print(f"    勝率：{wr_diff:+.2f}%")
            print(f"    交易次數：{trade_diff:+d}（ML 過濾掉的次數）")
        except Exception:
            pass
    print("=" * 90)


# ============================================================
#  主程式
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ML Meta-Labeling 比較回測")
    parser.add_argument("--symbol", default=None,
                        help="標的代號（預設讀取 symbol_config.py 的 ACTIVE_SYMBOL）")
    parser.add_argument("--use-yfinance", action="store_true")
    parser.add_argument("--start", type=str, default=None,
                        help="yfinance 下載起始日（預設依標的自動調整）")
    args = parser.parse_args()
    symbol = resolve_symbol(args.symbol)
    cfg = get_symbol_config(symbol)
    bh_label = f"Buy & Hold（{symbol}）"

    # 讀取數據
    if args.use_yfinance:
        from datetime import datetime, timedelta
        end = datetime.today().strftime("%Y-%m-%d")
        start = args.start or (datetime.today() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
        start = adjust_start_date(symbol, start)
        df_tw = fetch_primary_daily(symbol, start, end)
        df_us = fetch_us_filter_daily(symbol, start, end)
        df_tw.to_csv(tw_daily_csv(symbol))
        df_us.to_csv(us_filter_csv_path(symbol))
    else:
        df_tw, df_us = load_dataframes(symbol)

    # 確定測試期間
    test_start, test_end = get_test_period(df_tw, symbol)
    print(f"[標的] {symbol}（{cfg['display_name']}）")
    print(f"[測試期間] {test_start.date()} ~ {test_end.date()}")

    all_metrics = {}
    all_cumulative = {}

    # --- 策略三：20MA + 美股（無 ML）---
    print("\n[執行] 策略三：20MA + 美股濾網（無 ML）")
    m3, cum3, strat3 = run_single(
        BaselineMA20Strategy,
        {"ma_period": 20, "use_us_filter": True},
        df_tw, df_us, test_start, test_end,
        symbol=symbol,
    )
    all_metrics["策略三：20MA+美股（無ML）"] = m3
    all_cumulative["策略三：20MA+美股（無ML）"] = cum3

    # --- 策略四：20MA + 美股 + ML 濾網 ---
    print("\n[執行] 策略四：20MA + 美股 + ML 濾網")
    model_path = ml_model_pkl(symbol)
    m4, cum4, strat4 = run_single(
        MLFilterStrategy,
        {"ma_period": 20, "use_us_filter": True, "model_path": model_path},
        df_tw, df_us, test_start, test_end,
        symbol=symbol,
    )
    all_metrics["策略四：20MA+美股+ML濾網"] = m4
    all_cumulative["策略四：20MA+美股+ML濾網"] = cum4

    # --- Buy & Hold ---
    print("\n[執行] Buy & Hold 基準")
    bh_cum = compute_buyhold(df_tw, test_start, test_end)
    bh_total = (bh_cum.iloc[-1] - 1) * 100 if not bh_cum.empty else 0.0
    all_metrics[bh_label] = {
        final_asset_label(symbol): f"{INITIAL_CASH * (1 + bh_total / 100):.2f}",
        "總報酬率 (%)": f"{bh_total:.2f}",
        "年化報酬率 (%)": "N/A",
        "最大回撤 (%)": "N/A",
        "夏普比率": "N/A",
        "總交易次數": "N/A",
        "勝率 (%)": "N/A",
    }
    all_cumulative[bh_label] = bh_cum

    # --- 輸出報告 ---
    print_comparison_table(all_metrics)

    # 儲存 CSV
    csv_path = os.path.join(RESULTS_DIR, f"ml_performance_report_{symbol}.csv")
    pd.DataFrame(all_metrics).T.to_csv(csv_path)
    print(f"\n[報表] 已儲存至 {csv_path}")

    # 繪圖
    chart_path = os.path.join(RESULTS_DIR, f"ml_comparison_{symbol}.png")
    plot_comparison(all_cumulative, chart_path, test_start, test_end, symbol=symbol)

    # 儲存 ML 決策記錄
    if hasattr(strat4, "_ml_decisions") and strat4._ml_decisions:
        decisions_df = pd.DataFrame(strat4._ml_decisions)
        decisions_path = os.path.join(RESULTS_DIR, f"ml_decision_log_{symbol}.csv")
        decisions_df.to_csv(decisions_path, index=False)
        passed = decisions_df["pass_filter"].sum()
        total = len(decisions_df)
        print(f"[ML決策] 共評估 {total} 次訊號，通過濾網 {passed} 次（{passed/total*100:.1f}%），"
              f"已儲存至 {decisions_path}")

    print("\n比較回測完成！")


if __name__ == "__main__":
    main()
