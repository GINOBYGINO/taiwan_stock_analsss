"""
ML 模型訓練與評估腳本（Meta-Labeling）
=========================================
使用 data/ml_dataset.csv 訓練兩個模型：
  1. Logistic Regression（基線，解釋性強，不易過擬合）
  2. Random Forest（進階，捕捉特徵間的非線性關係）

重要設計原則：
  - 使用 TimeSeriesSplit 交叉驗證（防止 Look-ahead Bias）
  - 重點指標是 Precision（預測會賺時真正賺的比例），而非 Accuracy
  - 儲存最佳模型為 models/ml_filter_{symbol}.pkl，供 Backtrader 策略載入

輸出至 results/（檔名含標的代號，互不覆寫）：
  - ml_model_report_{symbol}.txt
  - ml_feature_importance_{symbol}.png
  - ml_roc_curve_{symbol}.png

執行方式：
    python scripts/train_ml_model.py
    python scripts/train_ml_model.py --symbol 00946
"""
import argparse
import os
import sys
import warnings
import pickle
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.chart_style import apply_chinese_style
from scripts.market_config import resolve_symbol, get_symbol_config
from scripts.symbol_paths import (
    MODELS_DIR, RESULTS_DIR, ml_dataset_csv, ml_model_pkl,
    ml_model_variant_pkl, normalize_symbol,
)
apply_chinese_style()

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    precision_score, recall_score, confusion_matrix,
)
from sklearn.calibration import CalibratedClassifierCV

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_COLS = [
    "close_vs_ma20",      # 收盤偏離 20MA
    "close_vs_ma60",      # 收盤偏離 60MA（中期趨勢）
    "close_vs_high",      # 尾盤強度
    "rsi14",              # RSI 14日
    "atr14_pct",          # 波動率（ATR/Price）
    "daily_return",       # 今日漲跌幅
    "prev_return",        # 昨日漲跌幅
    "vol_ratio5",         # 量/5日均量
    "vol_ratio20",        # 量/20日均量
    "gap_pct",            # 今日跳空幅度
    "gap_atr_ratio",      # 跳空幅度/ATR
    "price_vs_5d_ago",    # 5日動能
    "bb_width",           # 布林通道寬度
    "qqq_prev_return",    # QQQ 前日漲跌幅
    "tw_vs_us",           # 台美相對強弱
]


# ============================================================
#  評估工具函數
# ============================================================

def evaluate_model(name: str, model, X_test, y_test, threshold: float = 0.5) -> dict:
    """評估模型在測試集上的各項指標"""
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    report = {
        "name": name,
        "threshold": threshold,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "n_signals": int(y_pred.sum()),
        "n_total": len(y_pred),
        "signal_rate": y_pred.mean(),
    }
    return report, proba


def find_best_threshold(proba: np.ndarray, y_true: np.ndarray,
                        min_signals: int = 10) -> float:
    """
    尋找能最大化 Precision 的最佳閾值，同時確保至少有 min_signals 個交易訊號。
    這防止模型為了衝高 Precision 而過於保守（幾乎不交易）。
    """
    thresholds = np.arange(0.40, 0.80, 0.01)
    best_t, best_prec = 0.5, 0.0
    for t in thresholds:
        preds = (proba >= t).astype(int)
        n_signals = preds.sum()
        if n_signals < min_signals:
            continue
        prec = precision_score(y_true, preds, zero_division=0)
        if prec > best_prec:
            best_prec, best_t = prec, t
    return round(best_t, 2)


# ============================================================
#  圖表繪製
# ============================================================

def plot_feature_importance(rf_model, feature_names: list, save_path: str):
    """Random Forest 特徵重要性長條圖"""
    importances = rf_model.named_steps["clf"].feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(sorted_names)), sorted_vals[::-1], align="center")
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names[::-1], fontsize=10)
    ax.set_xlabel("特徵重要性 (Gini Importance)")
    ax.set_title("Random Forest 特徵重要性排名")
    ax.grid(axis="x", alpha=0.3)

    # 標記前三名
    for i, (bar, val) in enumerate(zip(bars[::-1][-3:], sorted_vals[-3:])):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[圖表] 特徵重要性圖已儲存至 {save_path}")


def plot_roc_curves(models_proba: dict, y_test: np.ndarray, save_path: str):
    """多模型 ROC 曲線比較圖"""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"Logistic Regression": "#2196F3", "Random Forest": "#FF5722"}

    for name, proba in models_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})",
                color=colors.get(name, "gray"), linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1, label="Random (AUC=0.500)")
    ax.set_xlabel("偽陽性率 (FPR)")
    ax.set_ylabel("真陽性率 (TPR / Recall)")
    ax.set_title("ROC 曲線比較（測試集）")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[圖表] ROC 曲線圖已儲存至 {save_path}")


def plot_precision_by_threshold(proba_dict: dict, y_test: np.ndarray, save_path: str):
    """Precision vs 閾值折線圖，輔助選擇最佳閾值"""
    thresholds = np.arange(0.35, 0.80, 0.01)
    colors = {"Logistic Regression": "#2196F3", "Random Forest": "#FF5722"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, (name, proba) in enumerate(proba_dict.items()):
        precisions, recalls, signal_counts = [], [], []
        for t in thresholds:
            preds = (proba >= t).astype(int)
            precisions.append(precision_score(y_test, preds, zero_division=0))
            recalls.append(recall_score(y_test, preds, zero_division=0))
            signal_counts.append(preds.sum())

        color = colors.get(name, "gray")
        ax1 = axes[ax_idx]
        ax2 = ax1.twinx()

        ax1.plot(thresholds, precisions, color=color, linewidth=2, label="Precision")
        ax1.plot(thresholds, recalls, color=color, linewidth=2, linestyle="--", label="Recall")
        ax1.axhline(y=sum(y_test) / len(y_test), color="gray",
                    linestyle=":", alpha=0.5, label="勝率基線")
        ax1.set_xlabel("預測閾值")
        ax1.set_ylabel("Precision / Recall")
        ax1.set_title(f"{name}\nPrecision & Recall vs 閾值")
        ax1.legend(loc="upper right", fontsize=9)
        ax1.grid(True, alpha=0.3)

        ax2.bar(thresholds, signal_counts, width=0.008, alpha=0.2,
                color=color, label="交易次數")
        ax2.set_ylabel("交易次數")
        ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[圖表] 閾值分析圖已儲存至 {save_path}")


# ============================================================
#  主程式
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ML Meta-Labeling 模型訓練")
    parser.add_argument("--symbol", default=None,
                        help="標的代號（預設讀取 symbol_config.py 的 ACTIVE_SYMBOL）")
    args = parser.parse_args()
    symbol = resolve_symbol(args.symbol)
    cfg = get_symbol_config(symbol)
    symbol_source = f"--symbol {args.symbol}" if args.symbol else "symbol_config.py ACTIVE_SYMBOL"

    print("=" * 60)
    print(f"  ML 模型訓練與評估（{symbol} - {cfg['display_name']}）")
    print(f"  標的來源：{symbol_source}")
    print("=" * 60)

    # 讀取資料集
    dataset_path = ml_dataset_csv(symbol)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"找不到 {dataset_path}，請先執行："
            f"python scripts/build_ml_dataset.py --symbol {symbol}"
        )

    df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
    df = df.sort_index()
    print(f"[資料] 載入 {len(df)} 筆，時間範圍 {df.index[0].date()} ~ {df.index[-1].date()}")
    print(f"[資料] 勝率基線（label=1 的比例）：{df['label'].mean() * 100:.1f}%")

    X = df[FEATURE_COLS].values
    y = df["label"].values

    # 時間序列分割：80% 訓練，20% 測試
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = df.index[split_idx:]

    print(f"\n[分割] 訓練集：{split_idx} 筆 (~{df.index[split_idx - 1].date()})")
    print(f"[分割] 測試集：{len(X_test)} 筆 ({test_dates[0].date()} ~ {test_dates[-1].date()})")
    print(f"[分割] 測試集勝率基線：{y_test.mean() * 100:.1f}%")

    # ---- 模型 1：Logistic Regression ----
    print("\n[訓練] Logistic Regression...")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1,              # 較強的正則化，防止過擬合
            max_iter=500,
            random_state=42,
            class_weight="balanced",  # 處理類別不平衡
        )),
    ])

    # TimeSeriesSplit 交叉驗證（5折）
    tscv = TimeSeriesSplit(n_splits=5)
    lr_cv_prec = cross_val_score(lr_pipe, X_train, y_train, cv=tscv,
                                  scoring="precision", error_score=0)
    lr_cv_auc = cross_val_score(lr_pipe, X_train, y_train, cv=tscv,
                                 scoring="roc_auc", error_score=0)
    print(f"  CV Precision: {lr_cv_prec.mean():.3f} ± {lr_cv_prec.std():.3f}")
    print(f"  CV ROC-AUC:   {lr_cv_auc.mean():.3f} ± {lr_cv_auc.std():.3f}")

    lr_pipe.fit(X_train, y_train)

    # ---- 模型 2：Random Forest ----
    print("\n[訓練] Random Forest...")
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=4,          # 限制深度，防止過擬合
            min_samples_leaf=5,   # 葉節點最少樣本數
            random_state=42,
            class_weight="balanced",
        )),
    ])

    rf_cv_prec = cross_val_score(rf_pipe, X_train, y_train, cv=tscv,
                                  scoring="precision", error_score=0)
    rf_cv_auc = cross_val_score(rf_pipe, X_train, y_train, cv=tscv,
                                 scoring="roc_auc", error_score=0)
    print(f"  CV Precision: {rf_cv_prec.mean():.3f} ± {rf_cv_prec.std():.3f}")
    print(f"  CV ROC-AUC:   {rf_cv_auc.mean():.3f} ± {rf_cv_auc.std():.3f}")

    rf_pipe.fit(X_train, y_train)

    # ---- 測試集評估 ----
    print("\n[評估] 測試集績效")
    all_proba = {}
    all_reports = {}

    for name, model in [("Logistic Regression", lr_pipe), ("Random Forest", rf_pipe)]:
        proba = model.predict_proba(X_test)[:, 1]
        all_proba[name] = proba

        # 尋找最佳閾值
        best_t = find_best_threshold(proba, y_test, min_signals=max(5, len(y_test) // 5))
        report, _ = evaluate_model(name, model, X_test, y_test, threshold=best_t)
        all_reports[name] = report

        print(f"\n  [{name}]")
        print(f"    最佳閾值：{best_t:.2f}")
        print(f"    Precision：{report['precision']:.3f}  "
              f"（基線：{y_test.mean():.3f}，提升：{report['precision'] - y_test.mean():+.3f}）")
        print(f"    Recall：{report['recall']:.3f}")
        print(f"    ROC-AUC：{report['roc_auc']:.3f}")
        print(f"    產生訊號：{report['n_signals']}/{report['n_total']} "
              f"（{report['signal_rate'] * 100:.1f}%）")
        print(f"\n    詳細分類報告：")
        print(classification_report(y_test, (proba >= best_t).astype(int),
                                    target_names=["虧損(0)", "獲利(1)"],
                                    zero_division=0))

    # ---- 選擇最佳模型儲存 ----
    best_name = max(all_reports, key=lambda k: all_reports[k]["precision"])
    best_model = lr_pipe if best_name == "Logistic Regression" else rf_pipe
    best_threshold = all_reports[best_name]["threshold"]

    print(f"\n[最佳模型] {best_name}（Precision={all_reports[best_name]['precision']:.3f}）")
    print(f"[最佳閾值] {best_threshold:.2f}")

    model_save = {
        "model": best_model,
        "threshold": best_threshold,
        "feature_cols": FEATURE_COLS,
        "model_name": best_name,
        "symbol": symbol,
        "train_win_rate": y_train.mean(),
        "test_win_rate": y_test.mean(),
    }
    model_path = os.path.abspath(ml_model_pkl(symbol))
    with open(model_path, "wb") as f:
        pickle.dump(model_save, f)
    print(f"[儲存] 模型已儲存至 {model_path}")

    # 同時儲存 LR 與 RF 的最佳閾值，供 Backtrader 整合時選用
    for name, model, proba in [
        ("lr", lr_pipe, all_proba["Logistic Regression"]),
        ("rf", rf_pipe, all_proba["Random Forest"]),
    ]:
        t = all_reports[
            "Logistic Regression" if name == "lr" else "Random Forest"
        ]["threshold"]
        save_data = {
            "model": model,
            "threshold": t,
            "feature_cols": FEATURE_COLS,
            "model_name": name,
            "symbol": symbol,
        }
        with open(ml_model_variant_pkl(symbol, name), "wb") as f:
            pickle.dump(save_data, f)

    # ---- 繪圖 ----
    plot_feature_importance(
        rf_pipe, FEATURE_COLS,
        os.path.join(RESULTS_DIR, f"ml_feature_importance_{symbol}.png")
    )
    plot_roc_curves(
        all_proba, y_test,
        os.path.join(RESULTS_DIR, f"ml_roc_curve_{symbol}.png")
    )
    plot_precision_by_threshold(
        all_proba, y_test,
        os.path.join(RESULTS_DIR, f"ml_threshold_analysis_{symbol}.png")
    )

    # ---- 儲存文字報告 ----
    report_lines = [
        "=" * 60,
        "  ML Meta-Labeling 模型評估報告",
        "=" * 60,
        f"資料集：{len(df)} 筆（{df.index[0].date()} ~ {df.index[-1].date()}）",
        f"訓練集：{split_idx} 筆  測試集：{len(X_test)} 筆",
        f"測試集勝率基線：{y_test.mean() * 100:.1f}%",
        "",
    ]
    for name, rep in all_reports.items():
        report_lines += [
            f"[{name}]",
            f"  最佳閾值：{rep['threshold']:.2f}",
            f"  Precision：{rep['precision']:.3f}",
            f"  Recall：{rep['recall']:.3f}",
            f"  ROC-AUC：{rep['roc_auc']:.3f}",
            f"  訊號數：{rep['n_signals']}/{rep['n_total']}",
            "",
        ]
    report_lines += [f"標的：{symbol}", f"最佳模型：{best_name}（已儲存至 {model_path}）"]

    report_path = os.path.join(RESULTS_DIR, f"ml_model_report_{symbol}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"[報告] 已儲存至 {report_path}")
    print("\n訓練完成！")

    return all_reports, best_threshold


if __name__ == "__main__":
    main()
