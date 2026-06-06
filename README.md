# 短線超人團 — 短線量化回測與 ML 濾網研究框架

以 **Backtrader** 為核心，針對小資金（預設 1 萬）設計的短線策略回測框架。  
最初專注台股 **0050 ETF**，現已擴展為支援多標的（台股 ETF、加密貨幣）與 **Meta-Labeling ML 濾網**。

> **專案現況一句話**：回測引擎已可用，但功能持續擴張導致文件、產出檔命名、策略適用性尚未對齊。本 README 作為「重新收斂」的起點。

---

## 目錄

- [能做什麼](#能做什麼)
- [標準工作流程](#標準工作流程)
- [專案結構](#專案結構)
- [快速開始](#快速開始)
- [標的切換](#標的切換)
- [策略說明](#策略說明)
- [產出檔案說明](#產出檔案說明)
- [風控設計](#風控設計)
- [已知限制](#已知限制)
- [未來方向](#未來方向)

---

## 能做什麼

| 能力 | 說明 |
|------|------|
| 多策略回測 | 6 組策略設定並行比較，輸出績效表與累積報酬圖 |
| 多標的支援 | 0050、00946（台股 ETF）；BTC-USD、ETH-USD（加密貨幣） |
| 雙數據來源 | yfinance 免費日K（快速驗證）；Shioaji 1 分K（台股精細回測） |
| ML 濾網 | 以策略三訊號為基礎，訓練 Logistic / Random Forest 過濾假訊號 |
| 小資金風控 | 台股零股手續費、滑價、部位上限、違約交割防呆 |

---

## 標準工作流程

所有腳本共用 `symbol_config.py` 的 `ACTIVE_SYMBOL`（也可用 `--symbol` 覆寫）。

```
┌─────────────────────────────────────────────────────────────────┐
│  1. 設定標的          symbol_config.py → ACTIVE_SYMBOL          │
├─────────────────────────────────────────────────────────────────┤
│  2. 多策略回測        python run_backtest.py --use-yfinance     │
│     → performance_summary_{symbol}.csv                          │
│     → strategy_comparison_{symbol}.png                          │
├─────────────────────────────────────────────────────────────────┤
│  3. 建立 ML 資料集    python scripts/build_ml_dataset.py        │
│     → data/ml_dataset_{symbol}.csv                              │
├─────────────────────────────────────────────────────────────────┤
│  4. 訓練 ML 模型      python scripts/train_ml_model.py            │
│     → models/ml_filter_{symbol}.pkl                             │
│     → results/ml_model_report_{symbol}.txt                      │
├─────────────────────────────────────────────────────────────────┤
│  5. ML 比較回測       python run_ml_backtest.py --use-yfinance   │
│     → ml_performance_report_{symbol}.csv                        │
│     → ml_comparison_{symbol}.png                                │
└─────────────────────────────────────────────────────────────────┘
```

**台股 0050 完整範例（免 API）：**

```bash
# 1. 確認 symbol_config.py 中 ACTIVE_SYMBOL = "0050"
python run_backtest.py --mode daily --use-yfinance --start 2021-01-01
python scripts/build_ml_dataset.py
python scripts/train_ml_model.py
python run_ml_backtest.py --use-yfinance --start 2021-01-01
```

**加密貨幣 BTC 範例：**

```bash
# 1. 將 symbol_config.py 改為 ACTIVE_SYMBOL = "BTC-USD"
python run_backtest.py --mode daily --use-yfinance --start 2019-01-01
python scripts/build_ml_dataset.py
python scripts/train_ml_model.py
python run_ml_backtest.py --use-yfinance --start 2019-01-01
```

---

## 專案結構

```
短線超人團/
├── symbol_config.py              # ★ 切換標的（ACTIVE_SYMBOL）
│
├── run_backtest.py               # 主回測：6 組策略比較
├── run_ml_backtest.py            # ML 比較回測（Buy&Hold vs 策略三 vs 策略四）
│
├── scripts/
│   ├── market_config.py          # 標的預設參數（手續費、yfinance 代號、上市日）
│   ├── symbol_paths.py           # 路徑輔助（data / models / results 命名）
│   ├── build_ml_dataset.py       # 特徵工程 + Meta-Labeling 標籤
│   ├── train_ml_model.py         # 訓練並儲存 ML 模型
│   ├── fetch_data.py             # Shioaji 下載台股 1 分K / 日K
│   ├── fetch_us_data.py          # yfinance 下載 QQQ / SMH 日K
│   └── chart_style.py            # 圖表中文字型設定
│
├── strategies/
│   ├── data_feed.py              # Backtrader DataFeed
│   ├── tw_commission.py          # 台股 / 加密貨幣手續費 + Sizer
│   ├── strategy_1_closing_momentum.py   # 策略一：尾盤動能
│   ├── strategy_2_gap_trading.py        # 策略二：跳空交易
│   ├── strategy_3_us_filter.py          # 策略三：20MA + 美股濾網
│   └── strategy_4_ml_filter.py          # 策略四：策略三 + ML 濾網
│
├── data/                         # 本地數據快取
│   ├── {symbol}_daily.csv        # 主標的日K
│   ├── QQQ_daily.csv             # 美股濾網（共用）
│   ├── ml_dataset_{symbol}.csv   # ML 訓練集
│   └── {symbol}_1min.csv         # 台股 1 分K（需 Shioaji）
│
├── models/
│   └── ml_filter_{symbol}.pkl    # 訓練好的 ML 模型
│
├── results/                      # 回測與 ML 產出（檔名含標的代號）
│
├── requirements.txt
└── .env.example                  # Shioaji API 憑證範本
```

---

## 快速開始

### 1. 安裝環境

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

> Windows 無需編譯 TA-Lib；技術指標以純 pandas 實作。

### 2. 零門檻試跑（yfinance，不需 API）

```bash
python run_backtest.py --mode daily --use-yfinance
```

結果在 `results/performance_summary_{symbol}.csv` 與 `strategy_comparison_{symbol}.png`。

### 3. 台股 1 分K 回測（需 Shioaji）

```bash
cp .env.example .env            # 填入永豐金 API 憑證
python scripts/fetch_data.py
python scripts/fetch_us_data.py
python run_backtest.py --mode 1min
```

---

## 標的切換

編輯 **`symbol_config.py`**：

```python
ACTIVE_SYMBOL = "0050"       # 元大台灣50（預設研究標的）
# ACTIVE_SYMBOL = "00946"  # 群益台灣ESG低碳高息
# ACTIVE_SYMBOL = "BTC-USD"  # 比特幣
# ACTIVE_SYMBOL = "ETH-USD"  # 乙太幣
```

各標的參數定義在 `scripts/market_config.py` 的 `SYMBOL_PRESETS`。  
新增標的時在此擴充，並視需要更新 `symbol_config.py` 註解。

| 標的 | 市場 | 1 分K | 美股 QQQ 濾網 | 備註 |
|------|------|-------|---------------|------|
| 0050 | 台股 ETF | ✅ | ✅ | 主要研究標的 |
| 00946 | 台股 ETF | ✅ | ✅ | 2024-06 上市，資料較短 |
| BTC-USD | 加密貨幣 | ❌ | ✅（實驗性） | 策略一、二不適用 |
| ETH-USD | 加密貨幣 | ❌ | ✅（實驗性） | 同上 |

---

## 策略說明

### 核心策略（策略三 → 策略四）

**策略三：20MA + 美股濾網** — 目前 ML 管線的基礎策略，也是整體表現最穩定的方向。

- 進場：收盤突破 20MA，且 QQQ 前日漲跌幅在 -3% ~ +1.5%
- 出場：持倉滿 2 天
- 精神：台美聯動，避免在美股暴漲後高接

**策略四：ML Meta-Labeling 濾網** — 在策略三訊號觸發時，用 ML 模型預測獲利機率，低於閾值則放棄交易。

- 訓練：前 80% 時間序列；測試：後 20%（`run_ml_backtest.py` 只在測試期比較）
- 重點指標：**Precision**（預測會賺時，真正賺的比例）

### 輔助策略（台股專用邏輯）

| 策略 | 適用市場 | 說明 |
|------|----------|------|
| 基準：20MA 無濾網 | 全部 | 對照組 |
| 組合：20MA+美股+尾盤 | 台股 | 策略三 + 尾盤動能加權 |
| 策略一：尾盤動能 | **台股 1 分K 為主** | 13:25 尾盤鎖籌碼邏輯；日K 為降級版 |
| 策略二：跳空交易 | **台股** | 順勢 / 逆勢 ATR 標準化跳空；加密貨幣常無交易 |

---

## 產出檔案說明

### 回測產出（`run_backtest.py`）

| 檔案 | 內容 |
|------|------|
| `performance_summary_{symbol}.csv` | 各策略績效指標 |
| `strategy_comparison_{symbol}.png` | 累積報酬 + 回撤圖 |
| `features_*.csv` | 各策略 ML 特徵日誌（實驗用） |

### ML 產出（`train_ml_model.py` / `run_ml_backtest.py`）

| 檔案 | 內容 |
|------|------|
| `ml_model_report_{symbol}.txt` | 模型 Precision、ROC-AUC、最佳閾值 |
| `ml_roc_curve_{symbol}.png` | ROC 曲線 |
| `ml_threshold_analysis_{symbol}.png` | 閾值 vs Precision / Recall |
| `ml_performance_report_{symbol}.csv` | Buy&Hold vs 策略三 vs 策略四 |
| `ml_comparison_{symbol}.png` | ML 比較圖 |
| `ml_decision_log_{symbol}.csv` | 每筆 ML 決策與機率 |

> **注意**：`results/` 中不帶 `{symbol}` 後綴的舊檔（如 `performance_summary.csv`）為早期版本遺留，可忽略或刪除。

---

## 風控設計

| 項目 | 台股 | 加密貨幣 |
|------|------|----------|
| 手續費 | 0.1425%，最低 1 元 | 0.1%，無最低 |
| 證交稅 | 0.1%（賣出） | 無 |
| 滑價 | 0.1% | 0.1% |
| 部位上限 | 95% 資金 | 95% 資金（小數部位） |
| 違約防呆 | `max_cash = initial_cash` | 同左 |

---

## 已知限制

1. **策略與市場未完全解耦** — 台股專用策略（尾盤、跳空）在加密貨幣上會零交易或績效極差，但仍會跑進回測。
2. **QQQ 濾網用於 BTC 屬實驗** — 邏輯上台美聯動對加密貨幣意義有限，結果僅供探索。
3. **ML 樣本量小** — 00946 等短歷史標的，測試集可能只有數十筆，統計意義有限。
4. **產出檔混雜** — 新舊命名並存，需手動清理 legacy 檔案。
5. **尚未實盤** — 目前為離線回測研究，無即時下單或風控監控。

---

## 未來方向

以下為建議的收斂路線，由「止血整理」到「可實盤驗證」分四階段。

### Phase 0 — 整理收斂（建議優先）

**目標**：讓專案再次可控，一個標的一條清晰路徑。

- [ ] 刪除或歸檔 `results/`、`data/` 中無 `{symbol}` 後綴的 legacy 檔
- [ ] 在 `run_backtest.py` 依 `market` 自動跳過不適用策略（如 crypto 跳過策略一、二）
- [ ] 統一 `symbol_paths.py` 與 `market_config.py` 的重複設定
- [ ] 新增 `Makefile` 或 `run_all.ps1` 一鍵跑完整流程

### Phase 1 — 聚焦主標的

**目標**：以 **0050 台股日K + 策略三/四** 為核心研究線，其餘標的降為「擴充實驗」。

- [ ] 建立 `docs/BENCHMARK.md` 記錄 0050 基準績效（含回測期間、參數）
- [ ] 00946 / BTC 改為 opt-in，不在預設流程執行
- [ ] 釐清「組合：20MA+美股+尾盤」與策略三的差異，決定是否保留

### Phase 2 — ML 管線強化

**目標**：讓 ML 濾網有統計上可辯護的改善。

- [ ] Walk-forward 驗證（滾動訓練 / 測試窗口，取代單次 80/20 切分）
- [ ] 特徵重要性審查：移除高度共線特徵
- [ ] 為 crypto 設計獨立濾網特徵（如 BTC 恐懼貪婪、鏈上指標），取代 QQQ
- [ ] 輸出「ML 有無幫助」的統計檢定摘要（bootstrap 信賴區間）

### Phase 3 — 台股 1 分K 深化

**目標**：發揮 Shioaji 高頻優勢，驗證策略一（尾盤動能）的原始設計。

- [ ] 策略一在 1 分K 模式的完整回測報告
- [ ] 評估 5 分K（已有 `0050_5min.csv`）作為效能 / 精度折衷
- [ ] 與日K 降級版績效對照，決定是否納入 ML 管線

### Phase 4 — 實盤準備（可選）

**目標**：從研究框架過渡到紙上交易 / 小額實盤。

- [ ] Shioaji 即時報價 + 訊號通知（Telegram / Line）
- [ ] 紙上交易日誌，比對回測 vs 實際滑價
- [ ] 熔斷機制：單日最大虧損、連續虧損停機

---

## 建議的當下優先順序

若時間有限，建議依序做：

1. **Phase 0** — 清理 legacy 檔、依市場過濾策略（1～2 天）
2. **鎖定 0050 + 策略三/四** — 跑一輪完整流程，記錄基準數字
3. **評估 ML 是否值得繼續** — 若 0050 測試集 Precision < 0.55 且總報酬無改善，先暫停 ML 擴充，回頭優化策略三參數
4. **BTC / 00946** — 待主線穩定後再作為擴充實驗

---

## 授權與免責

本專案僅供學習與研究，不構成投資建議。  
回測績效不代表未來表現；實際交易請自行評估風險。
