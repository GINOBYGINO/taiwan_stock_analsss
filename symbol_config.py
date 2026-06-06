"""
回測與 ML 訓練標的設定
========================
只需修改 ACTIVE_SYMBOL 即可切換標的，所有腳本會自動讀取此設定。

可選值（完整清單見 scripts/market_config.py 的 SYMBOL_PRESETS）：
  - 0050      元大台灣50 ETF（台股，預設）
  - 00946     群益台灣ESG低碳高息 ETF
  - BTC-USD   比特幣（加密貨幣，USD 計價）
  - ETH-USD   乙太幣（加密貨幣，USD 計價）

切換範例：
  ACTIVE_SYMBOL = "BTC-USD"

建議流程（以 BTC 為例）：
  1. 將上方改為 ACTIVE_SYMBOL = "BTC-USD"
  2. python run_backtest.py --mode daily --use-yfinance
  3. python scripts/build_ml_dataset.py
  4. python scripts/train_ml_model.py
  5. python run_ml_backtest.py --use-yfinance

仍可用 --symbol 參數覆寫此設定，例如：
  python run_backtest.py --symbol ETH-USD --mode daily --use-yfinance
"""

ACTIVE_SYMBOL = "BTC-USD"
