"""
策略四：ML Meta-Labeling 濾網策略
====================================
繼承策略三（20MA + 美股聯動濾網）的所有進場條件，
在此基礎上疊加一個 ML 濾網：

    當策略三的條件全部滿足時，額外呼叫 ML 模型預測「這次交易獲利的機率」。
    若機率 >= threshold（預設來自訓練腳本的最佳閾值），才真正執行買進。
    否則，即使策略訊號觸發，也放棄此次交易。

ML 模型在回測前從 models/ml_filter.pkl 載入（離線預測，無未來函數）。
特徵計算使用當下 bar 已知的歷史數據（不包含任何未來資訊）。

設計注意事項：
    - 此策略在 Backtrader next() 中即時計算特徵，確保每個 bar 只使用 t 時刻前的數據
    - ML 模型本身是在 80% 的歷史數據上訓練，測試集的預測結果無 Look-ahead Bias
    - 因此此回測代表「在測試集期間，ML 濾網能帶來多少改善」
"""
import os
import pickle
import numpy as np
import backtrader as bt


class MLFilterStrategy(bt.Strategy):
    """
    策略三 + ML Meta-Labeling 濾網。

    Params（繼承策略三的所有參數）：
        ma_period:        均線週期（預設 20）
        us_gain_limit:    美股漲幅上限（預設 1.5%）
        us_loss_limit:    美股跌幅下限（預設 -3.0%）
        use_us_filter:    是否啟用美股濾網（預設 True）
        max_hold_days:    最大持倉天數（預設 2）
        model_path:       ML 模型 pkl 檔案路徑
        ml_threshold:     ML 預測機率閾值（None = 使用模型訓練時記錄的最佳閾值）
        verbose:          是否印出每筆決策細節（預設 False）
    """

    params = (
        ("ma_period", 20),
        ("us_gain_limit", 1.5),
        ("us_loss_limit", -3.0),
        ("use_us_filter", True),
        ("max_hold_days", 2),
        ("model_path", None),
        ("ml_threshold", None),
        ("verbose", False),
    )

    def __init__(self):
        self.order = None
        self.entry_bar = 0

        # --- 基礎指標 ---
        self.ma20 = bt.indicators.SMA(self.data.close, period=self.p.ma_period)
        self.ma60 = bt.indicators.SMA(self.data.close, period=60)
        self.atr14 = bt.indicators.ATR(self.data, period=14)
        self.vol_ma5 = bt.indicators.SMA(self.data.volume, period=5)
        self.vol_ma20 = bt.indicators.SMA(self.data.volume, period=20)

        # RSI（Backtrader 內建使用 Wilder's smoothing）
        self.rsi14 = bt.indicators.RSI(self.data.close, period=14)

        # 布林通道（用於計算 bb_width）
        self.bb = bt.indicators.BollingerBands(self.data.close, period=20, devfactor=2)

        # --- 載入 ML 模型 ---
        self._ml_model = None
        self._ml_threshold = 0.5
        self._load_ml_model()

        self.trade_log = []
        self._ml_decisions = []  # 記錄每次 ML 決策供分析

    def _load_ml_model(self):
        """從 pkl 檔案載入訓練好的 ML 模型與最佳閾值"""
        model_path = self.p.model_path
        if model_path is None:
            # 預設路徑：strategies/ 上兩層的 models/ml_filter.pkl
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "ml_filter.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"找不到 ML 模型：{model_path}\n"
                f"請先執行：python scripts/train_ml_model.py"
            )

        with open(model_path, "rb") as f:
            saved = pickle.load(f)

        self._ml_model = saved["model"]
        self._feature_cols = saved["feature_cols"]

        if self.p.ml_threshold is not None:
            self._ml_threshold = self.p.ml_threshold
        else:
            self._ml_threshold = saved.get("threshold", 0.5)

        print(f"[ML策略] 載入模型：{saved.get('model_name', 'unknown')}，"
              f"閾值：{self._ml_threshold:.2f}")

    def _build_feature_vector(self) -> np.ndarray:
        """
        計算當前 bar 的特徵向量（對應 FEATURE_COLS 的順序）。
        所有計算只使用 [0] 或負索引（過去數據），不使用任何未來資訊。

        特徵順序（必須與訓練時的 FEATURE_COLS 完全一致）：
            close_vs_ma20, close_vs_ma60, close_vs_high, rsi14, atr14_pct,
            daily_return, prev_return, vol_ratio5, vol_ratio20,
            gap_pct, gap_atr_ratio, price_vs_5d_ago, bb_width,
            qqq_prev_return, tw_vs_us
        """
        close = self.data.close[0]
        prev_close = self.data.close[-1]
        open_today = self.data.open[0]
        high = self.data.high[0]

        ma20 = self.ma20[0]
        ma60 = self.ma60[0]
        atr14 = self.atr14[0]
        vol = self.data.volume[0]
        vol_ma5 = self.vol_ma5[0]
        vol_ma20 = self.vol_ma20[0]
        rsi14 = self.rsi14[0]

        close_vs_ma20 = close / ma20 - 1 if ma20 > 0 else 0.0
        close_vs_ma60 = close / ma60 - 1 if ma60 > 0 else 0.0
        close_vs_high = close / high if high > 0 else 1.0
        atr14_pct = atr14 / close if close > 0 else 0.0
        daily_return = (close / prev_close - 1) * 100 if prev_close > 0 else 0.0
        prev_return = (prev_close / self.data.close[-2] - 1) * 100 if self.data.close[-2] > 0 else 0.0
        vol_ratio5 = vol / vol_ma5 if vol_ma5 > 0 else 1.0
        vol_ratio20 = vol / vol_ma20 if vol_ma20 > 0 else 1.0
        gap_pct = (open_today / prev_close - 1) * 100 if prev_close > 0 else 0.0
        gap_atr_ratio = (open_today - prev_close) / atr14 if atr14 > 0 else 0.0

        # 5日前動能
        close_5d_ago = self.data.close[-5]
        price_vs_5d_ago = (close / close_5d_ago - 1) if close_5d_ago > 0 else 0.0

        # 布林通道寬度
        bb_top = self.bb.lines.top[0]
        bb_bot = self.bb.lines.bot[0]
        bb_mid = self.bb.lines.mid[0]
        bb_width = (bb_top - bb_bot) / bb_mid if bb_mid > 0 else 0.0

        # 美股特徵（若有第二個 DataFeed）
        qqq_prev_return = 0.0
        tw_vs_us = 0.0
        if len(self.datas) > 1:
            us = self.datas[1]
            try:
                if us.close[-1] > 0:
                    qqq_prev_return = (us.close[0] / us.close[-1] - 1) * 100
            except Exception:
                qqq_prev_return = 0.0
            tw_vs_us = daily_return - qqq_prev_return

        return np.array([
            close_vs_ma20, close_vs_ma60, close_vs_high, rsi14, atr14_pct,
            daily_return, prev_return, vol_ratio5, vol_ratio20,
            gap_pct, gap_atr_ratio, price_vs_5d_ago, bb_width,
            qqq_prev_return, tw_vs_us,
        ], dtype=float)

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            action = "買入" if order.isbuy() else "賣出"
            if self.p.verbose:
                self.log(f"[{action}] 價格={order.executed.price:.2f}, "
                         f"股數={order.executed.size}")
            if order.isbuy():
                self.entry_bar = len(self)
        self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            if self.p.verbose:
                self.log(f"[損益] 毛利={trade.pnl:.2f}, 淨利={trade.pnlcomm:.2f}")
            self.trade_log.append({
                "exit_date": self.data.datetime.date(0).isoformat(),
                "pnl": trade.pnl,
                "pnlcomm": trade.pnlcomm,
            })

    def next(self):
        if self.order:
            return

        # 已持倉 → 到期賣出
        if self.position:
            if len(self) - self.entry_bar >= self.p.max_hold_days:
                self.order = self.close()
            return

        # 等待指標預熱（至少需要 60 根 bar）
        if len(self) < 65:
            return

        # --- 策略三的基本條件 ---
        if self.data.close[0] <= self.ma20[0]:
            return

        if self.p.use_us_filter and len(self.datas) > 1:
            us = self.datas[1]
            try:
                us_pct = (us.close[0] / us.close[-1] - 1) * 100 if us.close[-1] > 0 else 0.0
            except Exception:
                us_pct = 0.0
            if us_pct > self.p.us_gain_limit or us_pct < self.p.us_loss_limit:
                return

        # --- ML 濾網 ---
        if self._ml_model is not None:
            try:
                feat = self._build_feature_vector().reshape(1, -1)
                # 只取前 len(feature_cols) 個特徵（防止特徵數量不一致）
                n_expected = len(self._feature_cols)
                proba = self._ml_model.predict_proba(feat[:, :n_expected])[0, 1]
            except Exception as e:
                proba = 0.5  # 計算失敗時使用中性值

            self._ml_decisions.append({
                "date": self.data.datetime.date(0).isoformat(),
                "proba": proba,
                "pass_filter": proba >= self._ml_threshold,
            })

            if proba < self._ml_threshold:
                if self.p.verbose:
                    self.log(f"[ML濾網] 機率={proba:.3f} < 閾值={self._ml_threshold:.2f}，放棄")
                return

            if self.p.verbose:
                self.log(f"[ML通過] 機率={proba:.3f} >= 閾值={self._ml_threshold:.2f}，執行買進")

        self.order = self.buy()

    def log(self, txt: str):
        dt = self.data.datetime.date(0)
        print(f"[策略四-ML濾網] {dt} | {txt}")
