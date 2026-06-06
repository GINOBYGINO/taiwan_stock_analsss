"""
策略三：美股聯動濾網 + 基準 20MA 隔夜策略（US Inter-market Correlation Filter）
===================================================================================
核心邏輯：
    台股科技 ETF（如 0050）與美股那斯達克（QQQ）、費城半導體（SMH）有高度相關。
    利用「前一晚美股表現」作為濾網，決定台股隔日是否適合進場。

進場規則（以 20 日均線突破策略為基底，疊加美股濾網）：
    1. 台股 0050 今日收盤價 > 20 日均線（基本動能條件）
    2. 且 QQQ 前日漲跌幅在合理範圍內（不能已過度跳高，也不能恐慌式暴跌）：
       - QQQ 前日漲幅 <= us_gain_limit（預設 1.5%），代表台股隔日還有溢價空間
       - QQQ 前日跌幅 >= us_loss_limit（預設 -3.0%），避免恐慌性下殺
    3. 若 0050 收盤同時位於尾盤高點 90% 以上，給予額外加分（疊加策略一訊號）

出場：
    - 持有到隔日收盤賣出（隔夜策略）
    - 若持有超過 max_hold_days 日，強制平倉

此策略同時也作為「整個專案的基準策略（Baseline）」，方便比較其他策略的改善幅度。
"""
import backtrader as bt


class BaselineMA20Strategy(bt.Strategy):
    """
    20MA 突破 + 美股聯動濾網策略。

    Params:
        ma_period:       均線週期（預設 20 日）
        us_gain_limit:   美股前日漲幅上限（超過則不進場，預設 1.5%）
        us_loss_limit:   美股前日跌幅下限（跌破則不進場，預設 -3.0%）
        use_us_filter:   是否啟用美股濾網（需要 QQQ 數據），預設 True
        closing_boost:   是否疊加尾盤高點條件（策略一+三組合），預設 False
        close_pct:       尾盤條件：收盤 / 高點比例（預設 0.90）
        max_hold_days:   最大持倉天數（預設 2）
    """

    params = (
        ("ma_period", 20),
        ("us_gain_limit", 1.5),
        ("us_loss_limit", -3.0),
        ("use_us_filter", True),
        ("closing_boost", False),
        ("close_pct", 0.90),
        ("max_hold_days", 2),
    )

    def __init__(self):
        self.order = None
        self.entry_bar = 0

        # 20 日均線（建立在 0050 日K 數據上）
        self.ma20 = bt.indicators.SMA(self.data.close, period=self.p.ma_period)

        self.trade_log = []
        self.feature_log = []  # 用於 ML 特徵工程的原始資料記錄

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            action = "買入" if order.isbuy() else "賣出"
            self.log(
                f"[{action}] 價格={order.executed.price:.2f}, "
                f"股數={order.executed.size}, 手續費={order.executed.comm:.2f}"
            )
            if order.isbuy():
                self.entry_bar = len(self)
        self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.log(f"[損益] 毛利={trade.pnl:.2f}, 淨利={trade.pnlcomm:.2f}")
            self.trade_log.append({
                "exit_date": self.data.datetime.date(0).isoformat(),
                "pnl": trade.pnl,
                "pnlcomm": trade.pnlcomm,
            })

    def next(self):
        if self.order:
            return

        # 已持倉：檢查是否需要出場
        if self.position:
            days_held = len(self) - self.entry_bar
            if days_held >= self.p.max_hold_days:
                self.log(f"[出場] 持倉 {days_held} 天，隔夜賣出")
                self.order = self.close()
            return

        if len(self) <= self.p.ma_period:
            return

        # --- 美股聯動濾網 ---
        us_pct = None
        if self.p.use_us_filter and len(self.datas) > 1:
            us_data = self.datas[1]
            # 直接計算前日漲跌幅（避免自訂 line 的複雜性）
            try:
                if us_data.close[-1] > 0:
                    us_pct = (us_data.close[0] / us_data.close[-1] - 1) * 100
                else:
                    us_pct = 0.0
            except Exception:
                us_pct = 0.0

            if us_pct > self.p.us_gain_limit:
                self.log(
                    f"[美股濾網] QQQ 前日漲 {us_pct:.2f}% > {self.p.us_gain_limit}%，"
                    f"台股已跳高，不進場"
                )
                self._record_features(signal=False, reason="us_too_high", us_pct=us_pct)
                return

            if us_pct < self.p.us_loss_limit:
                self.log(
                    f"[美股濾網] QQQ 前日跌 {us_pct:.2f}% < {self.p.us_loss_limit}%，"
                    f"恐慌性下殺，不進場"
                )
                self._record_features(signal=False, reason="us_panic", us_pct=us_pct)
                return

        # --- 基本動能條件：收盤突破 20MA ---
        if self.data.close[0] <= self.ma20[0]:
            return

        # --- 選用：疊加尾盤高點條件（策略一+三組合）---
        if self.p.closing_boost:
            close_ratio = self.data.close[0] / self.data.high[0]
            if close_ratio < self.p.close_pct:
                self._record_features(signal=False, reason="no_closing_boost", us_pct=us_pct)
                return

        self.log(
            f"[買入訊號] 收盤={self.data.close[0]:.2f} > MA20={self.ma20[0]:.2f}"
            + (f", QQQ={us_pct:.2f}%" if us_pct is not None else "")
        )
        self._record_features(signal=True, reason="entry", us_pct=us_pct)
        self.order = self.buy()

    def _record_features(self, signal: bool, reason: str, us_pct=None):
        """
        記錄每個 bar 的特徵狀態，供後續機器學習模型訓練使用。
        這是 Meta-Labeling 的原始素材：
            - 策略訊號是否觸發
            - 當時的市場狀態（MA 相對位置、RSI、美股漲跌等）
        """
        if len(self) <= self.p.ma_period:
            return

        self.feature_log.append({
            "date": self.data.datetime.date(0).isoformat(),
            "close": self.data.close[0],
            "ma20": self.ma20[0],
            "close_vs_ma20": self.data.close[0] / self.ma20[0] - 1,
            "close_vs_high": self.data.close[0] / self.data.high[0] if self.data.high[0] > 0 else None,
            "volume": self.data.volume[0],
            "us_pct": us_pct,
            "signal": signal,
            "reason": reason,
        })

    def log(self, txt: str):
        dt = self.data.datetime.date(0)
        print(f"[策略三-20MA+美股濾網] {dt} | {txt}")
