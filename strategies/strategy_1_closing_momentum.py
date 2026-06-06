"""
策略一：尾盤動能策略（Closing Momentum）
=============================================
核心邏輯：
    在台股尾盤（13:00 ~ 13:30），尋找大量資金湧入、價格推高至當天高點附近的 ETF。
    這代表大戶在強行鎖籌碼，隔天傾向以溢價開高。

進場條件（同時滿足）：
    1. 當天收盤價 >= 當天最高價 * 0.90（即收盤在當日高點的 90% 以上）
    2. 13:00~13:30 的累積成交量 > 過去 5 個交易日同一時段平均成交量
    3. 若啟用美股聯動濾網（use_us_filter=True），則 QQQ 前日漲幅 <= 1.5%

出場條件：
    - 隔日開盤後第一根 K 棒賣出（隔日開盤出場）
    - 若持有超過 max_hold_bars 根 K 棒仍未出場，強制市價賣出（停損保護）

時間框架：1 分K（需要 scripts/fetch_data.py 下載的 0050_1min.csv）
本金假設：1 萬台幣，使用 FixedCapitalSizer 自動計算可買股數

回測模式退化（Fallback）：
    若使用日K數據（無法取得盤中細部時間），自動降級為：
    「今日收盤 > 前5日成交量均值 * 1.2，則今日收盤買入，明日收盤賣出」
"""
import backtrader as bt
import pandas as pd


class ClosingMomentumStrategy(bt.Strategy):
    """
    尾盤動能策略 Backtrader 實作。

    Params:
        close_pct_threshold: 收盤位於當日高點的最低比例（預設 0.90）
        volume_multiplier:   尾盤成交量需超過 5 日均量的倍數（預設 1.0，即大於均量即可）
        vol_lookback:        計算成交量均值的回溯交易日數（預設 5）
        us_pct_limit:        美股前日漲幅上限（超過此值代表已跳高，不進場；預設 1.5%）
        use_us_filter:       是否啟用美股聯動濾網（預設 False，因日K模式無此數據）
        max_hold_bars:       最大持倉 K 棒數（強制出場防呆，1分K模式預設 390，即隔日收盤前）
        mode:                "1min" 或 "daily"（自動調整邏輯）
    """

    params = (
        ("close_pct_threshold", 0.90),
        ("volume_multiplier", 1.0),
        ("vol_lookback", 5),
        ("us_pct_limit", 1.5),
        ("use_us_filter", False),
        ("max_hold_bars", 390),
        ("mode", "1min"),
    )

    def __init__(self):
        self.order = None
        self.entry_bar = 0

        # 日K模式：計算5日成交量均線
        if self.p.mode == "daily":
            self.vol_ma = bt.indicators.SMA(
                self.data.volume, period=self.p.vol_lookback
            )

        # 尾盤時段：13:00 ~ 13:30（用於 1 分K 模式累積量計算）
        self._intraday_vol_tail = 0.0
        self._daily_high = 0.0
        self._current_day = None
        self._tail_vol_history = []  # 儲存近 N 天的尾盤成交量均值

        # 用於記錄每筆交易的特徵（供後續 ML 特徵工程使用）
        self.trade_log = []

    def notify_order(self, order):
        """訂單狀態通知"""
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
        """交易完成通知，記錄損益"""
        if trade.isclosed:
            self.log(
                f"[損益] 毛利={trade.pnl:.2f}, 淨利={trade.pnlcomm:.2f}"
            )
            self.trade_log.append({
                "exit_date": self.data.datetime.date(0).isoformat(),
                "pnl": trade.pnl,
                "pnlcomm": trade.pnlcomm,
            })

    def next(self):
        if self.p.mode == "1min":
            self._next_1min()
        else:
            self._next_daily()

    # ------------------------------------------------------------------ #
    #  1 分K 模式核心邏輯
    # ------------------------------------------------------------------ #
    def _next_1min(self):
        """1 分K 模式：精確監控 13:00~13:30 尾盤時段"""
        dt = self.data.datetime.datetime(0)
        current_day = dt.date()

        # 每天初始化當日最高價追蹤
        if current_day != self._current_day:
            if self._current_day is not None and self._intraday_vol_tail > 0:
                self._tail_vol_history.append(self._intraday_vol_tail)
                if len(self._tail_vol_history) > self.p.vol_lookback:
                    self._tail_vol_history.pop(0)
            self._intraday_vol_tail = 0.0
            self._daily_high = 0.0
            self._current_day = current_day

        # 追蹤當日最高價
        if self.data.high[0] > self._daily_high:
            self._daily_high = self.data.high[0]

        # 累積尾盤成交量（13:00 ~ 13:30）
        bar_time = dt.time()
        is_tail_session = (
            (bar_time.hour == 13 and bar_time.minute >= 0) or
            (bar_time.hour == 13 and bar_time.minute <= 30)
        )
        if is_tail_session:
            self._intraday_vol_tail += self.data.volume[0]

        # --- 進場判斷（在 13:25 左右執行，保留最後 5 分鐘緩衝） ---
        if not (bar_time.hour == 13 and bar_time.minute == 25):
            # 尚在持倉中：檢查是否需要強制出場
            if self.position and self.order is None:
                bars_held = len(self) - self.entry_bar
                if bars_held >= self.p.max_hold_bars:
                    self.log(f"[強制出場] 持倉超過 {self.p.max_hold_bars} 根 K 棒")
                    self.order = self.close()
            return

        # 已有持倉或未完成的訂單，跳過
        if self.position or self.order:
            return

        # 條件一：收盤位於當日高點的 90% 以上
        current_close = self.data.close[0]
        if self._daily_high <= 0:
            return
        close_ratio = current_close / self._daily_high
        if close_ratio < self.p.close_pct_threshold:
            return

        # 條件二：今日尾盤量 > 近 5 日平均尾盤量 * 倍數
        if len(self._tail_vol_history) < self.p.vol_lookback:
            return  # 歷史數據不足
        avg_tail_vol = sum(self._tail_vol_history) / len(self._tail_vol_history)
        if self._intraday_vol_tail <= avg_tail_vol * self.p.volume_multiplier:
            return

        # 條件三（選用）：美股聯動濾網
        if self.p.use_us_filter and len(self.datas) > 1:
            us_data = self.datas[1]
            us_pct = us_data.pct_change[0]
            if us_pct > self.p.us_pct_limit:
                self.log(
                    f"[濾網] 美股前日漲幅 {us_pct:.2f}% > {self.p.us_pct_limit}%，跳過"
                )
                return

        self.log(
            f"[買入訊號] 收盤/高點={close_ratio:.3f}, 尾盤量={self._intraday_vol_tail:.0f}, "
            f"5日均尾盤量={avg_tail_vol:.0f}"
        )
        self.order = self.buy()

    # ------------------------------------------------------------------ #
    #  日K 模式（降級模式，用於快速驗證策略正期望值）
    # ------------------------------------------------------------------ #
    def _next_daily(self):
        """
        日K 降級模式：
        今日收盤 >= 今日最高 * 90%，且今日量 > 5 日均量 * 1.2，則今日收盤買進，
        明日執行賣出（透過 next() 第一個 bar 就關倉實現）
        """
        # 已持倉 -> 隔天立即賣出
        if self.position:
            if self.order is None:
                self.order = self.close()
            return

        if self.order:
            return

        if len(self) < self.p.vol_lookback + 1:
            return

        close_ratio = self.data.close[0] / self.data.high[0]
        if close_ratio < self.p.close_pct_threshold:
            return

        if self.data.volume[0] <= self.vol_ma[0] * self.p.volume_multiplier:
            return

        self.log(
            f"[日K買入訊號] 收盤/高點={close_ratio:.3f}, 量={self.data.volume[0]:.0f}, 均量={self.vol_ma[0]:.0f}"
        )
        self.order = self.buy()

    def log(self, txt: str):
        dt = self.data.datetime.datetime(0)
        print(f"[策略一-尾盤動能] {dt.isoformat()} | {txt}")
