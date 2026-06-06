"""
策略二：跳空交易策略（Gap Trading）
=====================================
核心邏輯：
    利用開盤（09:00）相較前一天收盤的「跳空缺口（Gap）」來做決策。
    使用 ATR（真實波動幅度）作為標準化的跳空判斷基準，避免主觀臆測「多少算誇張」。

兩種子策略（透過 gap_mode 參數選擇）：
┌──────────────────┬──────────────────────────────────────────────────────────┐
│ gap_continuation │ 順勢：若開盤跳空 > 1.0x ATR，代表強勢，直接追進持有至收盤  │
│ gap_fill         │ 逆勢：若開盤跳空 > 1.5x ATR，賭跳空過大會回補，開盤反向做空│
└──────────────────┴──────────────────────────────────────────────────────────┘

注意：
    台股 ETF（0050）不能放空（做空），因此：
    - gap_fill 逆勢模式：跳空向上 -> 今日不進場（濾除過熱）
                         跳空向下 -> 視為超賣機會，反向買進（賭回補）
    - gap_continuation 順勢模式：跳空向上 -> 開盤買進，持有至收盤賣出

進場：在每天 09:01（第一根 1分K 結束後）確認跳空幅度，並在 09:02 執行
出場：當日 13:25 收盤前強制賣出

ATR 計算：使用前 14 個「交易日」的日K 數據計算 ATR，
        因此此策略在 1 分K 回測中需要同時掛載日K 數據（或使用日K模式）。
"""
import backtrader as bt


class GapTradingStrategy(bt.Strategy):
    """
    跳空交易策略。

    Params:
        atr_period:         ATR 計算週期（預設 14 日）
        gap_continuation_k: 順勢進場的跳空門檻倍數（預設 1.0 * ATR）
        gap_fill_k:         逆勢進場的跳空門檻倍數（預設 1.5 * ATR）
        gap_mode:           子策略選擇，"continuation"（順勢）或 "fill"（逆勢）
        exit_hour:          每日強制出場的小時（預設 13，即 13:25 出場）
        exit_minute:        每日強制出場的分鐘（預設 25）
        mode:               "1min" 或 "daily"（資料時間框架）
    """

    params = (
        ("atr_period", 14),
        ("gap_continuation_k", 1.0),
        ("gap_fill_k", 1.5),
        ("gap_mode", "continuation"),
        ("exit_hour", 13),
        ("exit_minute", 25),
        ("mode", "daily"),
    )

    def __init__(self):
        self.order = None
        self._entered_today = False
        self._current_day = None
        self._prev_close = None

        # ATR 指標（使用 Backtrader 內建的 ATR）
        # 在日K模式直接用主數據；1分K模式需要第二個日K數據
        if self.p.mode == "daily":
            self.atr = bt.indicators.ATR(self.data, period=self.p.atr_period)
        else:
            # 1分K 模式：若有第二個數據（日K），用它計算 ATR
            if len(self.datas) > 1:
                self.atr = bt.indicators.ATR(self.datas[1], period=self.p.atr_period)
            else:
                # 退化：用 1分K 的高低差作為短期波動估計
                self.atr = bt.indicators.ATR(self.data, period=self.p.atr_period)

        self.trade_log = []

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            action = "買入" if order.isbuy() else "賣出"
            self.log(
                f"[{action}] 價格={order.executed.price:.2f}, "
                f"股數={order.executed.size}, 手續費={order.executed.comm:.2f}"
            )
        self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.log(f"[損益] 毛利={trade.pnl:.2f}, 淨利={trade.pnlcomm:.2f}")
            self.trade_log.append({
                "exit_date": self.data.datetime.date(0).isoformat(),
                "pnl": trade.pnl,
                "pnlcomm": trade.pnlcomm,
                "gap_mode": self.p.gap_mode,
            })

    def next(self):
        if self.p.mode == "1min":
            self._next_1min()
        else:
            self._next_daily()

    def _next_1min(self):
        """1分K 模式：在開盤第一根 bar 後確認跳空，當日收盤前強制出場"""
        dt = self.data.datetime.datetime(0)
        current_day = dt.date()
        bar_time = dt.time()

        # 每天開始時重置旗標
        if current_day != self._current_day:
            self._entered_today = False
            self._current_day = current_day

        # 強制出場（13:25）
        if self.position and self.order is None:
            if bar_time.hour == self.p.exit_hour and bar_time.minute >= self.p.exit_minute:
                self.log(f"[強制出場] 日內收盤出場")
                self.order = self.close()
                return

        # 開盤第一根結束後（09:01）計算跳空
        if not (bar_time.hour == 9 and bar_time.minute == 1):
            return

        if self._entered_today or self.position or self.order:
            return

        self._evaluate_gap()

    def _next_daily(self):
        """日K 模式：每天開盤時評估跳空，當天收盤賣出"""
        if self.order:
            return

        # 已持倉：隔天立即賣出
        if self.position:
            self.order = self.close()
            return

        if len(self) < self.p.atr_period + 1:
            return

        self._evaluate_gap()

    def _evaluate_gap(self):
        """
        核心跳空評估邏輯（日K / 1分K 共用）。
        根據 gap_mode 決定是否進場與方向。
        """
        if self.p.mode == "daily":
            # 日K 模式：今日開盤 vs 昨日收盤
            today_open = self.data.open[0]
            yesterday_close = self.data.close[-1]
        else:
            # 1分K 模式：當日開盤 bar 的 open vs 前一個交易日最後 close
            today_open = self.data.open[0]
            yesterday_close = self.data.close[-1]

        if yesterday_close <= 0:
            return

        current_atr = self.atr[0]
        if current_atr <= 0:
            return

        gap = today_open - yesterday_close
        gap_ratio = gap / current_atr  # 跳空幅度（以 ATR 為單位）

        if self.p.gap_mode == "continuation":
            # 順勢：正跳空超過 1x ATR -> 開盤追進
            if gap_ratio >= self.p.gap_continuation_k:
                self.log(
                    f"[順勢跳空] 今開={today_open:.2f}, 昨收={yesterday_close:.2f}, "
                    f"跳空幅度={gap:.2f} ({gap_ratio:.2f}x ATR) -> 買進"
                )
                self.order = self.buy()
                self._entered_today = True

        elif self.p.gap_mode == "fill":
            # 逆勢回補：負跳空（向下）超過 1.5x ATR -> 視為超賣，買進賭回補
            if gap_ratio <= -self.p.gap_fill_k:
                self.log(
                    f"[逆勢回補] 今開={today_open:.2f}, 昨收={yesterday_close:.2f}, "
                    f"跳空幅度={gap:.2f} ({gap_ratio:.2f}x ATR) -> 逆勢買進"
                )
                self.order = self.buy()
                self._entered_today = True
            # 正跳空過大 -> 代表已跳高，溢價消失，今日不進場（不需額外處理，直接跳過）
            elif gap_ratio >= self.p.gap_fill_k:
                self.log(
                    f"[跳空過大濾除] 跳空幅度={gap_ratio:.2f}x ATR，溢價消失，今日不進場"
                )

    def log(self, txt: str):
        dt = self.data.datetime.datetime(0)
        print(f"[策略二-跳空] {dt.isoformat()} | {txt}")
