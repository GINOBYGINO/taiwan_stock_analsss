"""
台灣股市（零股）手續費與交易稅模型
精確模擬台股零股交易的真實成本：
- 買進手續費：0.1425%，最低收取 1 元（已比較折扣後，以實際券商優惠為準）
- 賣出手續費：0.1425%，最低收取 1 元
- 證券交易稅（僅賣出時收取）：ETF 為 0.1%，一般股票為 0.3%

此模型透過 Backtrader 的 CommInfoBase 介面實現，
讓 Backtrader 的 Cerebro 能自動在每筆交易時扣除正確費用。
"""
import backtrader as bt


class TWStockCommission(bt.CommInfoBase):
    """
    台灣股票（含 ETF）交易成本模型。

    Params:
        commission:   手續費率 (預設 0.001425，即 0.1425%)
        min_comm:     最低手續費（元），預設 1 元，模擬優惠券商
        tax_rate:     證交稅率，ETF 為 0.001，一般股票為 0.003
        stocklike:    設為 True，讓 Backtrader 以股票模式計算（非期貨保證金）
        commtype:     設為 COMM_PERC，以百分比計算手續費
    """

    params = (
        ("commission", 0.001425),
        ("min_comm", 1.0),
        ("tax_rate", 0.001),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size: float, price: float, pseudoexec: bool) -> float:
        """
        計算單筆買進或賣出的手續費。
        手續費 = max(成交金額 * 手續費率, 最低手續費)
        """
        trade_value = abs(size) * price
        comm = trade_value * self.p.commission
        return max(comm, self.p.min_comm)

    def get_credit_interest(self, data, pos, dt):
        """不使用融資，利息設為 0。"""
        return 0.0

    def getoperationcost(self, size: float, price: float) -> float:
        """
        計算賣出時的額外費用（證交稅）。
        Backtrader 在賣出時呼叫此方法，將稅金加入總成本。
        證交稅 = 成交金額 * 稅率（只在賣出時收取）
        """
        trade_value = abs(size) * price
        return trade_value * self.p.tax_rate


class TWStockSlippage(bt.Sizer):
    """
    滑價模擬 Sizer（用於零股流動性不足場景）。
    此類別作為文件說明用途，實際滑價透過 cerebro.broker.set_slippage_perc() 設定。

    台股零股建議滑價設定：
    - 買進：成交價 * 1.001（高估 0.1%）
    - 賣出：成交價 * 0.999（低估 0.1%）
    建議使用 cerebro.broker.set_slippage_perc(perc=0.001, slip_open=True) 實現。
    """
    pass


class CryptoCommission(bt.CommInfoBase):
    """
    加密貨幣交易所手續費模型（百分比計費，無最低手續費與證交稅）。
    """

    params = (
        ("commission", 0.001),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size: float, price: float, pseudoexec: bool) -> float:
        return abs(size) * price * self.p.commission

    def getoperationcost(self, size: float, price: float) -> float:
        return 0.0


class FractionalSizer(bt.Sizer):
    """
    支援小數單位的部位計算器（適用加密貨幣等高單價標的）。
    """

    params = (
        ("ratio", 0.95),
        ("max_cash", None),
        ("precision", 6),
    )

    def _getsizing(self, comminfo, cash, data, isbuy):
        if not isbuy:
            position = self.broker.getposition(data)
            return position.size

        current_price = data.close[0]
        if current_price <= 0:
            return 0

        available_cash = cash * self.p.ratio
        if self.p.max_cash is not None:
            available_cash = min(available_cash, self.p.max_cash)

        units = available_cash / current_price
        return round(units, self.p.precision)


class FixedCapitalSizer(bt.Sizer):
    """
    固定資金部位計算器：每次交易使用固定比例的可用資金。

    此 Sizer 解決小資金（如 1 萬台幣）下的核心問題：
    - 防止因連續訊號觸發而超額下單（違約交割防呆）
    - 自動以「目前可用現金 * ratio」計算最大可買股數
    - 對零股取整數股（floor），確保不會下單超出帳戶資金

    Params:
        ratio:     使用可用資金的比例，預設 0.95（保留 5% 緩衝）
        max_cash:  絕對上限（元），預設 None（不限制）
    """

    params = (
        ("ratio", 0.95),
        ("max_cash", None),
    )

    def _getsizing(self, comminfo, cash, data, isbuy):
        if not isbuy:
            # 賣出時回傳當前持有全部股數
            position = self.broker.getposition(data)
            return position.size

        current_price = data.close[0]
        if current_price <= 0:
            return 0

        available_cash = cash * self.p.ratio
        if self.p.max_cash is not None:
            available_cash = min(available_cash, self.p.max_cash)

        # 計算可買股數（取整數，零股不需要以 1000 股為單位）
        shares = int(available_cash / current_price)
        return shares
