"""
matplotlib 中文字型統一設定模組
在任何需要輸出圖表的腳本頂部 import 此模組即可：
    from scripts.chart_style import apply_chinese_style
    apply_chinese_style()
"""
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def apply_chinese_style():
    """
    套用支援中文的 matplotlib 全域樣式。
    優先使用「微軟正黑體」（Microsoft JhengHei），
    依序 fallback 至 Microsoft YaHei、MingLiU、SimHei。
    """
    # 候選字型清單（依優先順序排列）
    candidates = [
        "Microsoft JhengHei",   # 微軟正黑體（繁體中文，Windows 內建）
        "Microsoft YaHei",      # 微軟雅黑（簡體中文，Windows 內建）
        "MingLiU",              # 新細明體
        "SimHei",               # 黑體（簡中）
        "Noto Sans CJK TC",     # Google Noto（Linux/macOS）
        "PingFang TC",          # macOS 繁體中文
    ]

    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)

    if chosen is None:
        print("[chart_style] 警告：找不到中文字型，圖表中文可能顯示為方塊。")
        return

    plt.rcParams.update({
        "font.family":           "sans-serif",
        "font.sans-serif":       [chosen, "DejaVu Sans"],
        "axes.unicode_minus":    False,   # 修正負號顯示為方塊的問題
        "figure.dpi":            150,
        "savefig.dpi":           150,
        "savefig.bbox":          "tight",
    })
    print(f"[chart_style] 已套用中文字型：{chosen}")
