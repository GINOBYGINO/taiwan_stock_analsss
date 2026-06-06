"""標的代號相關的資料 / 模型 / 結果路徑輔助函式"""
import os

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

SYMBOL_EARLIEST_START = {
    "00946": "2024-06-01",
    "BTC-USD": "2017-01-01",
    "ETH-USD": "2017-07-01",
}


def normalize_symbol(symbol: str) -> str:
    return symbol.upper().strip()


def tw_daily_csv(symbol: str) -> str:
    return os.path.join(DATA_DIR, f"{normalize_symbol(symbol)}_daily.csv")


def tw_1min_csv(symbol: str) -> str:
    return os.path.join(DATA_DIR, f"{normalize_symbol(symbol)}_1min.csv")


def ml_dataset_csv(symbol: str) -> str:
    return os.path.join(DATA_DIR, f"ml_dataset_{normalize_symbol(symbol)}.csv")


def ml_model_pkl(symbol: str) -> str:
    return os.path.join(MODELS_DIR, f"ml_filter_{normalize_symbol(symbol)}.pkl")


def ml_model_variant_pkl(symbol: str, variant: str) -> str:
    return os.path.join(MODELS_DIR, f"ml_filter_{normalize_symbol(symbol)}_{variant}.pkl")
