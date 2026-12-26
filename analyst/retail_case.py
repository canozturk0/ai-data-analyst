"""Prioritize cancellation reviews using the Online Retail product snapshot."""

from pathlib import Path

import pandas as pd

SOURCE = "https://archive.ics.uci.edu/dataset/352/online+retail"
SNAPSHOT = Path(__file__).with_name("data") / "online_retail_products.csv"


def load_products() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT, dtype={"StockCode": str})


def prioritize(products: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    eligible = products.loc[
        products["sales_invoices"].ge(30) & products["cancel_invoices"].ge(5)
        & products["gross"].gt(0)
    ].copy()
    eligible["rate"] = eligible["cancelled"] / eligible["gross"]
    benchmark = float(eligible["rate"].median())
    ranked = eligible.loc[eligible["rate"].ge(benchmark)].sort_values(
        ["cancelled", "rate", "StockCode"], ascending=[False, False, True]
    )
    return ranked.head(5), benchmark
