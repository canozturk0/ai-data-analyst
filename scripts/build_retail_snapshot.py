"""Rebuild the product-level snapshot from the UCI Online Retail workbook."""
import argparse
from pathlib import Path

import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "analyst/data/online_retail_products.csv"
FIELDS = ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice"]


def build(path: Path) -> pd.DataFrame:
    rows = pd.read_excel(path, usecols=FIELDS, dtype={"InvoiceNo": str, "StockCode": str})
    rows["StockCode"] = rows["StockCode"].str.strip().str.upper()
    rows = rows.loc[
        rows["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]{0,2}", na=False)
        & rows["InvoiceNo"].notna() & rows["UnitPrice"].gt(0)
    ].copy()
    cancelled = rows["InvoiceNo"].str.upper().str.startswith("C")
    sales = rows.loc[~cancelled & rows["Quantity"].gt(0)].copy()
    returns = rows.loc[cancelled & rows["Quantity"].lt(0)].copy()
    for table in (sales, returns):
        table["amount"] = table["Quantity"].abs() * table["UnitPrice"]
    grouped = sales.groupby("StockCode").agg(
        gross=("amount", "sum"), sales_invoices=("InvoiceNo", "nunique")
    )
    descriptions = sales.dropna(subset=["Description"]).drop_duplicates("StockCode", keep="last")
    grouped["product"] = descriptions.set_index("StockCode")["Description"].str.strip()
    grouped = grouped.join(returns.groupby("StockCode").agg(
        cancelled=("amount", "sum"), cancel_invoices=("InvoiceNo", "nunique")
    )).fillna({"cancelled": 0, "cancel_invoices": 0, "product": ""})
    grouped["cancel_invoices"] = grouped["cancel_invoices"].astype(int)
    return grouped.reset_index()[["StockCode", "product", "gross", "cancelled", "sales_invoices", "cancel_invoices"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    build(args.workbook).to_csv(OUTPUT, index=False, float_format="%.6f")
