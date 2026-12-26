"""Rebuild auditable CSV outputs from the four Olist source CSVs."""
import argparse
import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = {
    "orders": ("olist_orders_dataset.csv", ("order_id", "order_status", "order_purchase_timestamp")),
    "items": ("olist_order_items_dataset.csv", ("order_id", "product_id", "price")),
    "products": ("olist_products_dataset.csv", ("product_id", "product_category_name")),
    "translations": ("product_category_name_translation.csv", ("product_category_name", "product_category_name_english")),
}


def rebuild(raw):
    with sqlite3.connect(":memory:") as conn:
        for table, (filename, fields) in INPUTS.items():
            conn.execute(f"CREATE TABLE {table} ({', '.join(field + ' TEXT' for field in fields)})")
            with (raw / filename).open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.DictReader(stream)
                placeholders = ", ".join("?" for _ in fields)
                conn.executemany(f"INSERT INTO {table} VALUES ({placeholders})",
                                 (tuple(row[field] for field in fields) for row in rows))
            if table != "items":
                conn.execute(f"CREATE UNIQUE INDEX idx_{table} ON {table} ({fields[0]})")
        conn.executescript((ROOT / "analysis.sql").read_text())
        for name, order in (("monthly", "month"), ("monthly_category", "month, category"),
                            ("category_mom", "delta_cents, category")):
            rows = conn.execute(f"SELECT * FROM {name} ORDER BY {order}")
            with (ROOT / "data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow([column[0] for column in rows.description])
                writer.writerows(rows)
        assert conn.execute("SELECT SUM(delta_cents) FROM category_mom").fetchone()[0] == conn.execute(
            "SELECT SUM(CASE month WHEN '2018-08' THEN sales_cents ELSE -sales_cents END) "
            "FROM monthly WHERE month IN ('2018-07','2018-08')"
        ).fetchone()[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    rebuild(parser.parse_args().raw)
