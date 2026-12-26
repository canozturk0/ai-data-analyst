from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from analyst.retail_case import load_products, prioritize


def test_online_retail_matches_independent_workbook_sql():
    products = load_products()
    top, median = prioritize(products)
    assert len(products) == 3791
    assert list(top.StockCode) == ["23166", "22423", "85123A", "23113", "21175"]
    assert list(top.cancelled) == pytest.approx([77479.64, 9722.55, 6624.30, 4803.06, 3775.33])
    assert list(top.cancel_invoices) == [10, 180, 42, 6, 7]
    assert list(top.rate) == pytest.approx([.94833253, .05572149, .06221678, .81844764, .13944449])
    assert median == pytest.approx(.0206037768)


def test_streamlit_retail_shows_five_products_and_reasons():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    assert not app.exception
    retail = app.tabs[-1]
    assert retail.label == "Perakende analizi"
    assert len(retail.dataframe[0].value) == 5
    assert len(retail.text) == 5
    assert "23166" in retail.text[0].value
    assert any("94.83%" in caption.value for caption in retail.caption)
