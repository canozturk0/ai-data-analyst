from io import BytesIO
from pathlib import Path

import streamlit as st
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_pdf_download_contains_current_real_dataset_and_analyses(monkeypatch):
    captured = {}
    download_button = st.download_button

    def capture(*args, **kwargs):
        if kwargs.get("key") == "download-report":
            captured["build"] = kwargs["data"]
        return download_button(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app = AppTest.from_file(str(APP)).run()
    app.button(key="ml-run").click().run()
    app.tabs[6].button[0].click().run()
    assert not app.exception
    pdf = PdfReader(BytesIO(captured["build"]()))
    text = "\n".join(page.extract_text() for page in pdf.pages)
    for expected in ("Diabetes", "442 satır", "Sütun profili", "Medyan", "Hipotez testi",
                     "Basit doğrusal regresyon", "Ridge regresyon", "SQLite sorgu sonucu",
                     "Gözlem sayısı", "Sayfa 1"):
        assert expected in text

    app.sidebar.selectbox[0].set_value("Wine").run()
    text = "\n".join(page.extract_text() for page in PdfReader(BytesIO(captured["build"]())).pages)
    assert "178 satır" in text
    assert "Ridge regresyon" not in text
    assert "SQLite sorgu sonucu" not in text
