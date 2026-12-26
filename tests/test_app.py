from io import BytesIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_demo_opens_and_renders_profile():
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Veri profili", "Temizleme", "Görselleştirme", "Hipotez testleri", "Regresyon",
        "Makine öğrenmesi", "SQL ve Gemini", "PDF rapor", "Perakende analizi",
    ]
    assert [metric.value for metric in app.tabs[0].metric] == ["442", "11", "0", "0"]
    assert len(app.tabs[2].get("vega_lite_chart")) == 1
    app.checkbox[2].check().run()
    assert not app.exception
    assert any("Kaldırılan tekrar satırı" in block.value for block in app.markdown)


def test_upload_view_accepts_files_and_empty_selection():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Dosya yükle").run()
    assert not app.exception
    assert app.info[0].value == "Analize başlamak için bir dosya yükleyin."


def test_uploaded_csv_feeds_profile_cleaning_and_category_chart():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Dosya yükle").run()
    app.get("file_uploader")[0].upload("sales.csv", b"team,value\nA,2\nA,2\nB,\n").run()
    assert not app.exception
    assert [metric.value for metric in app.tabs[0].metric] == ["3", "2", "1", "1"]
    assert app.text[0].value == "Veri seti · sales.csv"

    app.checkbox[2].check().run()
    app.tabs[1].selectbox[0].set_value("Eksik değeri olan satırları kaldır").run()
    pd.testing.assert_frame_equal(
        app.tabs[1].dataframe[0].value, pd.DataFrame({"team": ["A"], "value": [2.0]})
    )
    app.tabs[2].selectbox[0].set_value("Kategori sıklığı").run()
    assert not app.exception
    assert len(app.tabs[2].get("vega_lite_chart")) == 1
    assert app.tabs[2].caption[0].value == "1 kategori · 1 gözlem"


def test_switching_excel_sheets_updates_profile():
    workbook = BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame({"x": [1]}).to_excel(writer, sheet_name="İlk", index=False)
        pd.DataFrame({"x": [1, 3], "y": [2, 5]}).to_excel(writer, sheet_name="İkinci", index=False)

    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Dosya yükle").run()
    app.get("file_uploader")[0].upload("sales.xlsx", workbook.getvalue()).run()
    assert app.metric[0].value == "1"
    app.sidebar.selectbox[0].set_value("İkinci").run()
    assert not app.exception
    assert app.metric[0].value == "2"
    app.tabs[2].selectbox[0].set_value("İki değişken (saçılım)").run()
    assert not app.exception
    assert app.tabs[2].caption[0].value == "2 tam gözlem · 2 nokta gösteriliyor"


def test_diabetes_analysis_tabs_render_real_results_and_welch_controls():
    app = AppTest.from_file(str(APP)).run()
    hypothesis, regression = app.tabs[3:5]
    assert hypothesis.metric[0].value == "0.58645"
    assert regression.metric[0].value == "442"
    assert regression.metric[1].value == "0.34392"
    assert len(regression.get("vega_lite_chart")) == 2
    assert {"%95 GA alt", "%95 GA üst"} <= set(regression.dataframe[0].value.columns)

    app.selectbox(key="hypothesis-kind").set_value("Welch t-testi (bağımsız gruplar)").run()
    assert not app.exception
    assert app.selectbox(key="welch-group").value == "sex"
    assert float(app.tabs[3].metric[0].value) == -6.6454
    assert float(app.tabs[3].metric[1].value) == 0.36744
    assert any("Grup A n = 235 · Grup B n = 207" in item.value for item in app.tabs[3].caption)


def test_uploaded_data_cleaning_updates_analysis_samples():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Dosya yükle").run()
    app.get("file_uploader")[0].upload("pairs.csv", b"x,y\n1,2\n2,\n3,5\n4,4\n5,8\n").run()
    assert not app.exception
    assert app.tabs[4].metric[0].value == "4"

    app.tabs[1].selectbox[0].set_value("Sayısal eksikleri sütun medyanıyla doldur").run()
    assert not app.exception
    assert app.tabs[4].metric[0].value == "5"
    assert "medyanla doldurulmuş" in app.tabs[4].warning[0].value

    app.selectbox(key="hypothesis-kind").set_value("Eşleştirilmiş t-testi").run()
    assert not app.exception
    assert any("Kullanılan çift 5" in item.value for item in app.tabs[3].caption)


def test_machine_learning_renders_both_demo_comparisons():
    app = AppTest.from_file(str(APP)).run()
    app.button(key="ml-run").click().run()
    assert not app.exception
    regression = app.tabs[5]
    assert set(regression.dataframe[0].value.columns) == {"Model", "MAE", "RMSE", "R²"}
    assert len(regression.get("vega_lite_chart")) == 1

    app.sidebar.selectbox[0].set_value("Wine").run()
    assert not app.exception
    assert not app.tabs[5].dataframe
    app.button(key="ml-run").click().run()
    assert not app.exception
    classification = app.tabs[5]
    assert "Makro F1" in classification.dataframe[0].value
    assert classification.dataframe[1].value.to_numpy().sum() == 36
    app.selectbox(key="ml-detail").set_value("Temel model (çoğunluk sınıfı)").run()
    assert not app.exception
    baseline_matrix = app.tabs[5].dataframe[1].value
    assert baseline_matrix.to_numpy().sum() == 36
    assert (baseline_matrix.sum() > 0).sum() == 1


def test_machine_learning_uses_uploaded_source_and_drops_missing_targets():
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.radio[0].set_value("Dosya yükle").run()
    rows = "".join(f"{i},{'a' if i % 2 else 'b'}\n" for i in range(30))
    data = ("feature,label\n" + rows + "90,\n").encode()
    app.get("file_uploader")[0].upload("classes.csv", data).run()
    app.tabs[1].selectbox[0].set_value("Eksik değeri olan satırları kaldır").run()
    app.button(key="ml-run").click().run()
    assert not app.exception
    assert any("çıkarılan 1" in item.value for item in app.tabs[5].caption)
    assert app.tabs[5].dataframe[1].value.to_numpy().sum() == 6


def test_sql_streamlit_runs_manual_query_and_hides_stale_results():
    app = AppTest.from_file(str(APP)).run()
    view = app.tabs[6]
    view.button[0].click().run()
    assert not app.exception
    assert app.tabs[6].dataframe[-1].value.iloc[0, 0] == 442
    app.sidebar.selectbox[0].set_value("Wine").run()
    assert len(app.tabs[6].dataframe) == 1
    app.tabs[6].button[0].click().run()
    assert app.tabs[6].dataframe[-1].value.iloc[0, 0] == 178


def test_gemini_key_is_optional_for_manual_sql(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = AppTest.from_file(str(APP)).run()
    app.secrets["GEMINI_API_KEY"] = ""
    app.radio(key="sql-mode").set_value("Türkçe soru sor").run()
    assert not app.exception
    assert app.text_input(key="sql-gemini-api-key").type == "text_input"
    assert app.tabs[6].button[0].proto.disabled
    app.radio(key="sql-mode").set_value("SQL yaz").run()
    assert not app.tabs[6].button[0].proto.disabled


def test_gemini_streamlit_verified_claims_on_real_wine(monkeypatch):
    import json
    import requests
    from test_sql_gemini import GeminiResponse

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    responses = iter([
        {"status": "query", "sql": "SELECT COUNT(*) AS adet FROM veri"},
        {"claims": [
            {"kind": "cell", "row": 1, "column": 1, "value": "178"},
            {"kind": "cell", "row": 1, "column": 1, "value": "200"},
        ]},
    ])
    sent = []

    def post(_url, **kwargs):
        sent.append(json.loads(kwargs["json"]["contents"][0]["parts"][0]["text"]))
        return GeminiResponse(next(responses))

    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file(str(APP)).run()
    app.sidebar.selectbox[0].set_value("Wine").run()
    app.radio(key="sql-mode").set_value("Türkçe soru sor").run()
    app.tabs[6].text_area[0].set_value("Şarap veri setinde kaç gözlem var?")
    app.tabs[6].button[0].click().run()
    assert not app.exception
    assert app.tabs[6].dataframe[-1].value.iloc[0, 0] == 178
    assert len(sent) == 1 and "rows" not in sent[0]

    app.button(key="sql-verify").click().run()
    assert not app.exception
    assert any("“adet” = 178" in item.value for item in app.tabs[6].text)
    assert all("200" not in item.value for item in app.tabs[6].text)
    assert "1 iddia çıkarıldı" in app.tabs[6].warning[0].value
    assert sent[1]["rows"] == [["178"]]
