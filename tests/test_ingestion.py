from io import BytesIO

import pandas as pd
import pytest

from analyst import ingestion
from analyst.ingestion import DatasetError, demo_data, excel_sheets, read_dataset


def test_turkish_csv_and_missing_values():
    raw = 'İlçe;Ölçüm;Kod\n"Çankaya; merkez";12,5;NA\nGölbaşı;;B\n'
    data = read_dataset("veri.CSV", raw.encode("cp1254"), decimal=",")
    assert data.columns.tolist() == ["İlçe", "Ölçüm", "Kod"]
    assert data["İlçe"].tolist() == ["Çankaya; merkez", "Gölbaşı"]
    assert data.at[0, "Ölçüm"] == 12.5
    assert pd.isna(data.at[1, "Ölçüm"])
    assert data.at[0, "Kod"] == "NA"


def test_csv_single_column_and_quoted_multiline():
    data = read_dataset("x.csv", b'Note\r\n"first\nsecond"\r\n\r\n"  "\r\n')
    assert data["Note"].tolist() == ["first\nsecond", "  "]


@pytest.mark.parametrize(("raw", "message"), [
    (b"", "Dosya boş"),
    (b"a,b\n", "Veri satırı"),
    (b"a,b\n1,2,3\n", "farklı sayıda"),
    (b"a,a\n1,2\n", "benzersiz"),
    (b"a,\n1,2\n", "başlık"),
])
def test_rejects_invalid_csv(raw, message):
    with pytest.raises(DatasetError, match=message):
        read_dataset("x.csv", raw, delimiter=",")


def test_csv_checks_cell_limit_without_truncation(monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_CELLS", 3)
    with pytest.raises(DatasetError, match="sınırı aşıldı"):
        read_dataset("x.csv", b"a,b\n1,2\n3,4\n", delimiter=",")


def test_excel_sheet_selection_and_missing_values():
    workbook = BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame({"A": [12]}).to_excel(writer, sheet_name="İlk", index=False)
        pd.DataFrame({"A": [34, None], "B": ["NA", "x"]}).to_excel(
            writer, sheet_name="İkinci", index=False
        )
    payload = workbook.getvalue()
    assert excel_sheets(payload) == ["İlk", "İkinci"]
    assert read_dataset("veri.xlsx", payload).at[0, "A"] == 12
    data = read_dataset("veri.xlsx", payload, sheet="İkinci")
    assert data.at[0, "A"] == 34
    assert pd.isna(data.at[1, "A"])
    assert data.at[0, "B"] == "NA"


def test_invalid_xlsx_gets_readable_error():
    with pytest.raises(DatasetError, match="çalışma kitabı"):
        read_dataset("invalid.xlsx", b"not a workbook")


def test_demo_roundtrips_through_both_file_types():
    demo = demo_data()
    assert demo.shape == (442, 11)
    assert demo.at[0, "target"] == 151
    csv = read_dataset("demo.csv", demo.to_csv(index=False).encode())
    workbook = BytesIO()
    demo.to_excel(workbook, engine="openpyxl", index=False)
    excel = read_dataset("demo.xlsx", workbook.getvalue())
    for loaded in (csv, excel):
        pd.testing.assert_frame_equal(demo, loaded, check_dtype=False)
