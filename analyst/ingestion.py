"""Load tabular data into a bounded, consistently labelled DataFrame."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
from defusedxml.common import DefusedXmlException
from openpyxl.utils.exceptions import InvalidFileException
from sklearn.datasets import load_diabetes, load_wine

MAX_UPLOAD_MB = 15
MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_CELLS = 1_000_000
MAX_WORKBOOK_BYTES = 80 * 1024**2
DELIMITERS = ",;\t|"
EXCEL_ERRORS = (
    BadZipFile, DefusedXmlException, InvalidFileException, KeyError, NotImplementedError,
    OSError, OverflowError, RuntimeError, SyntaxError, TypeError, ValueError,
)


class DatasetError(ValueError):
    """A user-facing problem with an input file."""


def demo_data() -> pd.DataFrame:
    dataset = load_diabetes(as_frame=True, scaled=False)
    return dataset.frame.copy()


def wine_data() -> pd.DataFrame:
    return load_wine(as_frame=True).frame.copy()


def _check_payload(payload: bytes) -> None:
    if not payload:
        raise DatasetError("Dosya boş.")
    if len(payload) > MAX_UPLOAD_MB * 1024**2:
        raise DatasetError(f"Dosya boyutu {MAX_UPLOAD_MB} MB sınırını aşıyor.")


def _check_shape(rows: int, columns: int) -> None:
    if columns > MAX_COLUMNS or rows > MAX_ROWS or rows * columns > MAX_CELLS:
        raise DatasetError(
            f"Dosya sınırı aşıldı. En fazla {MAX_ROWS:,} satır, "
            f"{MAX_COLUMNS} sütun ve {MAX_CELLS:,} hücre yüklenebilir."
        )


def _column_names(header) -> list[str]:
    names = [
        "" if pd.isna(value) else str(value).strip()
        for value in header
    ]
    if not names or any(not name for name in names):
        raise DatasetError("İlk satırdaki her sütun için bir başlık girin.")
    if len(set(names)) != len(names):
        raise DatasetError("Sütun başlıkları benzersiz olmalı.")
    return names


def _open_excel(payload: bytes) -> pd.ExcelFile:
    _check_payload(payload)
    try:
        with ZipFile(BytesIO(payload)) as archive:
            size = sum(entry.file_size for entry in archive.infolist())
            if size > MAX_WORKBOOK_BYTES:
                raise DatasetError("Excel dosyasının açılmış boyutu sınırı aşıyor.")
        return pd.ExcelFile(BytesIO(payload), engine="openpyxl")
    except DatasetError:
        raise
    except EXCEL_ERRORS as error:
        raise DatasetError("Dosya geçerli bir .xlsx çalışma kitabı olarak açılamadı.") from error


def excel_sheets(payload: bytes) -> list[str]:
    with _open_excel(payload) as workbook:
        return workbook.sheet_names


def _read_excel(payload: bytes, sheet: str | None) -> pd.DataFrame:
    try:
        with _open_excel(payload) as workbook:
            page = 0 if sheet is None else sheet
            header = workbook.parse(sheet_name=page, header=None, nrows=1, keep_default_na=False)
            if header.empty:
                raise DatasetError("Seçilen Excel sayfasında veri yok.")
            names = _column_names(header.iloc[0])
            _check_shape(0, len(names))
            max_rows = min(MAX_ROWS, MAX_CELLS // len(names))
            data = workbook.parse(
                sheet_name=page, nrows=max_rows + 1, keep_default_na=False, na_values=[""]
            )
    except DatasetError:
        raise
    except EXCEL_ERRORS as error:
        raise DatasetError("Seçilen Excel sayfası okunamadı.") from error
    if len(data.columns) != len(names):
        raise DatasetError("Excel'de veri içeren tüm sütunların ilk satırında başlık olmalı.")
    data.columns = names
    return data


def _read_csv(payload: bytes, delimiter: str | None, decimal: str) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1254"):
        try:
            content = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DatasetError("CSV dosyasını UTF-8 veya Windows-1254 kodlamasıyla kaydedin.")
    if "\x00" in content:
        raise DatasetError("CSV dosyasını UTF-8 veya Windows-1254 kodlamasıyla kaydedin.")

    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(content[:8192], delimiters=DELIMITERS).delimiter
        except csv.Error:
            delimiter = ","

    reader = csv.reader(StringIO(content, newline=""), delimiter=delimiter, strict=True)
    try:
        header = next((row for row in reader if row), [])
        names = _column_names(header)
        _check_shape(0, len(names))
        normalized = StringIO(newline="")
        writer = csv.writer(normalized, quoting=csv.QUOTE_ALL)
        rows = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(names):
                raise DatasetError(
                    f"CSV satır {reader.line_num} farklı sayıda alan içeriyor. "
                    "Ayırıcı seçimini ve satırı kontrol edin."
                )
            rows += 1
            _check_shape(rows, len(names))
            writer.writerow(row)
        normalized.seek(0)
        data = pd.read_csv(
            normalized, decimal=decimal, keep_default_na=False, na_values=[""],
            names=names, header=None, float_precision="round_trip",
        )
    except (csv.Error, pd.errors.ParserError) as error:
        raise DatasetError("CSV biçimi okunamadı. Ayırıcıyı ve tırnak işaretlerini kontrol edin.") from error
    return data


def read_dataset(
    name: str,
    payload: bytes,
    *,
    sheet: str | None = None,
    delimiter: str | None = None,
    decimal: str = ".",
) -> pd.DataFrame:
    _check_payload(payload)
    extension = Path(name).suffix.lower()
    if extension == ".csv":
        frame = _read_csv(payload, delimiter, decimal)
    elif extension == ".xlsx":
        frame = _read_excel(payload, sheet)
    else:
        raise DatasetError("Desteklenen dosya türleri .csv ve .xlsx.")
    if frame.empty:
        raise DatasetError("Veri satırı bulunamadı.")
    _check_shape(*frame.shape)
    return frame
