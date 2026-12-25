"""Profile and clean a dataset in a fixed, auditable order."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


def finite_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    missing = frame.isna().sum()
    return pd.DataFrame({
        "Sütun": frame.columns,
        "Veri tipi": frame.dtypes.astype(str).to_numpy(),
        "Eksik": missing.to_numpy(),
        "Eksik (%)": (missing / len(frame) * 100).round(2).to_numpy(),
        "Benzersiz": frame.nunique(dropna=True).to_numpy(),
    })


def descriptive_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = finite_numeric(frame)
    if numeric.shape[1] == 0:
        return pd.DataFrame()
    return numeric.describe().T.rename(columns={
        "count": "N", "mean": "Ortalama", "std": "Std. sapma", "min": "Min",
        "25%": "Q1", "50%": "Medyan", "75%": "Q3", "max": "Maks",
    })


@dataclass(frozen=True)
class CleaningRules:
    normalize_whitespace: bool = False
    replace_infinities: bool = False
    drop_duplicates: bool = False
    missing_strategy: str = "keep"


def _strip_text(value):
    if isinstance(value, str):
        return value.strip() or pd.NA
    return value


def clean_dataset(frame: pd.DataFrame, rules: CleaningRules) -> tuple[pd.DataFrame, dict[str, int]]:
    if rules.missing_strategy not in {"keep", "drop", "median"}:
        raise ValueError("Bilinmeyen eksik değer stratejisi.")

    cleaned = frame.copy()
    audit = {}
    if rules.normalize_whitespace:
        changed = 0
        for name in cleaned.select_dtypes(include=["object", "string"]):
            column = cleaned[name]
            changed += sum(isinstance(value, str) and (not value or value != value.strip()) for value in column)
            cleaned[name] = column.map(_strip_text)
        audit["Düzenlenen metin hücresi"] = changed

    if rules.replace_infinities:
        numeric = cleaned.select_dtypes(include="number")
        audit["Eksik olarak işaretlenen sonsuz değer"] = int(numeric.isin([np.inf, -np.inf]).sum().sum())
        for name, column in finite_numeric(cleaned).items():
            cleaned[name] = column

    if rules.drop_duplicates:
        previous_rows = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        audit["Kaldırılan tekrar satırı"] = previous_rows - len(cleaned)

    if rules.missing_strategy == "drop":
        previous_rows = len(cleaned)
        cleaned = cleaned.dropna()
        audit["Eksik değer nedeniyle kaldırılan satır"] = previous_rows - len(cleaned)
    elif rules.missing_strategy == "median":
        medians = finite_numeric(cleaned).median().dropna()
        filled = 0
        for name, median in medians.items():
            missing = int(cleaned[name].isna().sum())
            if missing:
                cleaned[name] = cleaned[name].astype("float64").fillna(median)
            filled += missing
        audit["Medyan ile doldurulan hücre"] = filled

    return cleaned.reset_index(drop=True), audit


def export_csv(frame: pd.DataFrame) -> bytes:
    def text_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    safe = frame.copy()
    for name in safe.select_dtypes(include=["object", "string"]):
        safe[name] = safe[name].map(text_cell)
    safe.columns = [text_cell(name) for name in safe.columns]
    return safe.to_csv(index=False).encode("utf-8-sig")
