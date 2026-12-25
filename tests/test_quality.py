import numpy as np
import pandas as pd

from analyst.quality import CleaningRules, clean_dataset, column_profile, descriptive_statistics, export_csv


def test_cleaning_order_and_audit_preserve_source():
    raw = pd.DataFrame({
        "Grup": [" A", "A", "B", "C", "  "],
        "Tutar": [10.0, 10.0, 50.0, np.inf, np.nan],
    })
    original = raw.copy()
    cleaned, audit = clean_dataset(raw, CleaningRules(True, True, True, "median"))
    pd.testing.assert_frame_equal(original, raw)
    assert cleaned["Tutar"].tolist() == [10, 50, 30, 30]
    assert pd.isna(cleaned.iloc[3]["Grup"])
    assert list(audit.values()) == [2, 1, 1, 2]


def test_median_uses_finite_values_and_leaves_all_missing_columns():
    raw = pd.DataFrame({
        "Mixed": [2.0, np.inf, np.nan],
        "Empty": [np.nan] * 3,
        "Text": ["a", None, "b"],
    })
    cleaned, audit = clean_dataset(raw, CleaningRules(missing_strategy="median"))
    assert cleaned["Mixed"].tolist() == [2.0, np.inf, 2.0]
    assert cleaned["Empty"].isna().all()
    assert pd.isna(cleaned.at[1, "Text"])
    assert audit["Medyan ile doldurulan hücre"] == 1


def test_removing_incomplete_rows_can_return_empty_frame():
    frame = pd.DataFrame({"a": [np.nan]})
    cleaned, audit = clean_dataset(frame, CleaningRules(missing_strategy="drop"))
    assert cleaned.empty
    assert cleaned.columns.tolist() == ["a"]
    assert audit["Eksik değer nedeniyle kaldırılan satır"] == 1


def test_profile_and_descriptive_statistics():
    raw = pd.DataFrame({"x": [1, 3, np.inf, np.nan], "kind": ["A", "A", "B", None]})
    assert column_profile(raw)["Eksik (%)"].tolist() == [25, 25]
    summary = descriptive_statistics(raw)
    assert summary.at["x", "N"] == 2
    assert summary.at["x", "Medyan"] == 2
    assert np.isclose(summary.at["x", "Std. sapma"], np.sqrt(2))


def test_csv_escapes_formula_like_text_and_preserves_negative_numbers():
    frame = pd.DataFrame({"=label": [" +123", "Normal"], "number": [-10, 20]})
    csv = export_csv(frame).decode("utf-8-sig").splitlines()
    assert csv == ["'=label,number", "' +123,-10", "Normal,20"]
