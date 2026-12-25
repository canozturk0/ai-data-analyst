import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from analyst.ingestion import demo_data, wine_data
from analyst.machine_learning import SEED, ModelInputError, compare_models


def test_wine_uses_one_stratified_split_and_beats_baseline():
    data = wine_data()
    result = compare_models(data, task="classification", target="target", features=list(data.columns[:-1]))
    _, expected = train_test_split(data["target"], test_size=0.20, random_state=SEED, stratify=data["target"])
    assert result.class_names == ("0", "1", "2")
    assert result.train_size == 142
    assert len(result.actual) == 36
    assert result.excluded_targets == 0
    np.testing.assert_array_equal(result.actual, expected)
    for model in result.models:
        assert model.metrics["Makro F1"] == pytest.approx(f1_score(result.actual, model.predictions, average="macro"))
    baseline, logistic, forest = result.models
    assert baseline.metrics["Makro F1"] < logistic.metrics["Makro F1"]
    assert baseline.metrics["Makro F1"] < forest.metrics["Makro F1"]


def test_diabetes_metrics_match_the_shared_holdout():
    data = demo_data()
    result = compare_models(data, task="regression", target="target", features=list(data.columns[:-1]))
    _, expected = train_test_split(data["target"], test_size=0.20, random_state=SEED)
    assert result.train_size == 353
    assert len(result.actual) == 89
    np.testing.assert_array_equal(result.actual, expected)
    baseline, ridge, forest = result.models
    assert np.unique(baseline.predictions).size == 1
    for model in result.models:
        assert model.metrics["RMSE"] == pytest.approx(root_mean_squared_error(result.actual, model.predictions))
    assert ridge.metrics["RMSE"] < baseline.metrics["RMSE"]
    assert forest.metrics["RMSE"] < baseline.metrics["RMSE"]


def test_training_only_imputation_with_missing_targets_and_test_only_category(monkeypatch):
    frame = pd.DataFrame({
        "measurement": [1, 2, np.nan, 4, 5, 6, np.inf, 8, 9, 10, 11, 12, 13],
        "region": ["north", "south"] * 6 + [None],
        "target": [3, 7, 6, 12, 20, 17, 30, 35, 40, 44, 49, 55, np.nan],
    })
    train, test = train_test_split(frame.dropna(subset=["target"]), test_size=0.25, random_state=SEED)
    frame.loc[test.index, "region"] = "test-only-region"
    original_fit = SimpleImputer.fit
    calls = []

    def record_fit(imputer, x, y=None):
        calls.append((imputer.strategy, tuple(x.index)))
        return original_fit(imputer, x, y)

    monkeypatch.setattr(SimpleImputer, "fit", record_fit)
    result = compare_models(
        frame, task="regression", target="target", features=["measurement", "region"], test_fraction=0.25
    )
    assert result.excluded_targets == 1
    assert (result.train_size, len(result.actual)) == (9, 3)
    assert {strategy for strategy, _ in calls} == {"median", "most_frequent"}
    assert all(indices == tuple(train.index) for _, indices in calls)
    assert all(np.isfinite(model.predictions).all() for model in result.models)


def test_rejects_target_leakage_and_classes_without_enough_rows():
    frame = pd.DataFrame({"x": range(8), "target": ["common"] * 7 + ["rare"]})
    with pytest.raises(ModelInputError, match="hedef.*farklı"):
        compare_models(frame, task="classification", target="target", features=["target"])
    with pytest.raises(ModelInputError, match="her sınıfta en az iki"):
        compare_models(frame, task="classification", target="target", features=["x"])


def test_constant_test_target_has_defined_errors_without_r_squared():
    data = pd.DataFrame({"x": range(12), "y": np.arange(12, dtype=float)})
    _, test = train_test_split(data, test_size=0.25, random_state=SEED)
    data.loc[test.index, "y"] = 5
    result = compare_models(data, task="regression", target="y", features=["x"], test_fraction=0.25)
    assert all(np.isnan(model.metrics["R²"]) for model in result.models)
    assert all(np.isfinite(model.metrics["RMSE"]) for model in result.models)
