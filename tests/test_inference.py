import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from analyst.inference import (
    AnalysisError,
    linear_regression,
    paired_t_test,
    pearson_test,
    welch_test,
)
from analyst.ingestion import demo_data


def test_diabetes_welch_groups_and_two_sided_interval():
    data = demo_data()
    result = welch_test(data["target"], data["sex"], 1, 2)
    reverse = welch_test(data["target"], data["sex"], 2, 1)
    assert result.sizes == (235, 207)
    assert result.estimate == pytest.approx(-6.6453900709)
    assert result.statistic == pytest.approx(-0.9022224453)
    assert result.pvalue == pytest.approx(0.3674449793)
    assert result.interval == pytest.approx((-21.12250116, 7.83172102))
    assert result.effect == pytest.approx(-0.0861818054)
    assert reverse.interval == pytest.approx((-result.interval[1], -result.interval[0]))
    assert reverse.pvalue == result.pvalue


def test_diabetes_pearson_coefficient_and_fisher_interval():
    data = demo_data()
    result = pearson_test(data["bmi"], data["target"])
    assert result.sizes == (442,)
    assert result.estimate == pytest.approx(np.corrcoef(data["bmi"], data["target"])[0, 1])
    assert result.interval == pytest.approx((0.52171560, 0.64447007))
    assert result.pvalue / 3.466006445e-42 == pytest.approx(1.0)
    assert result.unusable == 0


def test_diabetes_ols_agrees_with_sklearn_and_pointwise_residuals():
    data = demo_data()
    result = linear_regression(data["bmi"], data["target"])
    reference = LinearRegression().fit(data[["bmi"]], data["target"])
    predictions = reference.predict(data[["bmi"]])
    assert result.slope == pytest.approx(reference.coef_[0])
    assert result.intercept == pytest.approx(reference.intercept_)
    assert result.r_squared == pytest.approx(reference.score(data[["bmi"]], data["target"]))
    np.testing.assert_allclose(result.points["fitted"], predictions)
    np.testing.assert_allclose(result.points["residual"], data["target"] - predictions)
    assert result.rmse == pytest.approx(62.3735247157)
    assert result.slope_interval == pytest.approx((8.908870263, 11.557385477))
    assert result.unusable == 0


def test_paired_sleep_measurements_agree_with_r_reference():
    # Cushny and Peebles (1905), ordered by participant ID in R's datasets::sleep.
    first = pd.Series([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])
    second = pd.Series([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
    result = paired_t_test(first, second)
    assert result.sizes == (10,)
    assert result.estimate == pytest.approx(-1.58)
    assert result.statistic == pytest.approx(-4.0621, abs=0.00005)
    assert result.pvalue == pytest.approx(0.002833, abs=0.0000005)
    assert result.interval == pytest.approx((-2.4598858, -0.7001142))
    assert result.effect == pytest.approx(result.statistic / np.sqrt(10))


def test_welch_distinguishes_invalid_rows_and_groups_outside_comparison():
    measure = pd.Series([1, 4, 6, 12, np.inf, np.nan, 15, 10, np.nan])
    group = pd.Series(["a", "a", "b", "b", "a", "b", None, "c", "c"], dtype="string")
    result = welch_test(measure, group, "a", "b")
    assert result.sizes == (2, 2)
    assert result.estimate == pytest.approx(-6.5)
    assert result.unusable == 3
    assert result.other_groups == 2


def test_pairs_are_dropped_jointly_and_confidence_level_changes_interval():
    first = pd.Series([1, 2, 3, 4, 5, np.inf])
    second = pd.Series([2, pd.NA, 5, 4, 8, 5], dtype="Float64")
    default = pearson_test(first, second)
    wider = pearson_test(first, second, alpha=0.01)
    assert default.sizes == (4,)
    assert default.unusable == 2
    assert wider.interval[0] < default.interval[0] < default.interval[1] < wider.interval[1]
    assert default.pvalue == wider.pvalue
    model = linear_regression(first, second)
    assert model.points["x"].tolist() == [1, 3, 4, 5]
    assert model.unusable == 2


@pytest.mark.parametrize(("run", "match"), [
    (lambda: pearson_test(pd.Series([1, 2, 3]), pd.Series([2, 4, 6])), "en az 4"),
    (lambda: paired_t_test(pd.Series([1, 2]), pd.Series([2, 3])), "farklar sabit"),
    (lambda: linear_regression(pd.Series([1, 1, 1]), pd.Series([3, 2, 5])), "değişkenlik"),
    (lambda: welch_test(pd.Series([1, 1, 2, 2]), pd.Series([0, 0, 1, 1]), 0, 1), "değerler sabit"),
])
def test_reports_degenerate_selections(run, match):
    with pytest.raises(AnalysisError, match=match):
        run()
