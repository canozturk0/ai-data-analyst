"""Two-sided hypothesis tests and simple OLS on observed numeric values."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from scipy import stats


class AnalysisError(ValueError):
    """The selected data cannot support this calculation."""


@dataclass(frozen=True)
class HypothesisResult:
    statistic: float
    pvalue: float
    estimate: float
    interval: tuple[float, float]
    effect: float
    sizes: tuple[int, ...]
    unusable: int
    other_groups: int = 0


@dataclass(frozen=True)
class RegressionResult:
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    slope_interval: tuple[float, float]
    intercept_interval: tuple[float, float]
    pvalue: float
    r_squared: float
    rmse: float
    points: pd.DataFrame
    unusable: int


def _paired_rows(
    first: pd.Series, second: pd.Series, minimum: int
) -> tuple[np.ndarray, np.ndarray, int]:
    x = first.to_numpy(dtype=float, na_value=np.nan)
    y = second.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < minimum:
        raise AnalysisError(f"İki sütunda da sonlu değer bulunan en az {minimum} satır gerekli.")
    return x[valid], y[valid], int((~valid).sum())


def _check_finite(*values: float) -> None:
    if not np.isfinite(values).all():
        raise AnalysisError("Sonuç hesaplanamadı. Sütunların ölçeğini ve değişkenliğini kontrol edin.")


def _check_variation(x: np.ndarray, y: np.ndarray) -> None:
    if x.min() == x.max() or y.min() == y.max():
        raise AnalysisError("Her iki sütunda da geçerli gözlemler arasında değişkenlik gerekli.")


def welch_test(
    measure: pd.Series, groups: pd.Series, first, second, *, alpha: float = 0.05
) -> HypothesisResult:
    """Compare independent group means in the order first minus second."""
    if first == second:
        raise AnalysisError("İki farklı grup seçin.")
    values = measure.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    in_first = groups.eq(first).to_numpy(dtype=bool, na_value=False)
    in_second = groups.eq(second).to_numpy(dtype=bool, na_value=False)
    valid_group = ~groups.isna().to_numpy() & ~groups.isin([np.inf, -np.inf]).to_numpy()
    other_groups = int((valid_group & ~(in_first | in_second)).sum())
    a, b = values[finite & in_first], values[finite & in_second]
    if min(len(a), len(b)) < 2:
        raise AnalysisError("Her grupta en az iki sonlu gözlem gerekli.")

    with np.errstate(over="ignore", invalid="ignore"):
        pooled_sd = np.sqrt(
            ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
            / (len(a) + len(b) - 2)
        )
        _check_finite(pooled_sd)
        if pooled_sd == 0:
            raise AnalysisError("Her iki grupta da değerler sabit. Welch testi hesaplanamıyor.")
        result = stats.ttest_ind(a, b, equal_var=False)
        ci = result.confidence_interval(confidence_level=1 - alpha)
        difference = a.mean() - b.mean()
        effect = difference / pooled_sd
    _check_finite(result.statistic, result.pvalue, difference, effect, *ci)
    return HypothesisResult(
        result.statistic, result.pvalue, difference, tuple(ci), effect, (len(a), len(b)),
        len(values) - len(a) - len(b) - other_groups, other_groups,
    )


def paired_t_test(
    first: pd.Series, second: pd.Series, *, alpha: float = 0.05
) -> HypothesisResult:
    """Test the mean of within-row differences in the order first minus second."""
    x, y, unusable = _paired_rows(first, second, minimum=2)
    with np.errstate(over="ignore", invalid="ignore"):
        differences = x - y
        spread = differences.std(ddof=1)
        _check_finite(spread)
        if spread == 0:
            raise AnalysisError("Satır içi farklar sabit. Eşleştirilmiş t-testi hesaplanamıyor.")
        result = stats.ttest_rel(x, y)
        ci = result.confidence_interval(confidence_level=1 - alpha)
        difference = differences.mean()
        effect = difference / spread
    _check_finite(result.statistic, result.pvalue, difference, effect, *ci)
    return HypothesisResult(
        result.statistic, result.pvalue, difference, tuple(ci), effect, (len(x),), unusable
    )


def pearson_test(
    first: pd.Series, second: pd.Series, *, alpha: float = 0.05
) -> HypothesisResult:
    """Test Pearson correlation and return a Fisher-transformed interval."""
    x, y, unusable = _paired_rows(first, second, minimum=4)
    _check_variation(x, y)
    with catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
        simplefilter("error", stats.NearConstantInputWarning)
        try:
            result = stats.pearsonr(x, y)
            ci = result.confidence_interval(confidence_level=1 - alpha)
        except stats.NearConstantInputWarning as error:
            raise AnalysisError("Sütunlardan biri sayısal hassasiyete göre neredeyse sabit.") from error
    _check_finite(result.statistic, result.pvalue, *ci)
    return HypothesisResult(
        result.statistic, result.pvalue, result.statistic, tuple(ci), result.statistic,
        (len(x),), unusable,
    )


def linear_regression(
    predictor: pd.Series, response: pd.Series, *, alpha: float = 0.05
) -> RegressionResult:
    """Fit one-predictor OLS and report in-sample diagnostics."""
    x, y, unusable = _paired_rows(predictor, response, minimum=3)
    _check_variation(x, y)
    with np.errstate(over="ignore", invalid="ignore"):
        fit = stats.linregress(x, y)
        critical = stats.t.isf(alpha / 2, df=len(x) - 2)
        slope_margin = critical * fit.stderr
        intercept_margin = critical * fit.intercept_stderr
        slope_ci = (fit.slope - slope_margin, fit.slope + slope_margin)
        intercept_ci = (fit.intercept - intercept_margin, fit.intercept + intercept_margin)
        fitted = fit.intercept + fit.slope * x
        residuals = y - fitted
        rmse = np.sqrt(np.mean(residuals**2))
    _check_finite(fit.pvalue, fit.rvalue, rmse, *slope_ci, *intercept_ci)
    points = pd.DataFrame({"x": x, "y": y, "fitted": fitted, "residual": residuals})
    return RegressionResult(
        fit.slope, fit.intercept, fit.stderr, fit.intercept_stderr,
        slope_ci, intercept_ci, fit.pvalue, fit.rvalue**2, rmse, points, unusable,
    )
