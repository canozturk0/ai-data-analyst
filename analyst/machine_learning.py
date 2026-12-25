"""Comparable holdout evaluations for tabular classification and regression."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MAX_CLASSES = 30
FOREST_OPTIONS = {"n_estimators": 80, "max_depth": 14, "random_state": SEED, "n_jobs": 1}


class ModelInputError(ValueError):
    """A dataset or selection cannot support a model comparison."""


@dataclass(frozen=True)
class ModelScore:
    name: str
    metrics: dict[str, float]
    predictions: np.ndarray


@dataclass(frozen=True)
class Comparison:
    models: tuple[ModelScore, ...]
    actual: np.ndarray
    class_names: tuple[str, ...]
    train_size: int
    excluded_targets: int


def feature_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numbers = list(frame.select_dtypes(include=["integer", "floating"]).columns)
    categories = list(frame.select_dtypes(include=["object", "string", "category", "bool"]).columns)
    return numbers, categories


def _text_values(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().replace("", pd.NA)


def _numeric_values(series: pd.Series) -> pd.Series:
    return series.astype("float64").replace([np.inf, -np.inf], np.nan)


def _preprocessing(numbers: list[str], categories: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("number", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
        ), numbers),
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=32),
        ), categories),
    ], sparse_threshold=1.0)


def compare_models(
    frame: pd.DataFrame,
    *,
    task: str,
    target: str,
    features: list[str],
    test_fraction: float = 0.20,
) -> Comparison:
    if task not in {"classification", "regression"}:
        raise ModelInputError("Geçerli bir modelleme görevi seçin.")
    if target not in frame or not features or target in features or len(features) != len(set(features)):
        raise ModelInputError("Hedef sütunu ve hedeften farklı en az bir girdi sütununu seçin.")
    if not 0 < test_fraction < 1:
        raise ModelInputError("Test oranı 0 ile 1 arasında olmalı.")

    numbers, categories = feature_types(frame)
    if not set(features).issubset(set(numbers) | set(categories)):
        raise ModelInputError("Girdi sütunları sayısal, metin veya kategorik olmalı.")

    classification = task == "classification"
    if not classification and target not in numbers:
        raise ModelInputError("Regresyon hedefi sayısal olmalı.")
    if target not in numbers and target not in categories:
        raise ModelInputError("Bu hedef sütununun veri tipi desteklenmiyor.")

    if target in numbers:
        raw_target = frame[target].replace([np.inf, -np.inf], np.nan)
    else:
        raw_target = _text_values(frame[target])
    valid_target = raw_target.notna()
    y = raw_target.loc[valid_target]
    if y.nunique() < 2:
        raise ModelInputError("Geçerli hedef değerlerinde en az iki farklı değer olmalı.")

    names = ()
    if classification:
        codes, labels = pd.factorize(y, sort=True)
        if len(labels) > MAX_CLASSES:
            raise ModelInputError(f"Sınıflandırma hedefi 2–{MAX_CLASSES} farklı sınıf içermeli.")
        if np.bincount(codes).min() < 2:
            raise ModelInputError("Katmanlı bölme için her sınıfta en az iki gözlem gerekli.")
        names = tuple(
            str(int(label)) if isinstance(label, (float, np.floating)) and label.is_integer() else str(label)
            for label in labels
        )
        y_values = codes
    else:
        y_values = y.to_numpy(dtype=float)

    # Only deterministic cell conversions occur before the split. Imputation,
    # scaling and category discovery are fitted independently on training rows.
    x = frame.loc[valid_target, features].copy()
    numbers = [name for name in features if name in numbers]
    categories = [name for name in features if name in categories]
    for name in numbers:
        x[name] = _numeric_values(x[name])
    for name in categories:
        x[name] = _text_values(x[name]).to_numpy(dtype=object, na_value=np.nan)

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y_values, test_size=test_fraction, random_state=SEED,
            stratify=y_values if classification else None,
        )
    except ValueError as error:
        raise ModelInputError("Bu test oranı ve gözlem sayısıyla veriler bölünemiyor.") from error
    if not x_train.notna().any().any():
        raise ModelInputError("Eğitim kümesinde seçilen girdilerin tümü eksik.")
    if classification:
        if min(np.unique(y_train).size, np.unique(y_test).size) < len(names):
            raise ModelInputError("Her sınıf iki bölmede de bulunmalı. Test oranını veya sınıf sayılarını kontrol edin.")
        estimators = (
            ("Temel model (çoğunluk sınıfı)", DummyClassifier(strategy="most_frequent")),
            ("Lojistik regresyon", LogisticRegression(max_iter=1000)),
            ("Rastgele orman", RandomForestClassifier(**FOREST_OPTIONS)),
        )
    else:
        if min(len(y_train), len(y_test)) < 2:
            raise ModelInputError("Regresyonda eğitim ve test bölmelerinde en az iki gözlem gerekli.")
        estimators = (
            ("Temel model (ortalama)", DummyRegressor(strategy="mean")),
            ("Ridge regresyon", Ridge(solver="lsqr")),
            ("Rastgele orman", RandomForestRegressor(**FOREST_OPTIONS)),
        )

    scores = []
    for name, estimator in estimators:
        pipeline = make_pipeline(_preprocessing(numbers, categories), estimator)
        try:
            pipeline.fit(x_train, y_train)
            predicted = pipeline.predict(x_test)
            if classification:
                metrics = {
                    "Doğruluk": accuracy_score(y_test, predicted),
                    "Dengeli doğruluk": balanced_accuracy_score(y_test, predicted),
                    "Makro F1": f1_score(y_test, predicted, average="macro", zero_division=0),
                }
            else:
                metrics = {
                    "MAE": mean_absolute_error(y_test, predicted),
                    "RMSE": root_mean_squared_error(y_test, predicted),
                    "R²": r2_score(y_test, predicted) if y_test.min() != y_test.max() else np.nan,
                }
            if not all(np.isfinite(value) for key, value in metrics.items() if key != "R²"):
                raise ValueError("Non-finite model metric")
        except (ValueError, FloatingPointError) as error:
            raise ModelInputError(
                f"{name} hesaplanamadı. Girdi tiplerini ve sayısal değerlerin ölçeğini kontrol edin."
            ) from error
        scores.append(ModelScore(name, metrics, predicted))
    return Comparison(tuple(scores), y_test, names, len(y_train), int((~valid_target).sum()))
