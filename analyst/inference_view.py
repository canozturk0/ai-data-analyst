"""Streamlit controls and result displays for statistical inference."""

import altair as alt
import pandas as pd
import streamlit as st

from analyst.reporting import ReportSection

from analyst.inference import (
    AnalysisError,
    HypothesisResult,
    linear_regression,
    paired_t_test,
    pearson_test,
    welch_test,
)

WELCH = "Welch t-testi (bağımsız gruplar)"
PAIRED = "Eşleştirilmiş t-testi"
PEARSON = "Pearson korelasyon testi"


def _confidence(key: str) -> tuple[int, float]:
    level = st.selectbox(
        "Güven düzeyi", (95, 90, 99), format_func=lambda value: f"%{value}", key=key
    )
    return level, (100 - level) / 100


def _numeric_pair(
    columns: list[str], left_label: str, right_label: str, key: str, demo: bool
) -> tuple[str, str]:
    left, right = st.columns(2)
    with left:
        first_index = columns.index("bmi") if demo and "bmi" in columns else 0
        first = st.selectbox(left_label, columns, index=first_index, key=f"{key}-first")
    with right:
        options = [name for name in columns if name != first]
        second_index = options.index("target") if demo and "target" in options else 0
        second = st.selectbox(right_label, options, index=second_index, key=f"{key}-second")
    return first, second


def _format_number(value: float) -> str:
    return f"{value:.5g}"


def _decision(pvalue: float, alpha: float) -> None:
    decision = "H₀ reddedildi." if pvalue < alpha else "H₀ reddedilemedi."
    st.write(f"**{decision}** (α = {alpha:g})")


def _show_test(
    result: HypothesisResult, level: int, alpha: float, estimate_label: str, effect_label: str | None
) -> None:
    estimate, pvalue = st.columns(2)
    estimate.metric(estimate_label, _format_number(result.estimate), border=True)
    pvalue.metric("p-değeri", _format_number(result.pvalue), border=True)
    low, high = map(_format_number, result.interval)
    st.write(f"**%{level} güven aralığı** [{low}, {high}]")
    if effect_label is not None:
        st.write(
            f"t = {_format_number(result.statistic)} · "
            f"{effect_label} = {_format_number(result.effect)}"
        )
    _decision(result.pvalue, alpha)


def _hypothesis_report(name, result, level, details) -> ReportSection:
    return ReportSection(
        f"Hipotez testi / {name}",
        notes=(
            details,
            f"Kullanılan gözlem: {' / '.join(map(str, result.sizes))} · Geçersiz satır: {result.unusable}",
            f"Tahmin {result.estimate:.6g} · Etki büyüklüğü {result.effect:.6g} · p = {result.pvalue:.6g}",
            f"%{level} güven aralığı [{result.interval[0]:.6g}, {result.interval[1]:.6g}]",
        ),
    )


def _welch_view(frame: pd.DataFrame, numeric: list[str], demo: bool) -> ReportSection | None:
    # Limit the category picker to columns with a practical number of group labels.
    labels = {
        name: values[~values.isin([float("inf"), -float("inf")])].dropna()
        for name, values in frame.items()
    }
    group_columns = [name for name, values in labels.items() if 2 <= values.nunique() <= 50]
    eligible = [name for name in group_columns if any(column != name for column in numeric)]
    if not eligible:
        st.info("2–50 farklı değeri olan bir grup sütunu ve ayrı bir sayısal ölçüm sütunu gerekli.")
        return

    left, right = st.columns(2)
    with left:
        group_index = eligible.index("sex") if demo and "sex" in eligible else 0
        group = st.selectbox("Grup sütunu", eligible, index=group_index, key="welch-group")
    with right:
        measures = [name for name in numeric if name != group]
        measure_index = measures.index("target") if demo and "target" in measures else 0
        measure = st.selectbox("Ölçüm sütunu", measures, index=measure_index, key="welch-measure")

    values = labels[group].unique().tolist()
    left, right = st.columns(2)
    with left:
        first_index = values.index(1) if demo and group == "sex" and 1 in values else 0
        first = st.selectbox("Grup A", values, index=first_index, format_func=repr, key="welch-a")
    with right:
        remaining = [value for value in values if value != first]
        second = st.selectbox("Grup B", remaining, format_func=repr, key="welch-b")

    level, alpha = _confidence("welch-level")
    st.caption("H₀ · İki bağımsız grubun ölçüm ortalamaları eşittir. Fark, A eksi B olarak hesaplanır.")
    result = welch_test(frame[measure], frame[group], first, second, alpha=alpha)
    _show_test(result, level, alpha, "Ortalama farkı", "Cohen d (birleştirilmiş standart sapma)")
    a, b = result.sizes
    st.caption(
        f"Grup A n = {a:,} · Grup B n = {b:,} · "
        f"Eksik veya sonsuz değerli satır {result.unusable:,} · Diğer gruplar {result.other_groups:,}"
    )
    st.caption("Gruplarda bağımsız gözlemler gerekir. Küçük örneklemlerde grup dağılımlarının şeklini inceleyin.")


    return _hypothesis_report(WELCH, result, level, f"{measure} · {group}: {first} eksi {second}")


def hypothesis_view(
    frame: pd.DataFrame, numeric: list[str], *, demo: bool, imputed: int
) -> ReportSection | None:
    if not numeric:
        st.info("Hipotez testi için en az bir sayısal sütun gerekli.")
        return
    tests = (PEARSON, WELCH, PAIRED) if len(numeric) >= 2 else (WELCH,)
    test = st.selectbox("Test", tests, key="hypothesis-kind")
    if imputed:
        st.warning("Temizleme medyanla doldurulmuş değerler içeriyor. Bunları kullanan testlerde belirsizlik olduğundan düşük görünebilir.")
    try:
        if test == WELCH:
            return _welch_view(frame, numeric, demo)
        first, second = _numeric_pair(
            numeric, "Birinci sütun", "İkinci sütun", "hypothesis", demo and test == PEARSON
        )
        level, alpha = _confidence("hypothesis-level")
        if test == PAIRED:
            st.caption("H₀ · Satır içi farkların ortalaması sıfırdır. Her satır aynı birime ait iki ölçüm içermelidir.")
            result = paired_t_test(frame[first], frame[second], alpha=alpha)
            _show_test(result, level, alpha, "Ortalama farkı (birinci − ikinci)", "Cohen dᶻ")
            st.caption("Çiftlerin birbirinden bağımsız olması gerekir. Küçük örneklemlerde farkların dağılımını inceleyin.")
        else:
            st.caption("H₀ · Pearson doğrusal korelasyonu sıfırdır.")
            result = pearson_test(frame[first], frame[second], alpha=alpha)
            _show_test(result, level, alpha, "Pearson r", None)
            st.caption("Fisher güven aralığı için en az dört tam çift gerekir. Aykırı noktaları ve ilişkinin biçimini saçılım grafiğinde inceleyin.")
        st.caption(f"Kullanılan çift {result.sizes[0]:,} · Eksik veya sonsuz değerli satır {result.unusable:,}")
        return _hypothesis_report(test, result, level, f"{first} ve {second}")
    except AnalysisError as error:
        st.warning(str(error))


def regression_view(
    frame: pd.DataFrame, numeric: list[str], *, demo: bool, imputed: int, accent: str
) -> ReportSection | None:
    if len(numeric) < 2:
        st.info("Basit doğrusal regresyon için iki sayısal sütun gerekli.")
        return
    x, y = _numeric_pair(numeric, "Açıklayıcı değişken (X)", "Sonuç değişkeni (Y)", "regression", demo)
    level, alpha = _confidence("regression-level")
    if imputed:
        st.warning("Temizleme medyanla doldurulmuş değerler içeriyor. Bunları kullanan modellerde belirsizlik olduğundan düşük görünebilir.")
    try:
        result = linear_regression(frame[x], frame[y], alpha=alpha)
    except AnalysisError as error:
        st.warning(str(error))
        return

    count, r_squared, rmse, pvalue = st.columns(4)
    count.metric("Kullanılan gözlem", f"{len(result.points):,}", border=True)
    r_squared.metric("R²", _format_number(result.r_squared), border=True)
    rmse.metric("RMSE", _format_number(result.rmse), border=True)
    pvalue.metric("Eğim p-değeri", _format_number(result.pvalue), border=True)
    st.caption(f"Eksik veya sonsuz değerli satır {result.unusable:,} · R² ve RMSE modelin kurulduğu gözlemlerde hesaplandı.")
    st.caption("H₀ · Doğrusal modelin eğimi sıfırdır.")
    _decision(result.pvalue, alpha)

    coefficients = pd.DataFrame({
        "Terim": ["Sabit", "Eğim"],
        "Katsayı": [result.intercept, result.slope],
        "Standart hata": [result.intercept_se, result.slope_se],
        f"%{level} GA alt": [result.intercept_interval[0], result.slope_interval[0]],
        f"%{level} GA üst": [result.intercept_interval[1], result.slope_interval[1]],
    })
    st.dataframe(coefficients, hide_index=True, width="stretch")
    st.caption("Katsayı aralıkları doğrusal model, bağımsız ve sabit varyanslı hatalar ile t çıkarımının varsayımlarına dayanır.")

    data = result.points
    points = data.sample(n=min(3000, len(data)), random_state=42)
    observed = alt.Chart(points).mark_circle(color=accent, opacity=0.62, size=38).encode(
        x=alt.X("x:Q", title=x, scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", title=y, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("x:Q", title=x), alt.Tooltip("y:Q", title=y)],
    )
    line_data = data.loc[[data["x"].idxmin(), data["x"].idxmax()], ["x", "fitted"]]
    line = alt.Chart(line_data).mark_line(color="#C05B37", strokeWidth=2.5).encode(
        x="x:Q", y="fitted:Q"
    )
    st.altair_chart((observed + line).properties(height=320), width="stretch")
    if len(points) < len(data):
        st.caption(f"Grafik {len(points):,} gözlem gösteriyor. Model tüm geçerli gözlemlerle kuruldu.")

    with st.expander("Artık grafiği"):
        residuals = alt.Chart(points).mark_circle(color=accent, opacity=0.62, size=38).encode(
            x=alt.X("fitted:Q", title="Tahmin edilen değer", scale=alt.Scale(zero=False)),
            y=alt.Y("residual:Q", title="Artık (gözlem − tahmin)"),
            tooltip=["fitted:Q", "residual:Q"],
        )
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#C05B37").encode(y="zero:Q")
        st.altair_chart((residuals + zero).properties(height=260), width="stretch")

    return ReportSection(
        "Basit doğrusal regresyon", coefficients,
        (f"X = {x} · Y = {y} · n = {len(data)} · Eğim p = {result.pvalue:.6g}",
         f"Örneklem içi R² = {result.r_squared:.6g} · RMSE = {result.rmse:.6g}"),
    )
