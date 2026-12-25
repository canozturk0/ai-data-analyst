"""Streamlit controls and test-set diagnostics for model comparison."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from analyst.reporting import ReportSection

from analyst.machine_learning import (
    MAX_CLASSES,
    SEED,
    Comparison,
    ModelInputError,
    compare_models,
    feature_types,
)

TASKS = {"Sınıflandırma": "classification", "Regresyon": "regression"}
RESULT_KEY = "ml-comparison"


def _show_results(result: Comparison, task: str, test_percent: int, accent: str) -> ReportSection | None:
    classification = task == "classification"
    metric = "Makro F1" if classification else "RMSE"
    st.subheader("Test kümesi sonuçları")
    st.caption(
        f"Eğitim {result.train_size} · Test {len(result.actual)} (%{test_percent} hedef oran) · "
        f"Geçersiz hedef nedeniyle çıkarılan {result.excluded_targets} · Tohum {SEED}"
    )
    scores = pd.DataFrame([{"Model": item.name, **item.metrics} for item in result.models])
    scores = scores.sort_values(metric, ascending=not classification, kind="stable")
    st.dataframe(scores.round(4), width="stretch", hide_index=True)
    st.caption(f"Tablo {metric} değerine göre sıralanır. Puanlar tek bir test bölmesine aittir.")
    if not classification and scores["R²"].isna().all():
        st.caption("Test hedefi sabit olduğu için R² hesaplanamıyor.")

    model = st.selectbox("Ayrıntıları gösterilecek model", scores["Model"], key="ml-detail")
    predictions = next(row.predictions for row in result.models if row.name == model)
    if classification:
        labels = list(result.class_names)
        matrix = confusion_matrix(result.actual, predictions, labels=np.arange(len(labels)))
        st.markdown("**Karışıklık matrisi**")
        st.caption("Satırlar gerçek sınıfı, sütunlar tahmin edilen sınıfı gösterir.")
        st.dataframe(
            pd.DataFrame(matrix, index=pd.Index(labels, name="Gerçek sınıf"), columns=labels),
            width="stretch",
        )
    else:
        points = pd.DataFrame({"actual": result.actual, "prediction": predictions})
        sample = points.sample(n=min(3000, len(points)), random_state=SEED)
        low, high = float(points.min().min()), float(points.max().max())
        domain = [low, high] if low != high else alt.Undefined
        observed = alt.Chart(sample).mark_circle(color=accent, opacity=0.65, size=45).encode(
            x=alt.X("actual:Q", title="Gerçek değer", scale=alt.Scale(domain=domain, zero=False)),
            y=alt.Y("prediction:Q", title="Tahmin", scale=alt.Scale(domain=domain, zero=False)),
            tooltip=[alt.Tooltip("actual:Q", title="Gerçek değer"), alt.Tooltip("prediction:Q", title="Tahmin")],
        )
        ideal = alt.Chart(pd.DataFrame({"actual": [low, high], "prediction": [low, high]}))
        guide = ideal.mark_line(color="#C05B37", strokeDash=[5, 4]).encode(x="actual:Q", y="prediction:Q")
        st.altair_chart((observed + guide).properties(height=340), width="stretch")
        if len(points) > len(sample):
            st.caption(f"Grafik {len(sample)} nokta gösteriyor. Ölçümler test kümesinin tamamını kullanır.")

    return ReportSection(
        "Makine öğrenmesi", scores,
        (f"Eğitim {result.train_size} · Test {len(result.actual)} · Tek test bölmesi · Tohum {SEED}",),
    )


def machine_learning_view(frame: pd.DataFrame, *, dataset: str, accent: str) -> ReportSection | None:
    numbers, categories = feature_types(frame)
    supported = set(numbers) | set(categories)
    if len(supported) < 2:
        st.info("Model karşılaştırması için kullanılabilir bir hedef ve en az bir girdi sütunu gerekli.")
        return

    scope = dataset if dataset in {"Diabetes", "Wine"} else "upload"
    left, right = st.columns(2)
    with left:
        selection = st.selectbox(
            "Görev", TASKS, index=int(dataset == "Diabetes"), key=f"ml-task-{scope}"
        )
    with right:
        test_percent = st.selectbox(
            "Test kümesinin hedef oranı", (20, 25, 30, 40),
            format_func=lambda n: f"%{n}", key="ml-test-size",
        )
    task = TASKS[selection]
    allowed = supported if task == "classification" else set(numbers)
    targets = [name for name in frame.columns if name in allowed]
    if not targets:
        st.info("Regresyon için sayısal bir hedef sütunu gerekli.")
        return
    initial = targets.index("target") if "target" in targets else len(targets) - 1
    target = st.selectbox("Hedef sütunu", targets, index=initial, key=f"ml-target-{scope}-{task}")
    features = [name for name in frame if name != target and name in supported]
    selected = st.multiselect(
        "Girdi sütunları", features, default=features, key=f"ml-features-{scope}-{task}-{target}"
    )

    st.caption("Modeller kaynak veriyi kullanır. Eksik değer doldurma, ölçekleme ve kategori kodlama yalnızca eğitim verisinden öğrenilir.")
    if task == "classification":
        st.caption(f"Katmanlı bölme · Hedef {MAX_CLASSES} veya daha az sınıf içermeli.")
    st.caption("Rastgele satır bölmesi bağımsız gözlemler içindir. Zaman sıralı veya aynı birimin tekrar ölçümlerini içeren veri ayrı bir bölme yöntemi gerektirir.")

    if not selected:
        st.info("En az bir girdi sütunu seçin.")
        return

    comparison_data = frame[[target, *selected]]
    settings = (task, test_percent)
    if st.button("Modelleri karşılaştır", key="ml-run", type="primary"):
        st.session_state.pop(RESULT_KEY, None)
        try:
            with st.spinner("Modeller eğitiliyor ve test ediliyor…"):
                result = compare_models(
                    comparison_data, task=task, target=target, features=selected,
                    test_fraction=test_percent / 100,
                )
        except ModelInputError as error:
            st.warning(str(error))
            return
        st.session_state[RESULT_KEY] = (settings, comparison_data, result)

    previous = st.session_state.get(RESULT_KEY)
    if previous is None:
        return
    saved_settings, saved_data, result = previous
    if saved_settings == settings and saved_data.equals(comparison_data):
        section = _show_results(result, task, test_percent, accent)
        return ReportSection(section.title, section.table, (f"Hedef {target} · Girdi {len(selected)} sütun", *section.notes))
    else:
        st.info("Güncel seçimle sonuçları görmek için modelleri tekrar karşılaştırın.")
