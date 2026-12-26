"""Streamlit entry point for the data analyst workspace."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from analyst.inference_view import hypothesis_view, regression_view
from analyst.ingestion import DatasetError, MAX_UPLOAD_MB, demo_data, excel_sheets, read_dataset, wine_data
from analyst.machine_learning_view import machine_learning_view
from analyst.reporting import build_report
from analyst.retail_view import retail_view
from analyst.sql_view import sql_view
from analyst.quality import (
    CleaningRules,
    clean_dataset,
    column_profile,
    descriptive_statistics,
    export_csv,
    finite_numeric,
)

DEMO_SOURCE = "https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset"
WINE_SOURCE = "https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_wine.html"
ACCENT = "#086C5E"
DELIMITER_OPTIONS = {"Otomatik": None, "Virgül": ",", "Noktalı virgül": ";", "Sekme": "\t", "Dikey çizgi": "|"}


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def select_dataset() -> tuple[str, pd.DataFrame]:
    with st.sidebar:
        st.header("Veri kaynağı")
        source = st.radio("Kaynak", ("Örnek veri", "Dosya yükle"), label_visibility="collapsed")
        if source == "Örnek veri":
            example = st.selectbox("Örnek veri seti", ("Diabetes", "Wine"))
            if example == "Wine":
                st.caption("178 gözlem · 3 sınıf")
                st.link_button("Veri setinin kaynağı", WINE_SOURCE)
                return "Wine", wine_data()
            st.write("Diabetes · 442 gözlem")
            st.caption("Hedef sütun, bir yıllık hastalık ilerlemesi ölçümüdür.")
            st.link_button("Veri setinin kaynağı", DEMO_SOURCE)
            return "Diabetes", demo_data()

        uploaded = st.file_uploader(
            "CSV veya Excel dosyası", type=["csv", "xlsx"], max_upload_size=MAX_UPLOAD_MB
        )
        st.caption("İlk satır sütun başlıklarını içermeli.")
        if uploaded is None:
            st.info("Analize başlamak için bir dosya yükleyin.")
            st.stop()

        payload = uploaded.getvalue()
        sheet, delimiter, decimal = None, None, "."
        if Path(uploaded.name).suffix.lower() == ".xlsx":
            sheet = st.selectbox("Excel sayfası", excel_sheets(payload))
        else:
            delimiter = DELIMITER_OPTIONS[st.selectbox("CSV ayırıcı", DELIMITER_OPTIONS)]
            decimal = st.selectbox("Ondalık işareti", [".", ","])
        return uploaded.name, read_dataset(
            uploaded.name, payload, sheet=sheet, delimiter=delimiter, decimal=decimal
        )


def profile_view(frame: pd.DataFrame) -> None:
    rows, columns, missing, duplicate = st.columns(4)
    rows.metric("Satır", format_count(len(frame)), border=True)
    columns.metric("Sütun", format_count(len(frame.columns)), border=True)
    missing.metric("Eksik hücre", format_count(int(frame.isna().sum().sum())), border=True)
    duplicate.metric("Tekrar satırı", format_count(int(frame.duplicated().sum())), border=True)

    st.subheader("Veri önizlemesi")
    st.dataframe(frame.head(30), width="stretch", hide_index=True)

    with st.expander("Sütun profili", expanded=True):
        st.dataframe(column_profile(frame), width="stretch", hide_index=True)
    with st.expander("Sayısal özet"):
        summary = descriptive_statistics(frame)
        if summary.empty:
            st.info("Sayısal sütun bulunamadı.")
        else:
            st.dataframe(summary.round(4), width="stretch")
            st.caption("Özet sonlu değerleri kullanır. Standart sapma n−1 ile hesaplanır.")


def cleaning_view(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    st.subheader("Temizleme kuralları")
    left, right = st.columns(2)
    with left:
        whitespace = st.checkbox("Metin başı ve sonundaki boşlukları sil", help="Tamamen boş metinler eksik sayılır.")
        infinities = st.checkbox("Sonsuz sayıları eksik değer olarak işaretle")
        duplicates = st.checkbox("Birebir tekrar eden satırları kaldır")
    with right:
        strategies = {
            "Eksik değerleri koru": "keep",
            "Eksik değeri olan satırları kaldır": "drop",
            "Sayısal eksikleri sütun medyanıyla doldur": "median",
        }
        choice = st.selectbox("Eksik değer işlemi", strategies)
        if strategies[choice] == "median":
            st.caption("Sayısal sütunda hesaplanabilir bir medyan varsa eksikler doldurulur.")

    cleaned, audit = clean_dataset(frame, CleaningRules(
        normalize_whitespace=whitespace,
        replace_infinities=infinities,
        drop_duplicates=duplicates,
        missing_strategy=strategies[choice],
    ))
    if audit:
        with st.expander("İşlem kaydı", expanded=True):
            for operation, count in audit.items():
                st.write(f"{operation} · **{format_count(count)}**")
            st.write(f"Satır sayısı **{format_count(len(frame))} → {format_count(len(cleaned))}**")
    st.subheader("Analizde kullanılacak veri")
    if cleaned.empty:
        st.warning("Bu kurallarla tüm satırlar kaldırıldı. Analize devam etmek için kuralları değiştirin.")
    else:
        st.dataframe(cleaned.head(30), width="stretch", hide_index=True)
        st.download_button(
            "Temizlenmiş CSV’yi indir",
            export_csv(cleaned),
            file_name="temizlenmis_veri.csv",
            mime="text/csv; charset=utf-8",
            on_click="ignore",
            icon=":material/download:",
        )
    return cleaned, audit


def chart_view(frame: pd.DataFrame) -> None:
    if frame.empty:
        st.info("Grafik çizmek için temizleme sekmesinde en az bir satır bırakın.")
        return
    numeric = finite_numeric(frame).dropna(axis=1, how="all")
    categories = list(frame.select_dtypes(include=["object", "string", "bool", "category"]).columns)
    options = []
    if numeric.shape[1] >= 1:
        options.append("Dağılım (histogram)")
    if numeric.shape[1] >= 2:
        options.append("İki değişken (saçılım)")
    if categories:
        options.append("Kategori sıklığı")

    if not options:
        st.info("Grafik için kullanılabilir sayısal veya kategorik sütun bulunamadı.")
        return

    kind = st.selectbox("Grafik türü", options)
    if kind == "Dağılım (histogram)":
        numeric_columns = list(numeric.columns)
        default_column = numeric_columns.index("bmi") if "bmi" in numeric_columns else 0
        name = st.selectbox("Sayısal sütun", numeric_columns, index=default_column)
        values = numeric[name].dropna()
        counts, bin_edges = pd.cut(values, bins=24, retbins=True)
        chart_data = counts.value_counts(sort=False).rename("count").reset_index(drop=True).to_frame()
        chart_data["start"], chart_data["end"] = bin_edges[:-1], bin_edges[1:]
        chart = alt.Chart(chart_data).mark_bar(color=ACCENT).encode(
            x=alt.X("start:Q", title=name, scale=alt.Scale(zero=False)),
            x2="end:Q",
            y=alt.Y("count:Q", title="Gözlem sayısı"),
            tooltip=[
                alt.Tooltip("start:Q", title="Alt sınır", format=".4~g"),
                alt.Tooltip("end:Q", title="Üst sınır", format=".4~g"),
                alt.Tooltip("count:Q", title="Gözlem sayısı"),
            ],
        )
        st.caption(f"{format_count(len(values))} sonlu gözlem · 24 aralık")
    elif kind == "İki değişken (saçılım)":
        left, right = st.columns(2)
        with left:
            x = st.selectbox("X ekseni", numeric.columns)
        with right:
            y = st.selectbox("Y ekseni", [name for name in numeric if name != x], key=f"scatter-y-{x}")
        values = numeric[[x, y]].dropna().set_axis(["x", "y"], axis=1)
        if values.empty:
            st.info("Bu iki sütunda aynı satırda sonlu değer bulunamadı.")
            return
        sample = values.sample(n=min(3000, len(values)), random_state=42)
        chart = alt.Chart(sample).mark_circle(color=ACCENT, opacity=0.63, size=38).encode(
            x=alt.X("x:Q", title=x, scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title=y, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("x:Q", title=x), alt.Tooltip("y:Q", title=y)],
        )
        st.caption(f"{format_count(len(values))} tam gözlem · {format_count(len(sample))} nokta gösteriliyor")
    else:
        name = st.selectbox("Kategorik sütun", categories)
        counts = frame[name].dropna().astype(str).value_counts()
        if counts.empty:
            st.info("Bu sütunda sayılabilir kategori bulunamadı.")
            return
        chart = alt.Chart(counts.head(15).rename_axis("category").reset_index(name="count")).mark_bar(
            color=ACCENT, cornerRadiusEnd=4
        ).encode(
            x=alt.X("count:Q", title="Gözlem sayısı"),
            y=alt.Y("category:N", title=name, sort="-x"),
            tooltip=[alt.Tooltip("category:N", title=name), alt.Tooltip("count:Q", title="Gözlem sayısı")],
        )
        if len(counts) > 15:
            st.caption(f"{format_count(len(counts))} kategoriden en sık görülen 15’i")
        else:
            st.caption(f"{len(counts)} kategori · {format_count(int(counts.sum()))} gözlem")
    st.altair_chart(chart.properties(height=330), width="stretch")


def main() -> None:
    st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")
    st.html("""
        <style>
        .analyst-hero {
          background: #103A34;
          border-radius: 1rem;
          padding: clamp(1.1rem, 3vw, 2.4rem);
          margin-bottom: 1rem;
        }
        .analyst-hero h1 {color: #F3FFF9; padding: 0; margin: 0}
        .analyst-hero p {color: #CFE9E1; margin: .55rem 0 0}
        </style>
        <header class="analyst-hero">
          <h1>AI Data Analyst</h1>
          <p>Veriyi temizleyin, görselleştirin ve istatistiksel olarak analiz edin.</p>
        </header>
    """)
    try:
        name, frame = select_dataset()
    except DatasetError as error:
        st.error(str(error))
        st.stop()

    st.text(f"Veri seti · {name}")
    profile, cleaning, charts, hypothesis, regression, learning, sql, report, retail = st.tabs([
        "Veri profili", "Temizleme", "Görselleştirme", "Hipotez testleri", "Regresyon",
        "Makine öğrenmesi", "SQL ve Gemini", "PDF rapor", "Perakende analizi",
    ])
    with profile:
        profile_view(frame)
    with cleaning:
        cleaned, audit = cleaning_view(frame)
    with charts:
        chart_view(cleaned)
    numeric = list(finite_numeric(cleaned).dropna(axis=1, how="all").columns)
    demo = name == "Diabetes"
    imputed = audit.get("Medyan ile doldurulan hücre", 0)
    with hypothesis:
        test_section = hypothesis_view(cleaned, numeric, demo=demo, imputed=imputed)
    with regression:
        regression_section = regression_view(cleaned, numeric, demo=demo, imputed=imputed, accent=ACCENT)
    with learning:
        ml_section = machine_learning_view(frame, dataset=name, accent=ACCENT)
    with sql:
        sql_section = sql_view(cleaned)

    with report:
        analyses = [item for item in (test_section, regression_section, ml_section, sql_section) if item is not None]
        st.caption("Veri profili, temizleme kaydı ve geçerli analiz sonuçları PDF’ye eklenir.")
        st.download_button(
            "PDF raporu indir",
            data=lambda: build_report(name, frame, cleaned, audit, analyses),
            file_name="AI_Data_Analyst_Raporu.pdf", mime="application/pdf", on_click="ignore",
            key="download-report",
        )

    with retail:
        retail_view()


if __name__ == "__main__":
    main()
