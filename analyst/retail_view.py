"""Business decision screen for the UCI retail case study."""

import streamlit as st

from analyst.retail_case import SOURCE, load_products, prioritize


def retail_view() -> None:
    st.subheader("İptal incelemesine hangi 5 ürünle başlayalım?")
    st.caption("UCI Online Retail · Aralık 2010 – Aralık 2011 · Tutarlar GBP")
    top, benchmark = prioritize(load_products())
    loss, median = st.columns(2)
    loss.metric("İlk 5 ürünün iptal tutarı", f"£{top['cancelled'].sum():,.2f}")
    median.metric("Karşılaştırma grubu medyan oranı", f"{benchmark:.2%}")
    shown = top.rename(columns={
        "StockCode": "Kod", "product": "Ürün", "gross": "Brüt satış (£)",
        "cancelled": "İptal tutarı (£)", "rate": "İptal oranı",
        "sales_invoices": "Satış faturası", "cancel_invoices": "İptal faturası",
    }).copy()
    shown["İptal oranı"] = shown["İptal oranı"].map(lambda rate: f"{rate:.2%}")
    st.dataframe(shown.round(2), hide_index=True, width="stretch")

    st.markdown("#### İnceleme gerekçeleri")
    for rank, row in enumerate(top.itertuples(index=False), start=1):
        st.text(f"{rank}. {row.StockCode} · {row.product}")
        st.caption(
            f"{row.cancel_invoices} iptal faturasında £{row.cancelled:,.2f} · "
            f"Ürünün brüt satışına oranı {row.rate:.2%}. "
            f"Karşılaştırma medyanı {benchmark:.2%}."
        )

    with st.expander("Sıralama yöntemi ve veri kapsamı"):
        st.write(
            "Karşılaştırma grubu en az 30 satış ve 5 iptal faturası olan ürünlerden oluşur. "
            "Medyan iptal oranına ulaşan ürünler iptal tutarına göre sıralanır. "
            "Eşitlikte önce daha yüksek oran, ardından ürün kodu kullanılır."
        )
        st.write(
            "Brüt satış pozitif adetli satış satırlarının, iptal tutarı C ile başlayan "
            "faturalardaki negatif adetli satırların parasal toplamıdır. Her iki ölçüm "
            "pozitif birim fiyatlı standart ürün kodlarını kapsar. Oran, iptal tutarının "
            "brüt satışa bölümüdür. İptaller özgün satışlara tek tek eşleştirilmediğinden "
            "oran %100’ü aşabilir. Çıktı iptal nedenini belirlemek için inceleme önceliği verir."
        )
        st.link_button("UCI veri kaynağı", SOURCE)
