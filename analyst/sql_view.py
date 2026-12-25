"""Streamlit interface for local SQL and optional Gemini interpretation."""

import os
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from analyst.gemini_sql import (
    DEFAULT_MODEL,
    MAX_EVIDENCE_ROWS,
    MAX_QUESTION_CHARS,
    ClaimCheck,
    GeminiClient,
    GeminiError,
)
from analyst.reporting import ReportSection
from analyst.sql_queries import MAX_QUERY_CHARS, QueryError, QueryResult, run_query, sql_schema

RESULT_KEY = "sql-work"
CLAIMS_KEY = "sql-verified"
MANUAL = "SQL yaz"
NATURAL = "Türkçe soru sor"


@dataclass
class QueryRun:
    mode: str
    frame: pd.DataFrame
    sql: str
    question: str
    result: QueryResult | None = None
    error: str | None = None


def _setting(key: str) -> str:
    value = os.getenv(key)
    if not value:
        try:
            value = st.secrets.get(key)
        except st.errors.StreamlitSecretNotFoundError:
            pass
    return value.strip() if isinstance(value, str) else ""


def _show_claims(check: ClaimCheck) -> None:
    st.subheader("Doğrulanmış Gemini yorumları")
    if check.verified:
        terms = {"cell": "Değer", "minimum": "Sonuçtaki en düşük değer", "maximum": "Sonuçtaki en yüksek değer"}
        for claim in check.verified:
            st.text(f"{terms[claim.kind]} · Satır {claim.row} · “{claim.column}” = {claim.value}")
    else:
        st.info("Gösterilecek doğrulanmış yorum bulunamadı.")
    if check.rejected:
        st.warning(f"Sorgu çıktısıyla doğrulanamayan {check.rejected} iddia çıkarıldı.")
    if check.evidence_rows:
        st.caption(f"Gemini’ye iletilen sonuç satırı {check.evidence_rows}.")


def sql_view(frame: pd.DataFrame) -> ReportSection | None:
    st.caption("Temizleme sonrası veri, geçici SQLite veritabanında veri adlı bir tablodur.")
    mode = st.radio("Sorgu yöntemi", (MANUAL, NATURAL), horizontal=True, key="sql-mode")
    schema = sql_schema(frame)
    with st.expander("Tablo şeması"):
        st.dataframe(schema, hide_index=True, width="stretch")

    api_key, model, question, sql = "", DEFAULT_MODEL, "", ""
    if mode == MANUAL:
        with st.form("manual-sql"):
            sql = st.text_area(
                "SQL sorgusu", "SELECT COUNT(*) AS \"Gözlem sayısı\" FROM veri",
                max_chars=MAX_QUERY_CHARS,
            )
            submitted = st.form_submit_button("Sorguyu çalıştır", type="primary")
    else:
        api_key = _setting("GEMINI_API_KEY")
        model = _setting("GEMINI_MODEL") or DEFAULT_MODEL
        if not api_key:
            api_key = st.text_input("Gemini API anahtarı", type="password", key="sql-gemini-api-key").strip()
        st.caption("Çeviri için soru ve tablo şeması Gemini’ye gönderilir. Sonuç satırlarını paylaşma ayrı düğmeye bağlıdır.")
        with st.form("natural-sql"):
            question = st.text_area(
                "Türkçe veri sorusu", placeholder="Veri setinde kaç gözlem var?",
                max_chars=MAX_QUESTION_CHARS,
            ).strip()
            submitted = st.form_submit_button("SQL üret ve çalıştır", disabled=not api_key, type="primary")

    if submitted:
        st.session_state.pop(RESULT_KEY, None)
        st.session_state.pop(CLAIMS_KEY, None)
        if mode == NATURAL:
            columns = [
                {"name": name, "type": kind}
                for name, kind in schema[["SQL sütunu", "SQLite tipi"]].itertuples(index=False, name=None)
            ]
            try:
                with st.spinner("Gemini sorguyu oluşturuyor…"):
                    sql = GeminiClient(api_key, model).translate(question, columns)
            except GeminiError as error:
                st.error(str(error))
                return
        current = QueryRun(mode, frame, sql, question)
        try:
            current.result = run_query(frame, sql)
        except QueryError as error:
            current.error = str(error)
        st.session_state[RESULT_KEY] = current

    current = st.session_state.get(RESULT_KEY)
    if current is None or current.mode != mode or not current.frame.equals(frame):
        return
    if mode == NATURAL:
        st.text(current.question)
        st.code(current.sql, language="sql")
    if current.error:
        st.error(current.error)
        return
    result = current.result
    if result is None:
        return

    st.subheader("Sorgu sonucu")
    st.dataframe(pd.DataFrame(result.rows, columns=result.columns), width="stretch", hide_index=True)
    if result.truncated:
        st.warning("Satır veya boyut sınırına ulaşıldı. Tablo sorgu sonucunun ilk bölümünü gösteriyor.")
    elif not result.rows:
        st.info("Sorgu satır döndürmedi.")

    notes = [current.sql]
    if len(result.rows) > 25 or result.truncated:
        notes.append("Sorgu çıktısının en fazla ilk 25 satırı rapora alındı.")
    data = pd.DataFrame(result.rows[:25], columns=result.columns)
    if mode != NATURAL or not result.rows:
        return ReportSection("SQLite sorgu sonucu", data, tuple(notes))
    st.caption(f"Yorum için ilk {MAX_EVIDENCE_ROWS} sonuç satırına kadar sınırlı bir önizleme Gemini ile paylaşılır.")
    if st.button("Sonucu Gemini ile yorumla ve doğrula", disabled=not api_key, key="sql-verify"):
        st.session_state.pop(CLAIMS_KEY, None)
        try:
            with st.spinner("Yorumlar SQLite çıktısıyla karşılaştırılıyor…"):
                st.session_state[CLAIMS_KEY] = GeminiClient(api_key, model).interpret(current.question, result)
        except GeminiError as error:
            st.error(str(error))
    if CLAIMS_KEY in st.session_state:
        _show_claims(st.session_state[CLAIMS_KEY])

        notes.extend(
            f"Doğrulanmış Gemini kanıtı · Satır {claim.row} · {claim.column} = {claim.value}"
            for claim in st.session_state[CLAIMS_KEY].verified
        )
    return ReportSection("SQLite sorgu sonucu", data, (current.question, *notes))
