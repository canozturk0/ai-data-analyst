import json

import pandas as pd
import pytest
import requests

from analyst import sql_queries
from analyst.gemini_sql import GeminiClient, GeminiError
from analyst.ingestion import demo_data, wine_data
from analyst.sql_queries import QueryError, run_query


def test_sql_aggregates_match_pandas_on_real_datasets():
    data = demo_data()
    grouped = run_query(data, "WITH t AS (SELECT sex, AVG(bmi) AS bmi FROM veri GROUP BY sex) SELECT * FROM t ORDER BY sex")
    expected = data.groupby("sex")["bmi"].mean()
    assert grouped.columns == ("sex", "bmi")
    assert [row[0] for row in grouped.rows] == expected.index.tolist()
    assert [row[1] for row in grouped.rows] == pytest.approx(expected.tolist())
    wine = run_query(wine_data(), "SELECT target, COUNT(*) AS n FROM veri GROUP BY target ORDER BY target")
    assert wine.rows == ((0, 59), (1, 71), (2, 48))


def test_sql_quoted_columns_nulls_and_repeated_result_headers():
    frame = pd.DataFrame({'A"B': [1, 3], 'a"b': [None, 5]})
    result = run_query(frame, 'SELECT AVG("A""B") AS result, COUNT("a""b_2") AS result FROM veri')
    assert result.columns == ("result", "result_2")
    assert result.rows == ((2, 1),)


@pytest.mark.parametrize("statement", [
    "DELETE FROM veri",
    "PRAGMA query_only",
    "SELECT COUNT(*) FROM veri; SELECT * FROM veri",
    "WITH t AS (SELECT * FROM veri) DELETE FROM veri",
    "SELECT name FROM sqlite_schema",
    'SELECT "missing_column" FROM veri',
    "SELECT 10",
])
def test_sql_only_allows_one_read_of_the_supplied_table(statement):
    with pytest.raises(QueryError):
        run_query(demo_data(), statement)


def test_sql_bounds_rows_and_interrupts_query(monkeypatch):
    result = run_query(demo_data(), "SELECT age FROM veri")
    assert len(result.rows) == sql_queries.MAX_RESULT_ROWS
    assert result.truncated
    monkeypatch.setattr(sql_queries, "QUERY_SECONDS", 0)
    with pytest.raises(QueryError, match="zaman sınırı"):
        run_query(demo_data(), "SELECT age FROM veri ORDER BY bmi")


class GeminiResponse:
    def __init__(self, response, *, status_code=200, finish_reason="STOP"):
        self.response = response
        self.status_code = status_code
        self.finish_reason = finish_reason

    def json(self):
        return {"candidates": [{
            "finishReason": self.finish_reason,
            "content": {"parts": [{"text": json.dumps(self.response, ensure_ascii=False)}]},
        }]}


def test_gemini_contract_with_real_results(monkeypatch):
    sent = []
    responses = iter([
        {"status": "query", "sql": "SELECT sex, ROUND(AVG(bmi), 2) AS ortalama FROM veri GROUP BY sex ORDER BY sex"},
        {"claims": [
            {"kind": "maximum", "row": 2, "column": 2, "value": "26.79"},
            {"kind": "minimum", "row": 2, "column": 2, "value": "26.79"},
            {"kind": "cell", "row": 1, "column": 2, "value": "999"},
            {"kind": "cell", "row": 7, "column": 1, "value": "1"},
        ]},
    ])

    def post(url, *, headers, json, timeout, allow_redirects):
        assert url.startswith("https://generativelanguage.googleapis.com/v1beta/models/")
        assert headers["x-goog-api-key"] == "test-key"
        assert timeout == (5, 35)
        assert allow_redirects is False
        sent.append(json)
        return GeminiResponse(next(responses))

    monkeypatch.setattr(requests, "post", post)
    client = GeminiClient("test-key")
    question = "Cinsiyet koduna göre en yüksek ortalama VKİ kaç?"
    sql = client.translate(question, [{"name": "sex", "type": "REAL"}, {"name": "bmi", "type": "REAL"}])
    result = run_query(demo_data(), sql)
    checked = client.interpret(question, result)
    assert [(claim.kind, claim.value) for claim in checked.verified] == [("maximum", "26.79")]
    assert checked.rejected == 3
    assert checked.evidence_rows == 2
    translation, interpretation = [json.loads(item["contents"][0]["parts"][0]["text"]) for item in sent]
    assert set(translation) == {"question", "table", "columns"}
    assert interpretation["rows"] == [["1.0", "26.01"], ["2.0", "26.79"]]
    assert sent[0]["generationConfig"]["responseMimeType"] == "application/json"


def test_evidence_preview_is_bounded_and_preview_extremum_is_rejected(monkeypatch):
    def post(_url, **kwargs):
        evidence = json.loads(kwargs["json"]["contents"][0]["parts"][0]["text"])
        assert len(evidence["rows"]) == 20
        assert not evidence["complete"]
        value = evidence["rows"][0][0]
        return GeminiResponse({"claims": [
            {"kind": "maximum", "row": 1, "column": 1, "value": value},
            {"kind": "cell", "row": 1, "column": 1, "value": value},
        ]})

    monkeypatch.setattr(requests, "post", post)
    result = run_query(demo_data(), "SELECT bmi FROM veri ORDER BY bmi DESC LIMIT 50")
    checked = GeminiClient("test-key").interpret("En yüksek VKİ kaç?", result)
    assert [claim.kind for claim in checked.verified] == ["cell"]
    assert checked.rejected == 1


@pytest.mark.parametrize(("response", "message"), [
    (GeminiResponse({}, status_code=429), "kota"),
    (GeminiResponse({}, finish_reason="MAX_TOKENS"), "eksiksiz"),
    (GeminiResponse({"status": "clarify", "sql": ""}), "sütunu veya ölçümü"),
])
def test_model_errors_have_safe_messages(monkeypatch, response, message):
    monkeypatch.setattr(requests, "post", lambda *_args, **_kwargs: response)
    with pytest.raises(GeminiError, match=message):
        GeminiClient("test-key").translate("Kaç gözlem var?", [])
