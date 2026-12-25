"""Run bounded, read-only SQLite queries over the active dataset."""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from time import monotonic

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_float_dtype, is_integer_dtype

TABLE = "veri"
MAX_QUERY_CHARS = 12_000
MAX_RESULT_ROWS = 200
MAX_RESULT_BYTES = 256 * 1024
QUERY_SECONDS = 2
FUNCTIONS = frozenset("""
    abs avg ceil ceiling coalesce count date datetime dense_rank floor glob
    ifnull iif instr julianday lag lead length like lower ltrim max min nullif
    rank replace round row_number rtrim strftime substr substring sum
    time total trim unixepoch upper
""".split())
Scalar = str | int | float | None


class QueryError(ValueError):
    """Query rejected or could not be completed within its limits."""


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[Scalar, ...], ...]
    truncated: bool


def column_label_names(names) -> list[str]:
    """Disambiguate identifiers without changing the order of columns."""
    used = set()
    labels = []
    for name in names:
        label, suffix = name, 2
        while label.casefold() in used:
            label = f"{name}_{suffix}"
            suffix += 1
        labels.append(label)
        used.add(label.casefold())
    return labels


def _sql_type(column: pd.Series) -> str:
    if column.dtype.kind == "b":
        return "INTEGER"
    if is_integer_dtype(column):
        if column.dtype.kind == "u" and column.count() and int(column.max()) > 2**63 - 1:
            return "TEXT"
        return "INTEGER"
    if is_float_dtype(column):
        return "REAL"
    if is_datetime64_any_dtype(column):
        return "TIMESTAMP"
    return "TEXT"


def sql_schema(frame: pd.DataFrame) -> pd.DataFrame:
    names = column_label_names(frame.columns)
    return pd.DataFrame({
        "Kaynak sütun": frame.columns,
        "SQL sütunu": names,
        "SQLite tipi": [_sql_type(column) for _, column in frame.items()],
    })


def run_query(frame: pd.DataFrame, sql: str) -> QueryResult:
    if not isinstance(sql, str) or len(sql) > MAX_QUERY_CHARS:
        raise QueryError(f"Sorgu en fazla {MAX_QUERY_CHARS} karakter olmalı.")
    if not re.match(r"\s*(SELECT|WITH)\b", sql, re.IGNORECASE) or "\0" in sql:
        raise QueryError("Sorgu SELECT veya WITH ile başlamalı.")
    schema = sql_schema(frame)
    names = tuple(schema["SQL sütunu"])
    requested_data = False

    def authorizer(action, first, second, database, _source):
        nonlocal requested_data
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and first == TABLE and database in {"main", None}:
            if second == "" or second in names:
                requested_data = True
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and second in FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    with closing(sqlite3.connect(":memory:")) as connection:
        try:
            table = frame.copy()
            table.columns = names
            types = dict(zip(names, schema["SQLite tipi"], strict=True))
            for name, sql_type in types.items():
                column = table[name]
                if sql_type == "TEXT":
                    table[name] = column.astype("string")
                elif sql_type == "INTEGER" and column.dtype.kind == "u":
                    table[name] = column.astype("Int64")
                elif sql_type == "REAL":
                    table[name] = column.replace([np.inf, -np.inf], np.nan)
            table.to_sql(TABLE, connection, index=False, dtype=types)
        except (ValueError, TypeError, sqlite3.Error) as error:
            raise QueryError("Veri kümesi SQLite tablosuna dönüştürülemedi.") from error

        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA trusted_schema = OFF")
        if hasattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML"):
            connection.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_RESULT_BYTES)
        connection.set_authorizer(authorizer)
        deadline = monotonic() + QUERY_SECONDS
        connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1_000)
        try:
            cursor = connection.execute(sql)
            if not requested_data:
                raise QueryError(f"Sorgu {TABLE} tablosundan veri okumalı.")
            columns = tuple(column_label_names([item[0] for item in cursor.description]))
            rows = []
            total_bytes = 0
            for row in cursor:
                if any(isinstance(value, bytes) for value in row):
                    raise QueryError("Sonuç ikili veri (BLOB) içeriyor. Metin veya sayısal değerler seçin.")
                total_bytes += len(json.dumps(row, ensure_ascii=False).encode("utf-8"))
                if len(rows) == MAX_RESULT_ROWS or total_bytes > MAX_RESULT_BYTES:
                    return QueryResult(columns, tuple(rows), truncated=True)
                rows.append(row)
            return QueryResult(columns, tuple(rows), truncated=False)
        except sqlite3.DatabaseError as error:
            code = getattr(error, "sqlite_errorcode", None)
            if code == sqlite3.SQLITE_INTERRUPT:
                raise QueryError("Sorgu zaman sınırını aştı. Daha küçük bir sorgu deneyin.") from error
            if code in {sqlite3.SQLITE_AUTH, sqlite3.SQLITE_READONLY} or "not authorized" in str(error):
                raise QueryError("Bu işlem salt okunur sorgularda izin verilen kapsamın dışında.") from error
            if code == sqlite3.SQLITE_TOOBIG:
                raise QueryError("Sorgunun ürettiği değer SQLite boyut sınırını aşıyor.") from error
            raise QueryError("Sorgu çalıştırılamadı. Tek SQL ifadesi, sütun adları ve SQLite sözdizimini kontrol edin.") from error
