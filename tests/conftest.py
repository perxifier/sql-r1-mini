"""A tiny synthetic SQLite DB, so tests need no BIRD download and run on a CPU CI runner."""

import sqlite3

import pytest

LONG_TEXT = "x" * 100


@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("db") / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        f"""
        CREATE TABLE schools (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT,
            sat_math INTEGER
        );
        INSERT INTO schools VALUES
            (1, 'Lincoln', 'Fresno', 600),
            (2, 'Roosevelt', 'Oakland', 550),
            (3, 'Kennedy', 'Fresno', NULL),
            (4, 'Adams', 'Oakland', 710);
        CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);
        INSERT INTO notes VALUES (1, '{LONG_TEXT}');
        CREATE TABLE empty_table (id INTEGER);
        """
    )
    conn.commit()
    conn.close()
    return str(path)


def row_count(db_path: str, table: str = "schools") -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()
