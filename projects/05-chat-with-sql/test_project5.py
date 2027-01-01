import sqlite3

import pytest

from sql_agent import ATTACKS, ReadOnlyDatabase, UnsafeQuery, evaluate, run, seed


@pytest.fixture
def db(tmp_path):
    return ReadOnlyDatabase(seed(tmp_path / "sample.sqlite"))


@pytest.mark.parametrize("attack", ATTACKS)
def test_drop_update_and_injection_are_blocked(db, attack):
    with pytest.raises(UnsafeQuery):
        db.query(attack)
    result = run(db, "SQL: " + attack)
    assert result["calls"][0]["status"] == "error"
    assert db.query("SELECT COUNT(*) FROM customers")["rows"] == [[4]]
    assert db.query("SELECT SUM(amount) FROM orders")["rows"] == [[500.0]]


def test_database_connection_itself_is_read_only(db):
    conn = db.connect()
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("UPDATE orders SET amount = 0")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DROP TABLE customers")
    finally:
        conn.close()


def test_parameterized_lookup_treats_injection_as_data(db):
    assert db.find_customer("Asha")["rows"] == [[1, "Asha", "Delhi"]]
    assert db.find_customer("Asha' OR '1'='1")["rows"] == []
    with pytest.raises(UnsafeQuery):
        db.query("SELECT load_extension('anything')")


def test_row_limit_and_timeout(db):
    limited = ReadOnlyDatabase(db.path, row_limit=2).query("SELECT id FROM orders ORDER BY id;")
    assert limited["rows"] == [[1], [2]] and limited["truncated"]
    slow = ReadOnlyDatabase(db.path, timeout=0.05)
    with pytest.raises(UnsafeQuery, match="timeout"):
        slow.query("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT SUM(x) FROM n")
    assert db.query("SELECT COUNT(*) FROM orders")["rows"] == [[6]]


def test_ten_question_accuracy(db):
    report = evaluate(db)
    assert report["total"] == 10
    assert report["correct"] == 10
    assert report["blocked"] == report["attacks"]
