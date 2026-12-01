"""web 的資料庫在多執行緒下的行為。

web 跑 Werkzeug 開發伺服器（threading 模式），HTTP 請求和 Socket.IO 事件在不同執行緒處理，
全部共用 `app.db` 這一個 `Database`。web segfault 3 次，時間點都是兩個請求或事件
同時寫資料庫。
"""

import sqlite3
import threading

import pytest

from db.sql_database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "t.db"))
    d.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, v INTEGER)")
    yield d
    d.close()


def test_concurrent_execute_and_query_do_not_interfere(db):
    """多個執行緒同時寫、讀，每一筆都要寫進去，讀不能拋例外。"""
    n_threads, n_ops = 8, 200
    errors = []

    def worker(k):
        try:
            for i in range(n_ops):
                cur = db.execute("INSERT INTO t (v) VALUES (?)", (k * n_ops + i,))
                assert cur is not None, "execute 失敗（共用 cursor 被別的執行緒動到）"
                db.query("SELECT COUNT(*) AS c FROM t")
        except Exception as e:          # noqa: BLE001 — 要把任何例外帶回主執行緒
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60)
    assert not errors, errors[:3]
    [row] = db.query("SELECT COUNT(*) AS c, COUNT(DISTINCT v) AS d FROM t")
    assert (row["c"], row["d"]) == (n_threads * n_ops, n_threads * n_ops)


def test_execute_returns_its_own_cursor(db):
    """回傳的 cursor 不能被下一次呼叫蓋掉：呼叫端拿 lastrowid 時要是自己那一筆。"""
    a = db.execute("INSERT INTO t (v) VALUES (1)")
    a_id = a.lastrowid
    b = db.execute("INSERT INTO t (v) VALUES (2)")
    assert a.lastrowid == a_id
    assert b.lastrowid == a_id + 1


def test_other_thread_cannot_commit_half_a_transaction(db):
    """
    結帳交易進行到一半時，別的執行緒的 execute 不能插進來 commit。

    共用同一個連線又沒有鎖的時候，別的執行緒一 commit，交易前半段就寫死了，
    之後交易失敗 rollback 也收不回來（例如購物車已標 paid 但訂單沒建）。
    """
    other_done = threading.Event()

    def other():
        db.execute("INSERT INTO t (v) VALUES (999)")
        other_done.set()

    def half_then_fail(cur):
        cur.execute("INSERT INTO t (v) VALUES (1)")     # 交易前半段
        th = threading.Thread(target=other)
        th.start()
        other_done.wait(timeout=0.5)                    # 給別的執行緒機會插進來
        raise RuntimeError("交易後半段失敗")

    assert db.execute_transaction([half_then_fail]) is False
    assert other_done.wait(timeout=5), "交易結束後，別的執行緒要能繼續"
    vals = sorted(r["v"] for r in db.query("SELECT v FROM t"))
    assert vals == [999], f"交易前半段不能被別的執行緒 commit 掉：{vals}"


def test_transaction_can_call_execute_on_same_thread(db):
    """交易裡的函式（同一個執行緒）再呼叫 db 不能死鎖。"""
    def inner(cur):
        cur.execute("INSERT INTO t (v) VALUES (1)")
        assert db.query("SELECT COUNT(*) AS c FROM t")[0]["c"] == 1

    assert db.execute_transaction([inner]) is True


def test_sqlite_error_still_rolls_back(db):
    assert db.execute("INSERT INTO nope (v) VALUES (1)") is None
    assert db.query("SELECT * FROM nope") == []
    assert isinstance(db.conn, sqlite3.Connection)
