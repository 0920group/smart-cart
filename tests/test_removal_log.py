"""顧客移除商品時留下紀錄。

A1 最小集合（時間、cart_id、商品、件數、來源、event_id）、C1 admin 不顯示、
B 展後刪除個人資料（tools/anonymize_users.py，只寫不跑）。移除本身的行為不改（每次減一件，Q6）。
"""

import sqlite3

from test_app_prompts import login, web  # noqa: F401


def removal_rows(app):
    return app.db.query("SELECT cart_id, product_id, product_name, quantity, source, event_id, "
                        "created_at FROM removal_log ORDER BY id")


def test_manual_remove_writes_one_row(web):
    http, cart_id = login(web)
    milk = web.product_repo.get_by_name("milk")
    r = http.post("/api/remove_from_cart", json={"product_id": milk["id"], "source": "manual"})
    assert r.get_json()["status"] == "success"
    [row] = removal_rows(web)
    assert (row["cart_id"], row["product_id"], row["product_name"], row["quantity"],
            row["source"], row["event_id"]) == (cart_id, milk["id"], "milk", 1, "manual", None)
    assert row["created_at"]


def test_prompt_remove_carries_event_id(web):
    http, cart_id = login(web)
    milk = web.product_repo.get_by_name("milk")
    http.post("/api/remove_from_cart",
              json={"product_id": milk["id"], "source": "prompt", "event_id": "e7"})
    [row] = removal_rows(web)
    assert (row["source"], row["event_id"]) == ("prompt", "e7")


def test_old_client_without_source_counts_as_manual(web):
    """舊前端（還沒重新整理的分頁）不帶 source：當成手動，不能因此不記。"""
    http, _ = login(web)
    milk = web.product_repo.get_by_name("milk")
    http.post("/api/remove_from_cart", json={"product_id": milk["id"]})
    [row] = removal_rows(web)
    assert row["source"] == "manual"


def test_unknown_source_is_rejected_as_manual(web):
    http, _ = login(web)
    milk = web.product_repo.get_by_name("milk")
    http.post("/api/remove_from_cart", json={"product_id": milk["id"], "source": "x'; drop"})
    [row] = removal_rows(web)
    assert row["source"] == "manual"


def test_nothing_to_remove_writes_nothing(web):
    http, _ = login(web)
    water = web.product_repo.get_by_name("water")
    r = http.post("/api/remove_from_cart", json={"product_id": water["id"], "source": "manual"})
    assert r.status_code == 404
    assert removal_rows(web) == []


def test_remove_still_takes_one_at_a_time(web):
    http, cart_id = login(web)
    milk = web.product_repo.get_by_name("milk")
    web.cart_repo.add_item(cart_id, milk["id"], qty=1)          # 兩瓶
    http.post("/api/remove_from_cart", json={"product_id": milk["id"], "source": "manual"})
    assert [i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)] == [1]
    assert len(removal_rows(web)) == 1


def test_old_database_gets_table_on_startup(tmp_path, monkeypatch):
    """既有資料庫沒有 removal_log：web 啟動時要補上，舊資料不動。"""
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, "
                "real_name TEXT, phone TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, "
                "card_last_four TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)")
    con.execute("INSERT INTO users (username, phone, password_hash) VALUES ('old', '0999', 'h')")
    con.commit()
    con.close()
    import importlib
    import sys
    monkeypatch.setenv("SMART_CART_DB", str(path))
    monkeypatch.setenv("SECRET_KEY", "test")
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    try:
        cols = [r["name"] for r in app.db.query("PRAGMA table_info(removal_log)")]
        assert {"cart_id", "product_id", "product_name", "quantity", "source",
                "event_id", "created_at"} <= set(cols)
        assert app.db.query("SELECT username FROM users")[0]["username"] == "old"
    finally:
        sys.modules.pop("app", None)
