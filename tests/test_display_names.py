"""商品中文顯示名稱。

前兩種御茶園的中文名稱寫錯（冰釀綠茶顯示成「四季春綠茶」、台灣四季春顯示成
「四季春黃茶」），而且購物車、結帳頁、手動加入選單顯示的是英文 key。中文名稱的來源
是 seed_products.DISPLAY_NAMES，視覺端 main.PRODUCT_MAP 的 display 要和它一致。
"""

import importlib
import sqlite3
import sys

import pytest

from seed_products import DISPLAY_NAMES, PRODUCTS


def test_every_seeded_product_has_a_unique_display_name():
    keys = [p[0] for p in PRODUCTS]
    assert set(DISPLAY_NAMES) == set(keys)
    assert len(set(DISPLAY_NAMES.values())) == len(DISPLAY_NAMES), "中文名稱不能重複"


def test_vision_display_matches_backend():
    import main
    for label, m in main.PRODUCT_MAP.items():
        assert m["display"] == DISPLAY_NAMES[m["db_key"]], label


def test_royal_tea_garden_names():
    import main
    assert main.PRODUCT_MAP["Royal Tea Garden Ice Brew Green Tea"]["display"] == "冰釀綠茶"
    assert main.PRODUCT_MAP["Royal Tea Garden Taiwan Four Season Green Tea"]["display"] == "台灣四季春"


def _import_app(monkeypatch, db_path):
    monkeypatch.setenv("SMART_CART_DB", str(db_path))
    monkeypatch.setenv("SECRET_KEY", "test")
    monkeypatch.setenv("AI_TOKEN", "tok")
    sys.modules.pop("app", None)
    return importlib.import_module("app")


@pytest.fixture
def web(tmp_path, monkeypatch):
    app = _import_app(monkeypatch, tmp_path / "cart.db")
    yield app
    sys.modules.pop("app", None)


def test_fresh_db_has_display_names(web):
    rows = {r["name"]: r["display_name"] for r in web.db.query("SELECT * FROM product")}
    assert rows == DISPLAY_NAMES


def test_existing_db_without_column_is_migrated(tmp_path, monkeypatch):
    """demo 的 smart_cart.db 是舊 schema、已有商品：啟動時補欄位並填入（含改正舊名稱）。"""
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE product (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, "
                "price INTEGER NOT NULL, weight_g INTEGER, image_url TEXT, category TEXT)")
    con.execute("INSERT INTO product (name, price) VALUES ('Royal_Tea_Garden_green', 25)")
    con.execute("INSERT INTO product (name, price) VALUES ('custom_item', 10)")
    con.commit()
    con.close()
    app = _import_app(monkeypatch, path)
    try:
        rows = {r["name"]: r["display_name"] for r in app.db.query("SELECT * FROM product")}
        assert rows["Royal_Tea_Garden_green"] == "冰釀綠茶"
        assert rows["custom_item"] is None
    finally:
        sys.modules.pop("app", None)


def test_existing_db_gets_missing_products_without_touching_data(tmp_path, monkeypatch):
    """demo 資料庫有舊 16 類，新 3 類要在啟動時補上；既有價格、購物車不能被動到。"""
    path = tmp_path / "old16.db"
    app = _import_app(monkeypatch, path)
    try:
        for name in ("Coca_cola_600ml", "Coca_cola_330ml", "Pure_Tea_green_tea"):
            app.db.execute("DELETE FROM product WHERE name = ?", (name,))
        app.db.execute("UPDATE product SET price = 999 WHERE name = 'milk'")
        app.db.execute("INSERT INTO product (name, price) VALUES ('custom_item', 10)")
        app.db.execute("INSERT INTO users (username, phone, password_hash) VALUES ('u', '0900', 'x')")
        uid = app.db.query("SELECT id FROM users")[0]["id"]
        app.db.execute("INSERT INTO cart (id, user_id) VALUES ('c1', ?)", (uid,))
        milk_id = app.db.query("SELECT id FROM product WHERE name = 'milk'")[0]["id"]
        app.db.execute("INSERT INTO cart_item (cart_id, product_id, quantity) VALUES ('c1', ?, 2)", (milk_id,))
    finally:
        sys.modules.pop("app", None)

    app = _import_app(monkeypatch, path)   # 重新啟動
    try:
        rows = {r["name"]: r for r in app.db.query("SELECT * FROM product")}
        assert set(rows) == set(DISPLAY_NAMES) | {"custom_item"}
        assert rows["Coca_cola_600ml"]["display_name"] == "可口可樂600ml"
        assert rows["Coca_cola_600ml"]["price"] == 35
        assert rows["milk"]["price"] == 999, "既有商品的價格不能被蓋掉"
        assert rows["milk"]["id"] == milk_id, "product id 不能變，cart_item 靠它對應"
        items = app.db.query("SELECT * FROM cart_item")
        assert len(items) == 1 and items[0]["quantity"] == 2
        from seed_products import insert_missing_products
        assert insert_missing_products(app.db) == [], "第二次不能重複加入"
    finally:
        sys.modules.pop("app", None)


def _login(app):
    http = app.app.test_client()
    r = http.post("/api/register", json={"username": "a", "phone": "0900000000", "password": "pass1234"})
    assert r.get_json()["status"] == "success"
    cart_id, _ = app.cart_repo.get_kiosk()
    return http, cart_id


def test_cart_and_products_api_show_chinese(web):
    http, cart_id = _login(web)
    tea = web.product_repo.get_by_name("Royal_Tea_Garden_yellow")
    web.cart_repo.add_item(cart_id, tea["id"], qty=1)
    [item] = http.get("/api/get_cart").get_json()
    assert (item["name"], item["display_name"]) == ("Royal_Tea_Garden_yellow", "台灣四季春")
    products = {p["name"]: p["display_name"] for p in http.get("/api/products").get_json()}
    assert products["Oat_milk"] == "燕麥奶"


def test_product_without_display_name_falls_back_to_key(web):
    """後台新增的商品沒有中文名稱，購物車顯示 key，不是空白。"""
    http, cart_id = _login(web)
    web.product_repo.create_product("custom_item", 10)
    p = web.product_repo.get_by_name("custom_item")
    web.cart_repo.add_item(cart_id, p["id"], qty=1)
    [item] = http.get("/api/get_cart").get_json()
    assert item["display_name"] == "custom_item"


def test_manual_add_broadcasts_display_name(web):
    http, _ = _login(web)
    browser = web.socketio.test_client(web.app)
    browser.get_received()
    r = http.post("/api/add_to_cart", json={"product_name": "Oat_milk", "event_id": "e1"})
    assert r.get_json()["status"] == "success"
    [msg] = [m["args"][0] for m in browser.get_received() if m["name"] == "update_cart_ui"]
    assert (msg["product_name"], msg["display_name"], msg["note"]) == ("Oat_milk", "燕麥奶", "manual")
    [row] = web.db.query("SELECT * FROM recognition_log WHERE note = 'manual'")
    assert row["display_name"] == "燕麥奶"
