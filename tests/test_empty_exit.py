"""空籃離開：不購買直接結束這次購物。

狀態改 `abandoned`（保留紀錄）、購物車還有商品就擋下、
不做閒置自動離開；按鈕「不購買，離開」。
"""

from test_app_prompts import clients, received, web  # noqa: F401


def register(app, phone="0900000000"):
    http = app.app.test_client()
    r = http.post("/api/register", json={"username": "a", "phone": phone, "password": "pass1234"})
    assert r.get_json()["status"] == "success"
    cart_id, _ = app.cart_repo.get_kiosk()
    return http, cart_id


def add_milk(app, cart_id):
    milk = app.product_repo.get_by_name("milk")
    app.cart_repo.add_item(cart_id, milk["id"], qty=1)
    return milk


def test_empty_cart_exit_abandons_and_unbinds(web):
    http, cart_id = register(web)
    vision, _ = clients(web)
    r = http.post("/api/exit")
    assert r.status_code == 200 and r.get_json()["status"] == "success"
    assert web.cart_repo.get_status(cart_id) == "abandoned", "A1：保留紀錄，狀態改 abandoned"
    assert web.cart_repo.get_kiosk() == (None, None)
    assert received(vision, "cart_counts") == [{"counts": {}}], "視覺端要知道購物車清空了"
    assert http.get("/api/me").status_code == 401, "session 清掉，回到登入頁"


def test_exit_blocked_when_cart_has_items(web):
    http, cart_id = register(web)
    add_milk(web, cart_id)
    add_milk(web, cart_id)
    r = http.post("/api/exit")
    body = r.get_json()
    assert r.status_code == 409
    assert (body["code"], body["count"]) == ("cart_not_empty", 2)
    assert web.cart_repo.get_status(cart_id) == "active"
    assert web.cart_repo.get_kiosk()[0] == cart_id, "B1：擋下時什麼都不改"
    assert http.get("/api/me").status_code == 200


def test_exit_allowed_after_items_removed(web):
    http, cart_id = register(web)
    milk = add_milk(web, cart_id)
    assert http.post("/api/exit").status_code == 409
    http.post("/api/remove_from_cart", json={"product_id": milk["id"]})
    assert http.post("/api/exit").status_code == 200
    assert web.cart_repo.get_status(cart_id) == "abandoned"


def test_exit_blocked_while_checking_out(web):
    http, cart_id = register(web)
    add_milk(web, cart_id)
    assert http.post("/api/checkout/begin").get_json()["status"] == "success"
    r = http.post("/api/exit")
    assert r.status_code == 409 and r.get_json()["code"] == "checking_out"
    assert web.cart_repo.get_status(cart_id) == "checking_out"


def test_exit_requires_login(web):
    http = web.app.test_client()
    assert http.post("/api/exit").status_code == 401


def test_ai_signal_after_exit_is_not_written(web):
    http, cart_id = register(web)
    http.post("/api/exit")
    vision, _ = clients(web)
    vision.emit("ai_detected_product", {"name": "milk", "confidence": 0.9,
                                        "event_id": "e1", "ts": 1.0})
    assert web.cart_repo.get_cart_items(cart_id) == []
    [row] = web.db.query("SELECT note, cart_id FROM recognition_log")
    assert row["note"] == "no_active_cart"


def test_next_login_gets_new_cart(web):
    http, cart_id = register(web)
    http.post("/api/exit")
    http2 = web.app.test_client()
    r = http2.post("/api/login", json={"phone": "0900000000", "password": "pass1234"})
    assert r.get_json()["status"] == "success"
    new_cart, _ = web.cart_repo.get_kiosk()
    assert new_cart != cart_id, "abandoned 的不再沿用（只接手 active）"
    assert web.cart_repo.get_status(new_cart) == "active"


def test_exit_does_not_unbind_someone_elses_kiosk(web):
    """A 的購物車已被 B 接手：A 離開只結束自己的空車，不能把 B 的綁定解掉。"""
    http_a, cart_a = register(web, phone="0900000000")
    http_b, cart_b = register(web, phone="0911000000")
    assert web.cart_repo.get_kiosk()[0] == cart_b
    assert http_a.post("/api/exit").status_code == 200
    assert web.cart_repo.get_status(cart_a) == "abandoned"
    assert web.cart_repo.get_kiosk()[0] == cart_b


def test_dashboard_has_exit_button(web):
    http, _ = register(web)
    html = http.get("/dashboard").get_data(as_text=True)
    assert "不購買，離開" in html


# ── 註冊欄位檢查──────────────────────────────────────────────────────

import pytest  # noqa: E402


@pytest.mark.parametrize("payload,field", [
    ({"username": "a", "phone": "0900", "password": "pass1234"}, "phone"),
    ({"username": "a", "phone": "0812345678", "password": "pass1234"}, "phone"),
    ({"username": "a", "phone": "09123456789", "password": "pass1234"}, "phone"),
    ({"username": "a", "phone": "0912345678", "password": "12345"}, "password"),
    ({"username": "a" * 21, "phone": "0912345678", "password": "pass1234"}, "username"),
])
def test_register_rejects_bad_fields(web, payload, field):
    r = web.app.test_client().post("/api/register", json=payload)
    assert r.status_code == 400
    assert r.get_json()["field"] == field
    assert web.user_repo.get_by_phone(payload["phone"]) is None


def test_register_accepts_valid_fields(web):
    r = web.app.test_client().post("/api/register",
                                   json={"username": "小明", "phone": "0912345678", "password": "abcdef"})
    assert r.get_json()["status"] == "success"
