"""後端轉發取出提示：ai_possible_removal → dashboard、寫進 recognition_log、不扣除。

app.py 在 import 時就開資料庫、讀 SECRET_KEY 與 AI_TOKEN，所以每個測試用暫存資料庫
重新 import 一次。
"""

import importlib
import sys

import pytest


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("SMART_CART_DB", str(tmp_path / "cart.db"))
    monkeypatch.setenv("SECRET_KEY", "test")
    monkeypatch.setenv("AI_TOKEN", "tok")
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    yield app
    sys.modules.pop("app", None)


def login(app):
    """註冊一位顧客（同時綁定 kiosk 購物車），放一瓶 milk 進去。回傳 (http, cart_id)。"""
    http = app.app.test_client()
    r = http.post("/api/register", json={"username": "a", "phone": "0900000000", "password": "pass1234"})
    assert r.get_json()["status"] == "success"
    cart_id, _ = app.cart_repo.get_kiosk()
    milk = app.product_repo.get_by_name("milk")
    app.cart_repo.add_item(cart_id, milk["id"], qty=1)
    return http, cart_id


def clients(app, token="tok"):
    vision = app.socketio.test_client(app.app, auth={"client": "vision", "token": token})
    browser = app.socketio.test_client(app.app)
    vision.get_received()
    browser.get_received()
    return vision, browser


PAYLOAD = {"event_id": "e1", "track_id": 3, "label": "milk", "db_key": "milk",
           "display_name": "鮮奶", "trial_id": "T1", "ts": 1.0}


def received(client, name):
    return [m["args"][0] for m in client.get_received() if m["name"] == name]


def test_removal_is_forwarded_logged_and_not_removed(web):
    http, cart_id = login(web)
    vision, browser = clients(web)
    vision.emit("ai_possible_removal", PAYLOAD)

    [msg] = received(browser, "possible_removal")
    milk = web.product_repo.get_by_name("milk")
    assert msg == {"event_id": "e1", "product_name": "milk", "display_name": "鮮奶",
                   "product_id": milk["id"]}
    [row] = web.db.query("SELECT * FROM recognition_log")
    assert (row["note"], row["added"], row["event_id"], row["track_id"], row["cart_id"]) == \
        ("possible_removal", 0, "e1", 3, cart_id)
    items = web.cart_repo.get_cart_items(cart_id)
    assert [(i["name"], i["quantity"]) for i in items] == [("milk", 1)], "後端不能自己扣"


def test_confirm_removes_one_item(web):
    """dashboard 按「確認取出」走既有的 remove_from_cart，每次減一件（Q6）。"""
    http, cart_id = login(web)
    milk = web.product_repo.get_by_name("milk")
    web.cart_repo.add_item(cart_id, milk["id"], qty=1)          # 兩瓶
    r = http.post("/api/remove_from_cart", json={"product_id": milk["id"]})
    assert r.get_json()["status"] == "success"
    assert [i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)] == [1]


def test_unauthenticated_vision_is_rejected(web):
    login(web)
    vision, browser = clients(web, token="wrong")
    vision.emit("ai_possible_removal", PAYLOAD)
    assert received(browser, "possible_removal") == []
    assert web.db.query("SELECT * FROM recognition_log") == []


def test_no_active_cart_logs_but_does_not_forward(web):
    vision, browser = clients(web)
    vision.emit("ai_possible_removal", PAYLOAD)
    assert received(browser, "possible_removal") == []
    [row] = web.db.query("SELECT * FROM recognition_log")
    assert row["note"] == "possible_removal_no_cart"


def test_cancel_is_forwarded_with_original_event_id(web):
    login(web)
    vision, browser = clients(web)
    vision.emit("ai_possible_removal_cancel",
                {**PAYLOAD, "event_id": "e2", "ref_event_id": "e1"})
    assert received(browser, "possible_removal_cancel") == [{"event_id": "e1"}]
    [row] = web.db.query("SELECT * FROM recognition_log")
    assert (row["note"], row["event_id"]) == ("possible_removal_cancel", "e2")


def test_unknown_product_still_forwarded_without_id(web):
    """dashboard 拿不到 product_id 時，會從購物車用名稱查。"""
    login(web)
    vision, browser = clients(web)
    vision.emit("ai_possible_removal", {**PAYLOAD, "db_key": "no_such"})
    [msg] = received(browser, "possible_removal")
    assert msg["product_id"] is None


# ── 無法辨識提示、手動加入 ──────────────────────────────────────────────

UNREC = {"event_id": "u1", "track_id": 5, "label": "milk", "db_key": "milk",
         "reason": "low_similarity", "top_label": "milk", "top_score": 0.61,
         "top_db_key": "milk", "top_display": "鮮奶", "trial_id": "T9", "ts": 2.0}


def test_unrecognized_is_forwarded_and_logged_not_added(web):
    http, cart_id = login(web)
    vision, browser = clients(web)
    vision.emit("ai_unrecognized_item", UNREC)
    assert received(browser, "unrecognized_item") == [
        {"event_id": "u1", "top_product_name": "milk", "top_display_name": "鮮奶"}]
    [row] = web.db.query("SELECT * FROM recognition_log")
    assert (row["note"], row["added"], row["event_id"]) == ("unrecognized", 0, "u1")
    assert [i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)] == [1], "不自動加入候選"


def test_unrecognized_rejected_without_token(web):
    login(web)
    vision, browser = clients(web, token="wrong")
    vision.emit("ai_unrecognized_item", UNREC)
    assert received(browser, "unrecognized_item") == []
    assert web.db.query("SELECT * FROM recognition_log") == []


def test_unrecognized_cancel_forwarded(web):
    login(web)
    vision, browser = clients(web)
    vision.emit("ai_unrecognized_item_cancel", {**UNREC, "event_id": "u2", "ref_event_id": "u1"})
    assert received(browser, "unrecognized_item_cancel") == [{"event_id": "u1"}]


def test_manual_add_broadcasts_and_logs(web):
    http, cart_id = login(web)
    vision, browser = clients(web)
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u1"})
    assert r.get_json()["status"] == "success"
    names = {i["name"]: i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)}
    assert names == {"milk": 1, "water": 1}
    [msg] = received(browser, "update_cart_ui")
    assert (msg["product_name"], msg["added"], msg["note"]) == ("water", True, "manual")
    [row] = web.db.query("SELECT * FROM recognition_log")
    assert (row["product_name"], row["added"], row["note"], row["event_id"]) == \
        ("water", 1, "manual", "u1")


def test_manual_add_rejected_while_checking_out(web):
    http, cart_id = login(web)
    assert http.post("/api/checkout/begin").get_json()["status"] == "success"
    r = http.post("/api/add_to_cart", json={"product_name": "water"})
    assert r.status_code == 409
    assert [i["name"] for i in web.cart_repo.get_cart_items(cart_id)] == ["milk"]


def test_manual_add_requires_login_and_known_product(web):
    http = web.app.test_client()
    assert http.post("/api/add_to_cart", json={"product_name": "water"}).status_code == 401
    http, _ = login(web)
    assert http.post("/api/add_to_cart", json={"product_name": "no_such"}).status_code == 404


# ── 手動加入通知視覺端────────────────────────────────────────────────

def test_manual_add_from_prompt_notifies_vision_only(web):
    http, _ = login(web)
    vision, browser = clients(web)
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "e9"})
    assert r.get_json()["status"] == "success"
    assert received(vision, "manual_item_added") == [{"event_id": "e9", "db_key": "water"}]
    assert received(browser, "manual_item_added") == []


def test_manual_add_without_prompt_does_not_notify(web):
    http, _ = login(web)
    vision, _ = clients(web)
    assert http.post("/api/add_to_cart", json={"product_name": "water"}).get_json()["status"] == "success"
    assert received(vision, "manual_item_added") == []


def test_failed_manual_add_does_not_notify(web):
    http, _ = login(web)
    vision, _ = clients(web)
    r = http.post("/api/add_to_cart", json={"product_name": "no_such", "event_id": "e9"})
    assert r.status_code == 404
    assert received(vision, "manual_item_added") == []


def test_manual_add_notifies_vision_when_no_token_is_set(web):
    web.AI_TOKEN = ""
    http, _ = login(web)
    vision, _ = clients(web, token="")
    http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "e9"})
    assert received(vision, "manual_item_added") == [{"event_id": "e9", "db_key": "water"}]



# ── 購物車件數通知視覺端──────────────────────────────────────────────

def test_vision_gets_cart_counts_on_connect(web):
    login(web)
    vision = web.socketio.test_client(web.app, auth={"client": "vision", "token": "tok"})
    assert received(vision, "cart_counts") == [{"counts": {"milk": 1}}]


def test_rejected_vision_gets_no_cart_counts(web):
    login(web)
    vision = web.socketio.test_client(web.app, auth={"client": "vision", "token": "wrong"})
    assert received(vision, "cart_counts") == []


def test_ai_add_pushes_counts_before_result(web):
    """先送件數才回結果：視覺端收到結果就不再自己多算，順序反過來會有少算的空檔。"""
    login(web)
    vision, browser = clients(web)
    vision.emit("ai_detected_product", {"name": "milk", "event_id": "e1"})
    names = [m["name"] for m in vision.get_received()]
    assert names.index("cart_counts") < names.index("ai_signal_result")
    assert received(browser, "cart_counts") == []


def test_ai_add_counts_value(web):
    login(web)
    vision, _ = clients(web)
    vision.emit("ai_detected_product", {"name": "milk", "event_id": "e1"})
    assert received(vision, "cart_counts") == [{"counts": {"milk": 2}}]


def test_rejected_ai_signal_pushes_nothing(web):
    login(web)
    vision, _ = clients(web)
    vision.emit("ai_detected_product", {"name": "no_such", "event_id": "e1"})
    assert received(vision, "cart_counts") == []


def test_manual_add_and_remove_push_counts(web):
    http, _ = login(web)
    vision, _ = clients(web)
    http.post("/api/add_to_cart", json={"product_name": "water"})
    assert received(vision, "cart_counts") == [{"counts": {"milk": 1, "water": 1}}]
    water = web.product_repo.get_by_name("water")
    http.post("/api/remove_from_cart", json={"product_id": water["id"]})
    assert received(vision, "cart_counts") == [{"counts": {"milk": 1}}]


def test_logout_clears_counts(web):
    http, _ = login(web)
    vision, _ = clients(web)
    http.post("/api/logout")
    assert received(vision, "cart_counts") == [{"counts": {}}]


def test_login_pushes_that_customers_cart(web):
    http, _ = login(web)
    vision, _ = clients(web)
    http.post("/api/logout")
    vision.get_received()
    http.post("/api/login", json={"phone": "0900000000", "password": "pass1234"})
    assert received(vision, "cart_counts") == [{"counts": {"milk": 1}}]


# ── 手動加入可能和自動加入重複──────────────────

def test_manual_add_right_after_auto_add_asks_to_confirm(web):
    """自動加入（另一條軌跡）只早 0.04 秒，視覺端沒有收回提示：先問，不直接加。"""
    http, cart_id = login(web)
    vision, browser = clients(web)
    vision.emit("ai_detected_product", {"name": "water", "event_id": "a1"})
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u1"})
    assert r.status_code == 409 and r.get_json()["code"] == "maybe_duplicate"
    names = {i["name"]: i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)}
    assert names == {"milk": 1, "water": 1}, "沒確認前不加"
    assert received(vision, "manual_item_added") == []
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u1",
                                            "confirm_duplicate": True})
    assert r.get_json()["status"] == "success"
    names = {i["name"]: i["quantity"] for i in web.cart_repo.get_cart_items(cart_id)}
    assert names == {"milk": 1, "water": 2}, "顧客確認真的有兩件就加"


def test_manual_add_of_cancelled_prompt_asks_to_confirm(web):
    http, _ = login(web)
    vision, _ = clients(web)
    vision.emit("ai_unrecognized_item_cancel", {**UNREC, "event_id": "u2", "ref_event_id": "u1"})
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u1"})
    assert r.get_json()["code"] == "maybe_duplicate"


def test_manual_add_not_blocked_by_old_or_other_auto_adds(web, monkeypatch):
    http, cart_id = login(web)
    vision, _ = clients(web)
    vision.emit("ai_detected_product", {"name": "milk", "event_id": "a1"})       # 別款
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u1"})
    assert r.get_json()["status"] == "success"
    vision.emit("ai_detected_product", {"name": "water", "event_id": "a2"})
    web.db.execute("UPDATE recognition_log SET recv_ts = recv_ts - 60 WHERE event_id = 'a2'")
    r = http.post("/api/add_to_cart", json={"product_name": "water", "event_id": "u3"})
    assert r.get_json()["status"] == "success", "超過時間窗的自動加入不算"


def test_manual_add_outside_prompt_never_asks(web):
    """購物車頁面其他地方的手動加入（沒有 event_id）照舊。"""
    http, _ = login(web)
    vision, _ = clients(web)
    vision.emit("ai_detected_product", {"name": "water", "event_id": "a1"})
    r = http.post("/api/add_to_cart", json={"product_name": "water"})
    assert r.get_json()["status"] == "success"
