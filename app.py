import os
import re
import time
import uuid
from collections import deque
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_socketio import SocketIO, emit
from db.sql_database import Database
from db.schema import create_tables
from repositories.user_repo import UserRepository
from repositories.product_repo import ProductRepository
from repositories.cart_repo import CartRepository

db = Database(os.environ.get("SMART_CART_DB", "smart_cart.db"))
create_tables(db)

# 啟動時補上商品表缺少的商品（全新 volume 或 PRODUCTS 新增時），避免 AI 訊號「商品不存在」
from seed_products import insert_missing_products, sync_display_names
_added_products = insert_missing_products(db)
if _added_products:
    print(f"[init] 已補上 {len(_added_products)} 筆商品: {', '.join(_added_products)}")
sync_display_names(db)

user_repo = UserRepository(db)
product_repo = ProductRepository(db)
cart_repo = CartRepository(db)

app = Flask(__name__)

# SECRET_KEY 一律由環境變數提供；除非明確允許 dev 模式，否則啟動即報錯
_secret = os.environ.get('SECRET_KEY')
if not _secret:
    if os.environ.get('FLASK_DEBUG', '0') == '1':
        _secret = 'dev-only-fallback'
    else:
        raise RuntimeError("SECRET_KEY 未設定。請在環境變數提供 SECRET_KEY（或設 FLASK_DEBUG=1 使用開發模式）")
app.config['SECRET_KEY'] = _secret

socketio = SocketIO(app, cors_allowed_origins="*")

# -------------------------------------------------------
# kiosk 單車模式
# 全系統同一時間只有一台作用中購物車。登入/註冊時綁定，
# AI 訊號由「伺服器端」直接寫入該購物車，前端只負責顯示。
# -------------------------------------------------------
# kiosk 指標存在 kiosk_state 資料表而非模組變數：先前放記憶體時，伺服器一重啟
# 指標就消失，但瀏覽器的 session cookie 仍然有效，於是顧客繼續放商品、AI 訊號
# 卻全被當成 no_active_cart 丟掉，畫面上毫無提示。

# AI 視覺端的共享金鑰。未設定時不驗證（開發方便），但啟動時會警告。
AI_TOKEN = os.environ.get("AI_TOKEN")
_ai_clients = set()          # 視覺端的 Socket.IO sid（有設 AI_TOKEN 時是通過驗證的）


def _cart_counts():
    """目前作用中購物車每款商品的件數，以商品名稱（db_key）為鍵。"""
    cart_id, _ = cart_repo.get_kiosk()
    if cart_id is None:
        return {}
    return {it['name']: it['quantity'] for it in cart_repo.get_cart_items(cart_id)}


def _push_cart_counts():
    """告訴視覺端購物車現在有什麼。購物車有任何變動都要呼叫，不送給瀏覽器。"""
    counts = _cart_counts()
    for sid in list(_ai_clients):
        socketio.emit('cart_counts', {'counts': counts}, to=sid)


def _bind_active_cart(user_id):
    """登入時沿用既有 active 購物車，沒有才建新的"""
    cart_id = cart_repo.get_active_cart_by_user(user_id)
    if cart_id is None:
        cart_id = str(uuid.uuid4())
        cart_repo.create_cart(cart_id, user_id)
    prev_cart, prev_user = cart_repo.get_kiosk()
    if prev_cart and prev_user != user_id:
        # 單車模式下換人登入會接手推車；舊使用者的車保持 active 供他日後續用，
        # 但要讓他的畫面知道自己已經不再是作用中的那一台。
        print(f"[kiosk] 推車由 user {prev_user} 換手至 user {user_id}")
        socketio.emit('cart_released', {"reason": "taken_over"})
    cart_repo.set_kiosk(cart_id, user_id)
    _push_cart_counts()
    return cart_id


@socketio.on('connect')
def handle_connect(auth=None):
    """
    瀏覽器可自由連線；自稱 vision 的連線要驗證金鑰，並且**一定要回報結果**。

    少了回報，金鑰設錯時視覺端會以為一切正常（連線成功、emit 不報錯），
    但每筆商品訊號都被這裡丟掉，整套系統看起來活著卻永遠加不進商品。
    """
    if not (auth and auth.get('client') == 'vision'):
        return                                  # 一般瀏覽器

    ok = (not AI_TOKEN) or auth.get('token') == AI_TOKEN
    if ok:
        _ai_clients.add(request.sid)     # 沒設 AI_TOKEN 時也要記，手動加入要通知視覺端
        if AI_TOKEN:
            print(f"[AI] 視覺端已通過驗證: {request.sid}")
    else:
        print(f"[AI] 視覺端金鑰錯誤，其訊號將被拒絕: {request.sid}")
    emit('ai_auth', {"ok": ok, "enforced": bool(AI_TOKEN)})
    if ok:
        emit('cart_counts', {'counts': _cart_counts()})


@socketio.on('disconnect')
def handle_disconnect(*args):
    _ai_clients.discard(request.sid)


def _require_admin():
    """回傳 None 表通過；否則回傳 (json, status) 錯誤回應"""
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "未登入"}), 401
    user = user_repo.get_by_id(session['user_id'])
    if not user or user['role'] != 'admin':
        return jsonify({"status": "error", "message": "需要管理員權限"}), 403
    return None


def _parse_confidence(raw):
    """'92%' / '0.92' / 0.92 → 0.92（失敗回 None）"""
    if raw is None:
        return None
    try:
        val = float(str(raw).strip().rstrip('%'))
        return val / 100 if val > 1 else val
    except ValueError:
        return None


@socketio.on('ai_detected_product')
def handle_ai_signal(data):
    """AI 視覺端訊號 → 後端寫入購物車（單一寫入點，杜絕多分頁重複計價）→ 廣播前端更新"""
    # 時間戳要在最前面取，晚一行就把驗證的耗時算進後端延遲裡了。
    # 用 time.time() 而非 perf_counter：這個值要跟視覺端的 emit_ts 相減，
    # 必須是同一個可跨程序比較的時鐘。兩端分開部署時測試前務必先對時。
    recv_ts = time.time()

    # 沒有驗證的話，區網內任何人都能往當前顧客的購物車塞商品
    if AI_TOKEN and request.sid not in _ai_clients:
        print("[AI] 拒絕未通過驗證的商品訊號")
        return

    product_name = data.get('name')
    product = product_repo.get_by_name(product_name)
    cart_id, _ = cart_repo.get_kiosk()
    added = False

    note = None
    if product is None:
        note = "unknown_product"
        print(f"[AI] 商品不存在，忽略: {product_name}")
    elif cart_id is None:
        note = "no_active_cart"
        print(f"[AI] 尚無作用中購物車（未登入），忽略: {product_name}")
    else:
        status = cart_repo.get_status(cart_id)
        if status != 'active':
            # 顧客正在確認金額或已付款，此時寫入會讓他被多扣款
            note = f"cart_{status}"
            print(f"[AI] 購物車狀態為 {status}，忽略: {product_name}")
        else:
            cart_repo.add_item(
                cart_id, product['id'],
                qty=1, confidence=_parse_confidence(data.get('confidence'))
            )
            added = True

    # 每筆 AI 訊號都留紀錄（含被忽略的），供日後量測誤辨率
    # 量測欄位由視覺端帶來；沒帶的話（正式執行、未開量測）全部是 NULL。
    def _num(key):
        raw = data.get(key)
        try:
            return float(raw) if raw not in (None, "") else None
        except (TypeError, ValueError):
            return None

    # 這裡只存寫入前就已知的時間戳。「寫入完成時間」沒有辦法放進同一句
    # INSERT——值必須在語句執行前算好，存進去的會是寫入開始時間。補一句
    # UPDATE 可以拿到正確值，但那是第二次寫入，會把後端延遲量大。
    # 完成時間改由下面回拋給視覺端，落在 acks.csv，那裡的值是正確的。
    db.execute(
        "INSERT INTO recognition_log ("
        "product_name, display_name, confidence, cart_id, added, note, "
        "event_id, trial_id, track_id, similarity, emit_ts, recv_ts"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (product_name, data.get('display_name'), _parse_confidence(data.get('confidence')),
         cart_id, int(added), note,
         data.get('event_id'), data.get('trial_id'),
         int(_num('track_id')) if _num('track_id') is not None else None,
         _num('similarity'), _num('emit_ts'), recv_ts)
    )
    db_done_ts = time.time()
    if added:
        # 要在 ai_signal_result 之前送：視覺端收到回應就不再自己多算這一件
        _push_cart_counts()

    # 回報給送出的視覺端：被丟掉的訊號要讓它知道，才有機會稍後重送。
    # 三個時間戳一併回拋，視覺端才算得出後端佔了端到端延遲的多少。
    emit('ai_signal_result', {
        "added": added, "note": note, "payload": data,
        "recv_ts": recv_ts,
        "db_done_ts": db_done_ts,
        "db_ms": round((db_done_ts - recv_ts) * 1000, 3),
    })

    emit('update_cart_ui', {
        'product_name': product_name,
        'display_name': data.get('display_name', product_name),
        'confidence': data.get('confidence', ''),
        'added': added,
        'note': note,
    }, broadcast=True)

def _log_prompt(data, note, product_name, cart_id, recv_ts):
    """給顧客的提示也寫進 recognition_log（added=0），和商品訊號放在同一張表才對得起來。"""
    track = data.get('track_id')
    try:
        track = int(track) if track not in (None, "") else None
    except (TypeError, ValueError):
        track = None
    db.execute(
        "INSERT INTO recognition_log ("
        "product_name, display_name, cart_id, added, note, "
        "event_id, trial_id, track_id, emit_ts, recv_ts"
        ") VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?)",
        (product_name or '', data.get('display_name'), cart_id, note,
         data.get('event_id'), data.get('trial_id'), track,
         data.get('ts'), recv_ts))


@socketio.on('ai_possible_removal')
def handle_possible_removal(data):
    """
    視覺端：已加入的商品被手拿出籃子。**不在這裡扣除**——撥動、翻面也會讓
    商品短暫離開籃框，只轉給 dashboard 讓顧客確認，確認後走既有的 remove_from_cart。
    """
    recv_ts = time.time()
    if AI_TOKEN and request.sid not in _ai_clients:
        print("[AI] 拒絕未通過驗證的取出提示")
        return
    name = data.get('db_key') or ''
    product = product_repo.get_by_name(name) if name else None
    cart_id, _ = cart_repo.get_kiosk()
    note = 'possible_removal' if cart_id else 'possible_removal_no_cart'
    _log_prompt(data, note, name, cart_id, recv_ts)
    if cart_id is None:
        return                      # 沒有人登入，沒有東西可以扣
    emit('possible_removal', {
        'event_id': data.get('event_id'),
        'product_name': name,
        'display_name': data.get('display_name') or name,
        # dashboard 移除要用 product_id，視覺端只知道名稱，在這裡查
        'product_id': product['id'] if product else None,
    }, broadcast=True)


@socketio.on('ai_possible_removal_cancel')
def handle_possible_removal_cancel(data):
    """商品又放回籃子：收回還沒回答的提示。ref_event_id 是當初那個提示的 event_id。"""
    recv_ts = time.time()
    if AI_TOKEN and request.sid not in _ai_clients:
        return
    cart_id, _ = cart_repo.get_kiosk()
    _log_prompt(data, 'possible_removal_cancel', data.get('db_key'), cart_id, recv_ts)
    emit('possible_removal_cancel', {'event_id': data.get('ref_event_id')}, broadcast=True)

@socketio.on('ai_unrecognized_item')
def handle_unrecognized_item(data):
    """
    視覺端：籃子裡有一件認不出來的東西。不自動加入任何商品——top-1 候選
    只給顧客參考，由顧客從選單手動加入（/api/add_to_cart）。
    """
    recv_ts = time.time()
    if AI_TOKEN and request.sid not in _ai_clients:
        print("[AI] 拒絕未通過驗證的無法辨識提示")
        return
    cart_id, _ = cart_repo.get_kiosk()
    note = 'unrecognized' if cart_id else 'unrecognized_no_cart'
    _log_prompt(data, note, data.get('top_db_key'), cart_id, recv_ts)
    if cart_id is None:
        return
    emit('unrecognized_item', {
        'event_id': data.get('event_id'),
        'top_product_name': data.get('top_db_key') or '',
        'top_display_name': data.get('top_display') or '',
    }, broadcast=True)


# 視覺端收回過的無法辨識提示（event_id）。顧客在提示關掉前按了「加入」時，用來發現重複
_cancelled_unrecognized = deque(maxlen=200)
# 從無法辨識提示手動加入時，同款這麼多秒內剛被自動加入過，先請顧客確認：同一包商品可能被拆成兩條軌跡，
# 一條自動加入、另一條跳無法辨識提示，兩者只差幾十毫秒，視覺端來不及收回提示，顧客再加就會收兩次錢
MANUAL_DUP_WINDOW_S = 10.0


@socketio.on('ai_unrecognized_item_cancel')
def handle_unrecognized_item_cancel(data):
    """同一件後來認出來、自動加入了：收回提示，免得顧客再手動加一次。"""
    recv_ts = time.time()
    if AI_TOKEN and request.sid not in _ai_clients:
        return
    if data.get('ref_event_id'):
        _cancelled_unrecognized.append(data.get('ref_event_id'))
    cart_id, _ = cart_repo.get_kiosk()
    _log_prompt(data, 'unrecognized_cancel', data.get('db_key'), cart_id, recv_ts)
    emit('unrecognized_item_cancel', {'event_id': data.get('ref_event_id')}, broadcast=True)

# -------------------------------------------------------
# 頁面路由
# -------------------------------------------------------

@app.route('/health')
def health():
    """compose healthcheck 用"""
    return jsonify({"status": "ok"})

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    return render_template('dashboard.html')

@app.route('/checkout')
def checkout():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    return render_template('checkout.html')

@app.route('/checkout_success')
def checkout_success():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    return render_template('checkout_success.html')

@app.route('/admin')
def admin():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    user = user_repo.get_by_id(session['user_id'])
    if not user or user['role'] != 'admin':
        return redirect(url_for('dashboard'))
    return render_template('admin.html')

# -------------------------------------------------------
# 使用者 API
# -------------------------------------------------------

@app.route('/api/register', methods=['POST'])
def register():
    data = request.json
    phone = (data.get('phone') or '').strip()
    password = data.get('password') or ''
    username = (data.get('username') or '').strip()
    if not username or not phone or not password:
        return jsonify({"status": "error", "message": "暱稱、手機與密碼都必須填寫"}), 400
    # 前端也會檢查，這裡再擋一次（直接呼叫 API 的不會經過網頁）
    if not re.fullmatch(r"09\d{8}", phone):
        return jsonify({"status": "error", "field": "phone",
                        "message": "手機號碼要是 09 開頭的 10 碼數字"}), 400
    if len(password) < 6:
        return jsonify({"status": "error", "field": "password",
                        "message": "密碼至少 6 個字元"}), 400
    if len(username) > 20:
        return jsonify({"status": "error", "field": "username",
                        "message": "暱稱最多 20 個字"}), 400
    # 手機號碼是登入帳號。已存在時必須拒絕，不能沿用：原本 INSERT 撞到 UNIQUE
    # 失敗後仍會用這支號碼查出既有帳號並登入，等於拿別人的號碼就能登入成他。
    if user_repo.get_by_phone(phone) is not None:
        return jsonify({"status": "error", "message": "此手機號碼已註冊，請直接登入"}), 409
    data = {**data, 'phone': phone, 'username': username}
    try:
        card_str = data.get('card', '')
        card_last_four = card_str.split('-')[-1] if '-' in card_str else card_str[-4:]
        user_repo.create_user(data['username'], data['phone'], data['password'], card_last_four)
        user = user_repo.get_by_phone(data['phone'])
        session['user_id'] = user['id']
        session['username'] = user['username']
        session['cart_id'] = _bind_active_cart(user['id'])
        return jsonify({"status": "success", "message": "註冊成功"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    phone = (data.get('phone') or '').strip()
    if user_repo.authenticate(phone, data.get('password') or ''):
        user = user_repo.get_by_phone(phone)
        session['user_id'] = user['id']
        session['username'] = user['username']
        session['cart_id'] = _bind_active_cart(user['id'])
        return jsonify({"status": "success", "user": {"name": user['username']}})
    return jsonify({"status": "error", "message": "手機號碼或密碼錯誤"}), 401

@app.route('/api/logout', methods=['POST'])
def logout():
    """登出並解除購物車綁定（購物車保留 active，下次登入沿用）"""
    _, kiosk_user = cart_repo.get_kiosk()
    if session.get('user_id') == kiosk_user:
        cart_repo.set_kiosk(None, None)
        _push_cart_counts()
    session.clear()
    return jsonify({"status": "success"})

@app.route('/api/exit', methods=['POST'])
def exit_without_purchase():
    """
    空籃離開：不購買，結束這次購物。

    和登出不同：登出保留 active 下次接手；離開把購物車標成 abandoned（保留紀錄，
    之後和移除紀錄一起分析「放了又不買」），下次登入建新的。
    購物車還有商品就擋下（B1）：籃子裡實體的東西還在，直接清空的話，換 ID 後會被
    加給下一位（的已知問題）。結帳中要先取消結帳。
    """
    if 'user_id' not in session:
        return jsonify({"status": "error", "message": "未登入"}), 401
    cart_id = session.get('cart_id')
    if cart_id:
        status = cart_repo.get_status(cart_id)
        if status == 'checking_out':
            return jsonify({"status": "error", "code": "checking_out",
                            "message": "結帳進行中，請先返回購物車"}), 409
        if status == 'active':
            count = sum(it['quantity'] for it in cart_repo.get_cart_items(cart_id))
            if count > 0:
                return jsonify({"status": "error", "code": "cart_not_empty", "count": count,
                                "message": f"購物車還有 {count} 件商品，請先取出商品並確認移除"}), 409
            if not cart_repo.set_status(cart_id, 'abandoned', expect='active'):
                return jsonify({"status": "error", "message": "購物車狀態已變動，請重試"}), 409
        kiosk_cart, _ = cart_repo.get_kiosk()
        if kiosk_cart == cart_id:
            cart_repo.set_kiosk(None, None)
            _push_cart_counts()
    session.clear()
    return jsonify({"status": "success"})

@app.route('/api/me')
def get_me():
    if 'user_id' not in session:
        return jsonify({"status": "error"}), 401
    user = user_repo.get_by_id(session['user_id'])
    return jsonify({
        "username": user['username'],
        "card_last_four": user['card_last_four'] or "0000"
    })

# -------------------------------------------------------
# 購物車 API
# -------------------------------------------------------

@app.route('/api/add_to_cart', methods=['POST'])
def add_to_cart():
    """
    手動加入（無法辨識提示、admin 測試）。AI 流程由 handle_ai_signal 寫入。

    Q6：和 AI 加入一樣要擋結帳中、要廣播、要留紀錄。
    結帳中加入會讓顧客被多扣款；不廣播的話其他分頁看不到；不留紀錄就分不出哪些是
    手動加的。
    """
    data = request.json or {}
    if 'cart_id' not in session:
        return jsonify({"status": "error", "message": "未登入"}), 401
    product = product_repo.get_by_name(data.get('product_name') or '')
    if product is None:
        return jsonify({"status": "error", "message": "商品不存在"}), 404
    cart_id = session['cart_id']
    status = cart_repo.get_status(cart_id)
    if status != 'active':
        return jsonify({"status": "error", "message": "結帳進行中，無法加入"}), 409
    if data.get('event_id') and not data.get('confirm_duplicate'):
        # 從無法辨識提示加入，但這件可能已經被自動加入了（提示已被收回，或同款剛自動加入）。
        # 不直接拒絕：籃子裡真的可能有兩件，由顧客確認
        recent = db.query(
            "SELECT 1 FROM recognition_log WHERE cart_id = ? AND product_name = ? AND added = 1 "
            "AND note IS NULL AND recv_ts >= ? LIMIT 1",
            (cart_id, product['name'], time.time() - MANUAL_DUP_WINDOW_S))
        if recent or data.get('event_id') in _cancelled_unrecognized:
            name = product['display_name'] or product['name']
            return jsonify({"status": "confirm", "code": "maybe_duplicate",
                            "message": f"系統剛剛已經自動加入「{name}」。籃子裡真的有兩件嗎？"
                                       "按「確定」再加一件，按「取消」不加入"}), 409
    cart_repo.add_item(cart_id, product['id'], qty=1,
                       confidence=_parse_confidence(data.get('confidence')))
    db.execute(
        "INSERT INTO recognition_log (product_name, display_name, cart_id, added, note, event_id, recv_ts) "
        "VALUES (?, ?, ?, 1, 'manual', ?, ?)",
        (product['name'], product['display_name'], cart_id, data.get('event_id'), time.time()))
    _push_cart_counts()
    socketio.emit('update_cart_ui', {
        'product_name': product['name'], 'display_name': product['display_name'] or product['name'],
        'confidence': '手動', 'added': True, 'note': 'manual',
    })
    event_id = data.get('event_id')
    if event_id:
        # 從無法辨識提示加入的：告訴視覺端是哪個提示、選了哪個商品，
        # 那條軌跡才知道自己已經進購物車，拿出來要提示、放回來不能再加一次
        for sid in list(_ai_clients):
            socketio.emit('manual_item_added', {'event_id': event_id, 'db_key': product['name']}, to=sid)
    return jsonify({"status": "success", "item": product['name']})

@app.route('/api/remove_from_cart', methods=['POST'])
def remove_from_cart():
    """手動移除一件商品（重量觸發的自動移除日後沿用同一入口）"""
    if 'cart_id' not in session:
        return jsonify({"status": "error", "message": "未登入"}), 401
    data = request.json
    cart_id = session['cart_id']
    ok = cart_repo.remove_item(cart_id, data['product_id'], qty=1)
    if ok:
        # 留下移除紀錄。來源只收兩種值，其他（含舊前端沒帶）都當 manual
        source = data.get('source') if data.get('source') in ('prompt', 'manual') else 'manual'
        product = product_repo.get_by_id(data['product_id'])
        db.execute(
            "INSERT INTO removal_log (cart_id, product_id, product_name, quantity, source, event_id) "
            "VALUES (?, ?, ?, 1, ?, ?)",
            (cart_id, data['product_id'], product['name'] if product else None,
             source, data.get('event_id') if source == 'prompt' else None))
        _push_cart_counts()
        socketio.emit('update_cart_ui', {"removed": True})
        return jsonify({"status": "success"})
    return jsonify({"status": "error", "message": "購物車內無此商品"}), 404

@app.route('/api/get_cart', methods=['GET'])
def get_cart():
    if 'cart_id' in session:
        items = cart_repo.get_cart_items(session['cart_id'])
        return jsonify([dict(item) for item in items])
    return jsonify([])

@app.route('/api/checkout/begin', methods=['POST'])
def checkout_begin():
    """
    凍結購物車並回傳待付金額。

    凍結後 AI 訊號一律被拒。否則顧客在確認畫面上看到金額之後，鏡頭只要再多看
    到一樣東西就會被寫進來，結帳時重算總額就會多扣款。
    """
    cart_id = session.get('cart_id')
    if not cart_id:
        return jsonify({"status": "error", "message": "未登入或無購物車"}), 401

    status = cart_repo.get_status(cart_id)
    if status not in ('active', 'checking_out'):
        return jsonify({"status": "error",
                        "message": f"購物車狀態為 {status}，無法結帳"}), 409

    cart_repo.set_status(cart_id, 'checking_out')
    return jsonify({
        "status": "success",
        "items": [dict(i) for i in cart_repo.get_cart_items(cart_id)],
        "total": cart_repo.get_cart_total(cart_id),
    })


@app.route('/api/checkout/cancel', methods=['POST'])
def checkout_cancel():
    """離開結帳頁，解除凍結讓 AI 能繼續寫入。"""
    cart_id = session.get('cart_id')
    if cart_id:
        cart_repo.set_status(cart_id, 'active', expect='checking_out')
    return jsonify({"status": "success"})


@app.route('/api/checkout', methods=['POST'])
def api_checkout():
    """
    真實結帳交易 —— 寫入 orders 與明細快照、cart 標記 paid、解除綁定。

    需帶 expected_total：顧客只同意了畫面上看到的金額，伺服器端重算若不相符
    就退回重新確認，絕不逕自扣款。
    """
    cart_id = session.get('cart_id')
    if not cart_id:
        return jsonify({"status": "error", "message": "未登入或無購物車"}), 401

    total = cart_repo.get_cart_total(cart_id)
    if total <= 0:
        return jsonify({"status": "error", "message": "購物車是空的"}), 400

    expected = (request.json or {}).get('expected_total')
    if expected is None or int(expected) != int(total):
        return jsonify({"status": "error", "code": "total_changed",
                        "message": "購物車內容已變動，請重新確認金額",
                        "total": total}), 409

    items = [dict(i) for i in cart_repo.get_cart_items(cart_id)]
    user_id = session['user_id']

    def _commit(cur):
        # 只有處於 checking_out 的購物車能結帳，藉此擋掉重複提交造成的重複扣款
        cur.execute("UPDATE cart SET status = 'paid' "
                    "WHERE id = ? AND status = 'checking_out'", (cart_id,))
        if cur.rowcount != 1:
            raise RuntimeError("購物車狀態不允許結帳（可能已結過帳）")
        cur.execute("INSERT INTO orders (user_id, cart_id, total_amount) "
                    "VALUES (?, ?, ?)", (user_id, cart_id, total))
        order_id = cur.lastrowid
        for it in items:
            cur.execute(
                "INSERT INTO order_item (order_id, product_id, product_name, "
                "unit_price, quantity) VALUES (?, ?, ?, ?, ?)",
                (order_id, it['product_id'], it['name'], it['price'], it['quantity']))

    if not db.execute_transaction([_commit]):
        return jsonify({"status": "error", "message": "交易失敗，未扣款"}), 500

    kiosk_cart, _ = cart_repo.get_kiosk()
    if kiosk_cart == cart_id:
        cart_repo.set_kiosk(None, None)
        _push_cart_counts()
    session.pop('cart_id', None)

    return jsonify({"status": "success", "total": total})


# -------------------------------------------------------
# 商品 API
# -------------------------------------------------------

@app.route('/api/products', methods=['GET'])
def get_products():
    products = product_repo.list_all()
    return jsonify([dict(p) for p in products])

@app.route('/api/products', methods=['POST'])
def create_product():
    err = _require_admin()
    if err:
        return err
    data = request.json
    try:
        product_repo.create_product(data['name'], int(data['price']), data.get('weight_g'))
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route('/api/products/<int:product_id>', methods=['DELETE'])
def delete_product(product_id):
    err = _require_admin()
    if err:
        return err
    product_repo.delete(product_id)
    return jsonify({"status": "success"})

# -------------------------------------------------------
# 後台管理 API
# -------------------------------------------------------

@app.route('/api/users', methods=['GET'])
def get_users():
    err = _require_admin()
    if err:
        return err
    users = user_repo.list_all()
    return jsonify([dict(u) for u in users])


@app.route('/api/recognition_log', methods=['GET'])
def get_recognition_log():
    """最近辨識紀錄（admin 專用），?limit=50"""
    err = _require_admin()
    if err:
        return err
    limit = min(int(request.args.get('limit', 50)), 500)
    rows = db.query(
        "SELECT * FROM recognition_log ORDER BY id DESC LIMIT ?", (limit,)
    )
    return jsonify([dict(r) for r in rows])

if __name__ == '__main__':
    debug = os.environ.get('FLASK_DEBUG', '0') == '1'
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '5000'))
    socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
