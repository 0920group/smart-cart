def create_tables(db):
    db.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        real_name TEXT,
        phone TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        card_last_four TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)

    db.execute("""
    CREATE TABLE IF NOT EXISTS product (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        price INTEGER NOT NULL,
        weight_g INTEGER,
        image_url TEXT,
        category TEXT
    );
    """)

    # 若 DB 已存在但缺少 weight_g 欄位則補上（migration）
    existing_cols = [row['name'] for row in db.query("PRAGMA table_info(product)")]
    if 'weight_g' not in existing_cols:
        db.execute("ALTER TABLE product ADD COLUMN weight_g INTEGER")
    # 中文顯示名稱。name 是程式用的 key（Oat_milk），畫面要顯示中文
    if 'display_name' not in existing_cols:
        db.execute("ALTER TABLE product ADD COLUMN display_name TEXT")

    # users 補 role 欄位（'user' / 'admin'）
    user_cols = [row['name'] for row in db.query("PRAGMA table_info(users)")]
    if 'role' not in user_cols:
        db.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'")

    # 辨識紀錄表（規格書 FR028）—— 記錄每筆 AI 訊號，供日後量測誤辨率
    db.execute("""
    CREATE TABLE IF NOT EXISTS recognition_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        product_name TEXT NOT NULL,
        display_name TEXT,
        confidence FLOAT,
        cart_id TEXT,
        added INTEGER NOT NULL DEFAULT 0,
        note TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 量測欄位。既有資料庫要逐欄補，不能靠 CREATE TABLE IF NOT EXISTS——
    # 表已存在時那句什麼都不會做，新欄位永遠不會出現。
    #
    # similarity 與既有的 confidence 並存而不是取代它：confidence 是視覺端
    # 送來的整數百分比字串（"70%"），similarity 是同一個值的完整浮點數。
    # 離線重算門檻要用後者，前者已經把 0.704 和 0.709 抹成同一個數。
    log_cols = [row['name'] for row in db.query("PRAGMA table_info(recognition_log)")]
    for col, decl in (
        ("event_id",    "TEXT"),      # 對回視覺端 emits.csv 的關聯鍵
        ("trial_id",    "TEXT"),      # 測試場次編號
        ("track_id",    "INTEGER"),   # ByteTrack ID，用來查重複加入
        ("similarity",  "REAL"),      # 完整浮點相似度
        ("emit_ts",     "REAL"),      # 視覺端送出時間（epoch 秒）
        ("recv_ts",     "REAL"),      # 後端收到時間
    ):
        if col not in log_cols:
            db.execute(f"ALTER TABLE recognition_log ADD COLUMN {col} {decl}")

    db.execute("""
    CREATE TABLE IF NOT EXISTS cart (
        id TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL,
        status TEXT DEFAULT 'active',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );
    """)

    db.execute("""
    CREATE TABLE IF NOT EXISTS cart_item (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cart_id TEXT NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL DEFAULT 1,
        ai_confidence FLOAT,
        added_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (cart_id) REFERENCES cart(id),
        FOREIGN KEY (product_id) REFERENCES product(id),
        UNIQUE (cart_id, product_id)
    );
    """)

    # kiosk 單車模式的持久化指標。先前放在 app.py 的模組變數裡，伺服器重啟就
    # 遺失，導致瀏覽器仍登入中但 AI 訊號全被當成 no_active_cart 丟掉。
    db.execute("""
    CREATE TABLE IF NOT EXISTS kiosk_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        cart_id TEXT,
        user_id INTEGER,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)
    db.execute("INSERT OR IGNORE INTO kiosk_state (id, cart_id, user_id) VALUES (1, NULL, NULL)")

    db.execute("""
    CREATE TABLE IF NOT EXISTS orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        cart_id TEXT NOT NULL,
        total_amount INTEGER NOT NULL,
        payment_time DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (cart_id) REFERENCES cart(id)
    );
    """)

    # 訂單明細快照：結帳當下的品名與單價。不能只留 cart_id 去 join product，
    # 否則日後商品改價，歷史訂單的明細就會跟已收的 total_amount 對不起來。
    db.execute("""
    CREATE TABLE IF NOT EXISTS order_item (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        product_name TEXT NOT NULL,
        unit_price INTEGER NOT NULL,
        quantity INTEGER NOT NULL,
        FOREIGN KEY (order_id) REFERENCES orders(id),
        FOREIGN KEY (product_id) REFERENCES product(id)
    );
    """)

    # 顧客確認移除的紀錄。之前 remove_from_cart 只把 cart_item 減一件，
    # 事後無法回答「哪些商品常被放進去又拿出來」。新表用 IF NOT EXISTS，舊資料庫啟動時自動補上。
    # 不存姓名電話：顧客是誰由 cart_id 對回 cart.user_id。source 是 prompt（取出提示確認）
    # 或 manual（購物車列表的 ×）；從提示來的帶 event_id，對得回視覺端的 prompts.csv。
    db.execute("""
    CREATE TABLE IF NOT EXISTS removal_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cart_id TEXT NOT NULL,
        product_id INTEGER NOT NULL,
        product_name TEXT,
        quantity INTEGER NOT NULL DEFAULT 1,
        source TEXT NOT NULL,
        event_id TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """)
