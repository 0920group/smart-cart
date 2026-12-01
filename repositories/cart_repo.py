class CartRepository:
    def __init__(self, db):
        self.db = db

    def create_cart(self, cart_id, user_id):
        self.db.execute(
            "INSERT INTO cart (id, user_id) VALUES (?, ?)",
            (cart_id, user_id)
        )

    def get_active_cart_by_user(self, user_id):
        """取得使用者現有的 active 購物車（沿用而非每次登入新建）"""
        rows = self.db.query(
            "SELECT id FROM cart WHERE user_id = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
            (user_id,)
        )
        return rows[0]['id'] if rows else None

    def add_item(self, cart_id, product_id, qty=1, confidence=None):
        # ai_confidence 取「最低」而非覆蓋：同一列可能累積多次加入，保留最弱的
        # 那次證據才有辨識品質上的意義，覆蓋成最新值會讓這個欄位失去用途。
        self.db.execute("""
        INSERT INTO cart_item (cart_id, product_id, quantity, ai_confidence)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(cart_id, product_id)
        DO UPDATE SET
            quantity = quantity + excluded.quantity,
            ai_confidence = MIN(
                COALESCE(cart_item.ai_confidence, excluded.ai_confidence),
                COALESCE(excluded.ai_confidence, cart_item.ai_confidence)
            )
        """, (cart_id, product_id, qty, confidence))

    def remove_item(self, cart_id, product_id, qty=1):
        """減少數量，歸零則刪除該列。回傳是否有更動。"""
        rows = self.db.query(
            "SELECT quantity FROM cart_item WHERE cart_id = ? AND product_id = ?",
            (cart_id, product_id)
        )
        if not rows:
            return False
        if rows[0]['quantity'] > qty:
            self.db.execute(
                "UPDATE cart_item SET quantity = quantity - ? WHERE cart_id = ? AND product_id = ?",
                (qty, cart_id, product_id)
            )
        else:
            self.db.execute(
                "DELETE FROM cart_item WHERE cart_id = ? AND product_id = ?",
                (cart_id, product_id)
            )
        return True

    def get_cart_items(self, cart_id):
        return self.db.query("""
        SELECT
            p.id AS product_id,
            p.name,
            COALESCE(p.display_name, p.name) AS display_name,
            p.price,
            ci.quantity,
            p.price * ci.quantity AS subtotal
        FROM cart_item ci
        JOIN product p ON ci.product_id = p.id
        WHERE ci.cart_id = ?
        """, (cart_id,))

    def get_cart_total(self, cart_id):
        rows = self.db.query("""
        SELECT COALESCE(SUM(p.price * ci.quantity), 0) AS total
        FROM cart_item ci
        JOIN product p ON ci.product_id = p.id
        WHERE ci.cart_id = ?
        """, (cart_id,))
        return rows[0]['total'] if rows else 0

    # ── 購物車狀態 ────────────────────────────────────────────────────────────

    def get_status(self, cart_id):
        rows = self.db.query("SELECT status FROM cart WHERE id = ?", (cart_id,))
        return rows[0]['status'] if rows else None

    def set_status(self, cart_id, status, expect=None):
        """
        改變購物車狀態。expect 不為 None 時只在目前狀態相符才更動，
        回傳是否真的改到——用來避免兩個請求同時結帳。
        """
        if expect is None:
            self.db.execute("UPDATE cart SET status = ? WHERE id = ?", (status, cart_id))
            return True
        rows = self.db.query(
            "SELECT status FROM cart WHERE id = ?", (cart_id,))
        if not rows or rows[0]['status'] != expect:
            return False
        self.db.execute(
            "UPDATE cart SET status = ? WHERE id = ? AND status = ?",
            (status, cart_id, expect))
        return True

    # ── kiosk 單車指標（持久化，重啟後仍在）──────────────────────────────────

    def get_kiosk(self):
        rows = self.db.query("SELECT cart_id, user_id FROM kiosk_state WHERE id = 1")
        if not rows:
            return None, None
        return rows[0]['cart_id'], rows[0]['user_id']

    def set_kiosk(self, cart_id, user_id):
        self.db.execute(
            "UPDATE kiosk_state SET cart_id = ?, user_id = ?, "
            "updated_at = CURRENT_TIMESTAMP WHERE id = 1",
            (cart_id, user_id))
