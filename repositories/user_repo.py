import bcrypt

class UserRepository:
    def __init__(self, db):
        self.db = db

    def create_user(self, username, phone, password, card_last_four=None):
        password_hash = bcrypt.hashpw(
            password.encode(),
            bcrypt.gensalt()
        ).decode()
        # 第一位註冊者自動成為 admin（kiosk 佈建慣例），其餘為一般使用者
        count = self.db.query("SELECT COUNT(*) AS cnt FROM users")[0]['cnt']
        role = 'admin' if count == 0 else 'user'
        # Database.execute 失敗時只印訊息、回傳 None，不會丟例外。不檢查的話，
        # 呼叫端會以為寫入成功，接著用手機號碼查到的是別人的帳號。
        if self.db.execute(
            "INSERT INTO users (username, phone, password_hash, card_last_four, role) VALUES (?, ?, ?, ?, ?)",
            (username, phone, password_hash, card_last_four, role)
        ) is None:
            raise ValueError("建立帳號失敗")

    def authenticate(self, phone, password):
        rows = self.db.query("SELECT * FROM users WHERE phone = ?", (phone,))
        if not rows:
            return False
        stored_hash = rows[0]["password_hash"].encode()
        return bcrypt.checkpw(password.encode(), stored_hash)

    def get_by_phone(self, phone):
        rows = self.db.query(
            "SELECT id, username, card_last_four, role FROM users WHERE phone = ?", (phone,)
        )
        return rows[0] if rows else None

    def get_by_id(self, user_id):
        rows = self.db.query(
            "SELECT id, username, card_last_four, role FROM users WHERE id = ?", (user_id,)
        )
        return rows[0] if rows else None

    def list_all(self):
        return self.db.query(
            "SELECT id, username, phone, card_last_four, role, created_at FROM users ORDER BY id"
        )
