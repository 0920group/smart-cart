import sqlite3
import threading


class Database:
    """
    整個 web 共用的 SQLite 連線。

    web 跑 Werkzeug 開發伺服器（threading 模式），HTTP 請求和 Socket.IO 事件在不同執行緒，
    全部共用這一個物件。所以：
    - 每次呼叫各自開 cursor：原本共用一個 cursor，一個執行緒在 sqlite3_step（會放掉 GIL）時
      另一個執行緒對同一個 cursor 呼叫 execute，cursor 裡的 statement 被換掉，可能讀到已釋放的
      記憶體，造成 web 程序 segfault（都發生在兩個請求或事件同時寫資料庫的時候）
    - 同一時間只有一個執行緒用這個連線（RLock）：連線只有一個交易，別的執行緒的 commit 會把
      進行到一半的交易（結帳）一起寫死，之後 rollback 收不回來。RLock 讓交易裡的函式
      （同一個執行緒）還能再呼叫 query／execute
    """

    def __init__(self, db_path: str):
        self._lock = threading.RLock()
        try:
            self.conn = sqlite3.connect(db_path, check_same_thread=False)
            # 設定 row_factory 讓結果能像字典一樣用名稱取值
            self.conn.row_factory = sqlite3.Row
            # 強制啟動外鍵約束，確保資料關聯正確
            self.conn.execute("PRAGMA foreign_keys = ON;")
        except sqlite3.Error as e:
            print(f"資料庫連線失敗: {e}")

    def execute(self, sql: str, params=()):
        """執行新增、修改、刪除。回傳這次專用的 cursor（lastrowid、rowcount 不會被別人蓋掉）。"""
        with self._lock:
            cur = self.conn.cursor()
            try:
                cur.execute(sql, params)
                self.conn.commit() # 提交更改
                return cur
            except sqlite3.Error as e:
                print(f"執行錯誤 (SQL: {sql}): {e}")
                self.conn.rollback() # 發生錯誤時回滾，避免資料損毀
                return None

    def query(self, sql: str, params=()):
        """執行查詢"""
        with self._lock:
            cur = self.conn.cursor()
            try:
                return cur.execute(sql, params).fetchall() # 抓取所有結果
            except sqlite3.Error as e:
                print(f"查詢錯誤: {e}")
                return []
            finally:
                cur.close()

    def execute_transaction(self, queries_with_params):
        """
        一次執行多筆指令 (交易模式)
        適用於：結帳 (扣庫存 + 建立訂單 + 清空購物車)

        每個項目可以是 (sql, params)，也可以是一個接收 cursor 的函式——
        後者用於需要在交易中取得 lastrowid 的情況（例如訂單明細要接在訂單之後）。
        整個交易期間持有鎖，別的執行緒的寫入要等交易結束。
        """
        with self._lock:
            cur = self.conn.cursor()
            try:
                for entry in queries_with_params:
                    if callable(entry):
                        entry(cur)
                    else:
                        sql, params = entry
                        cur.execute(sql, params)
                self.conn.commit()
                return True
            except Exception as e:
                print(f"交易失敗，已全部撤回: {e}")
                self.conn.rollback()
                return False
            finally:
                cur.close()

    def close(self):
        """關閉資料庫連線"""
        with self._lock:
            if self.conn:
                self.conn.close()
