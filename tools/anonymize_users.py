#!/usr/bin/env python3
"""
展後清除個人資料：把展演期間註冊的顧客帳號匿名化。

**只寫不跑**：展後由管理者執行。預設只預覽；加 --apply 才寫入，而且一定要給 --backup，
寫入前先用 SQLite backup API 完整備份（備份檔已存在就拒絕，不覆蓋）。

做法：帳號那一列留著（cart.user_id 還對得回「同一位顧客」，匿名分析用得到），
姓名、手機、密碼、卡號末四碼抹掉。cart、cart_item、removal_log、orders、order_item 都不動。
只動 role 不是 admin 的帳號，而且只動 created_at 落在 [--since, --until) 的。

只用標準函式庫，可以直接在 web 容器裡跑（資料庫在 cart-data volume 的 /data）：

    docker compose cp tools/anonymize_users.py web:/tmp/
    docker compose exec web python /tmp/anonymize_users.py \\
        --db /data/smart_cart.db --since <開始 UTC> --until <結束 UTC>
    # 確認預覽的名單後
    docker compose exec web python /tmp/anonymize_users.py \\
        --db /data/smart_cart.db --since <開始 UTC> --until <結束 UTC> \\
        --apply --backup /data/smart_cart.before-anonymize.db

created_at 是 SQLite 的 CURRENT_TIMESTAMP，**UTC**。台灣時間 00:00 是 UTC 前一天 16:00，
範圍要用 UTC 給。
"""

import argparse
import sqlite3
import sys
from pathlib import Path


def _targets(con, since, until):
    return con.execute(
        "SELECT id, username, created_at FROM users "
        "WHERE created_at >= ? AND created_at < ? AND COALESCE(role, 'user') != 'admin' "
        "ORDER BY id", (since, until)).fetchall()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--db", required=True, help="smart_cart.db 路徑")
    p.add_argument("--since", required=True, help="起（含），UTC，例如 2026-01-01 16:00:00")
    p.add_argument("--until", required=True, help="迄（不含），UTC")
    p.add_argument("--apply", action="store_true", help="真的寫入（預設只預覽）")
    p.add_argument("--backup", help="--apply 時必填：寫入前的完整備份路徑，不能已存在")
    args = p.parse_args(argv)
    if args.apply and not args.backup:
        p.error("--apply 一定要給 --backup，先備份再改")

    db = Path(args.db)
    if not db.exists():
        print(f"[錯誤] 找不到資料庫 {db}")
        return 1
    con = sqlite3.connect(db)
    rows = _targets(con, args.since, args.until)
    mode = "寫入" if args.apply else "預覽（加 --apply 才會寫入）"
    print(f"[{mode}] {db}：{args.since} ≤ created_at < {args.until}，一般顧客 {len(rows)} 個帳號")
    for uid, name, created in rows:
        print(f"  id={uid}  註冊 {created}")
    if not args.apply:
        con.close()
        return 0

    backup = Path(args.backup)
    if backup.exists():
        print(f"[錯誤] 備份檔已存在，不覆蓋：{backup}")
        con.close()
        return 1
    dst = sqlite3.connect(backup)
    con.backup(dst)
    dst.close()
    print(f"[備份] {backup}")

    with con:
        for uid, _, _ in rows:
            # phone 是 UNIQUE NOT NULL：換成帶 id 的佔位字串，原號碼之後可以重新註冊。
            # password_hash 換成不可能是雜湊結果的字串，這個帳號再也登不進去
            con.execute(
                "UPDATE users SET username = ?, real_name = NULL, phone = ?, "
                "password_hash = '!anonymized', card_last_four = NULL WHERE id = ?",
                (f"anon-{uid}", f"anon-{uid}", uid))
    con.close()
    print(f"[完成] 已匿名化 {len(rows)} 個帳號；cart、cart_item、removal_log、訂單未動")
    return 0


if __name__ == "__main__":
    sys.exit(main())
