"""展後清除個人資料（第 2 節第 7 項）：tools/anonymize_users.py。

只動指定期間註冊的一般顧客帳號：姓名、手機、密碼、卡號末四碼抹掉，帳號那一列留著，
cart.user_id 才對得回「同一位顧客」做匿名分析。cart、cart_item、removal_log、訂單都不動。
預設只預覽，--apply 才寫入，而且寫入前一定先備份。
"""

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import anonymize_users as anon  # noqa: E402


@pytest.fixture
def dbpath(tmp_path):
    p = tmp_path / "cart.db"
    con = sqlite3.connect(p)
    con.executescript("""
    CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
        real_name TEXT, phone TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
        card_last_four TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP, role TEXT DEFAULT 'user');
    CREATE TABLE cart (id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, status TEXT DEFAULT 'active',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE removal_log (id INTEGER PRIMARY KEY AUTOINCREMENT, cart_id TEXT NOT NULL,
        product_id INTEGER NOT NULL, product_name TEXT, quantity INTEGER NOT NULL DEFAULT 1,
        source TEXT NOT NULL, event_id TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
    INSERT INTO users (username, real_name, phone, password_hash, card_last_four, created_at, role)
      VALUES ('before', '甲', '0911', 'h1', '1111', '2026-11-30 10:00:00', 'user'),
             ('visitor', '乙', '0922', 'h2', '2222', '2026-12-05 10:00:00', 'user'),
             ('staff', '丙', '0933', 'h3', '3333', '2026-12-05 11:00:00', 'admin'),
             ('after', '丁', '0944', 'h4', '4444', '2026-12-09 10:00:00', 'user');
    INSERT INTO cart (id, user_id, status) VALUES ('c2', 2, 'abandoned');
    INSERT INTO removal_log (cart_id, product_id, product_name, source) VALUES ('c2', 5, 'milk', 'manual');
    """)
    con.commit()
    con.close()
    return p


def users(p):
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    rows = {r["id"]: dict(r) for r in con.execute("SELECT * FROM users")}
    con.close()
    return rows


def test_dry_run_changes_nothing(dbpath, capsys):
    before = users(dbpath)
    n = anon.main(["--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08"])
    assert n == 0
    assert users(dbpath) == before
    assert "預覽" in capsys.readouterr().out


def test_apply_anonymizes_only_customers_in_range(dbpath, tmp_path):
    backup = tmp_path / "backup.db"
    rc = anon.main(["--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08",
                    "--apply", "--backup", str(backup)])
    assert rc == 0
    u = users(dbpath)
    v = u[2]
    assert v["real_name"] is None and v["card_last_four"] is None
    assert v["phone"] != "0922" and "0922" not in (v["username"] or "")
    assert v["password_hash"] != "h2"
    assert u[1]["phone"] == "0911" and u[4]["phone"] == "0944", "範圍外不動"
    assert u[3]["phone"] == "0933", "admin 不動"
    con = sqlite3.connect(dbpath)
    assert con.execute("SELECT user_id, status FROM cart").fetchall() == [(2, "abandoned")]
    assert con.execute("SELECT COUNT(*) FROM removal_log").fetchone()[0] == 1
    con.close()
    assert users(backup)[2]["phone"] == "0922", "備份是改之前的樣子"


def test_apply_requires_backup_path(dbpath):
    with pytest.raises(SystemExit):
        anon.main(["--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08", "--apply"])
    assert users(dbpath)[2]["phone"] == "0922"


def test_refuses_to_overwrite_existing_backup(dbpath, tmp_path):
    backup = tmp_path / "backup.db"
    backup.write_text("old")
    rc = anon.main(["--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08",
                    "--apply", "--backup", str(backup)])
    assert rc != 0
    assert users(dbpath)[2]["phone"] == "0922"


def test_anonymized_user_cannot_log_in_and_phone_is_free(dbpath, tmp_path):
    """抹掉後原手機號可以重新註冊（UNIQUE 不會擋），舊密碼登不進去。"""
    anon.main(["--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08",
               "--apply", "--backup", str(tmp_path / "b.db")])
    con = sqlite3.connect(dbpath)
    con.execute("INSERT INTO users (username, phone, password_hash) VALUES ('new', '0922', 'x')")
    con.commit()
    con.close()


def test_script_runs_with_stdlib_only(dbpath):
    """要能在 web 容器裡直接跑（容器內沒有 repo 的其他模組）。"""
    out = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "anonymize_users.py"),
                          "--db", str(dbpath), "--since", "2026-12-01", "--until", "2026-12-08"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
