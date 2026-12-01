"""
初始化商品資料庫。
執行方式：python seed_products.py

清除現有商品並插入新系統的 19 種商品（含暫定價格）。
"""

import os
from db.sql_database import Database
from db.schema import create_tables

PRODUCTS = [
    # (name,                               price, weight_g, image_url,                                    category)
    ("apple_red",                           25,    180,     "/static/images/蘋果.jpg",                    "Fresh"),
    ("apple_green",                         25,    180,     "/static/images/青蘋果.jpg",                  "Fresh"),
    ("lemon",                               15,    120,     "/static/images/檸檬.jpeg",                   "Fresh"),
    ("orange",                              20,    200,     "/static/images/橘子.jpg",                    "Fresh"),
    ("milk",                                45,    250,     "/static/images/牛奶.jpg",                    "Box"),
    ("Oat_milk",                            45,    250,     "/static/images/燕麥奶.jpeg",                 "Box"),
    ("Rice_milk",                           35,    250,     "/static/images/米漿.jpg",                    "Box"),
    ("Soy_milk",                            35,    250,     "/static/images/豆漿.jpg",                    "Box"),
    ("POCARI_SWEAT",                        30,    500,     "/static/images/寶礦力.webp",                 "Bottle"),
    ("water",                               15,    600,     "/static/images/多喝水.jpg",                  "Bottle"),
    ("Royal_Tea_Garden_green",              25,    550,     "/static/images/綠茶.jpg",                    "Bottle"),
    ("Royal_Tea_Garden_yellow",             25,    550,     "/static/images/四季春.jpg",                  "Bottle"),
    ("milk_candy",                          40,    115,     "/static/images/原味牛奶糖.jpg",              "Bag"),
    ("Morinaga_tea_candy",                  40,    115,     "/static/images/鐵觀音牛奶糖.png",            "Bag"),
    ("Oyster_Omelet_Flavor_Potato_Chips",   35,    57,      "/static/images/蚵仔煎.jpg",                  "Bag"),
    ("Squid_Snack-Braised_Flavor",          35,    65,      "/static/images/真魷味.png",                  "Bag"),
    # 價格是網路查到的超商售價，330ml、純喫茶未找到官方單價 ❓；重量用淨容量
    ("Coca_cola_600ml",                     35,    600,     "/static/images/可口可樂600ml.jpg",           "Bottle"),
    ("Coca_cola_330ml",                     25,    330,     "/static/images/可口可樂330ml.jpg",           "Can"),
    ("Pure_Tea_green_tea",                  25,    650,     "/static/images/純喫茶綠茶.jpg",              "Box"),
]

# 中文顯示名稱。購物車、結帳頁、手動加入選單顯示這個；視覺端 main.py 的
# PRODUCT_MAP 送出的 display_name 要和這裡一致（tests/test_display_names.py）
DISPLAY_NAMES = {
    "apple_red":                         "紅蘋果",
    "apple_green":                       "青蘋果",
    "lemon":                             "檸檬",
    "orange":                            "橘子",
    "milk":                              "鮮奶",
    "Oat_milk":                          "燕麥奶",
    "Rice_milk":                         "米漿",
    "Soy_milk":                          "豆漿",
    "POCARI_SWEAT":                      "寶礦力水得",
    "water":                             "多喝水礦泉水",
    "Royal_Tea_Garden_green":            "冰釀綠茶",      # 黃瓶蓋
    "Royal_Tea_Garden_yellow":           "台灣四季春",    # 綠瓶蓋
    "milk_candy":                        "原味牛奶糖",
    "Morinaga_tea_candy":                "鐵觀音牛奶糖",
    "Oyster_Omelet_Flavor_Potato_Chips": "蚵仔煎洋芋片",
    "Squid_Snack-Braised_Flavor":        "真魷味",
    "Coca_cola_600ml":                   "可口可樂600ml",
    "Coca_cola_330ml":                   "可口可樂330ml",
    "Pure_Tea_green_tea":                "純喫茶綠茶",
}


def insert_missing_products(db):
    """把 PRODUCTS 裡商品表還沒有的補進去，回傳補上的名稱。既有資料庫（demo 的 smart_cart.db）
    啟動時用：已存在的商品（含價格）、購物車、訂單都不動。seed() 會清空購物車，不能拿來補。"""
    existing = {r["name"] for r in db.query("SELECT name FROM product")}
    added = []
    for name, price, weight_g, image_url, category in PRODUCTS:
        if name not in existing:
            db.execute(
                "INSERT INTO product (name, price, weight_g, image_url, category) VALUES (?, ?, ?, ?, ?)",
                (name, price, weight_g, image_url, category)
            )
            added.append(name)
    return added


def sync_display_names(db):
    """把 DISPLAY_NAMES 寫進 product 表。既有資料庫（demo 的 smart_cart.db）啟動時補上，
    不必重新 seed；名稱改了也會跟著更新。後台新增、不在清單裡的商品不動。"""
    for name, display in DISPLAY_NAMES.items():
        db.execute("UPDATE product SET display_name = ? WHERE name = ?", (display, name))


def seed():
    db = Database(os.environ.get("SMART_CART_DB", "smart_cart.db"))
    create_tables(db)

    # 清除現有商品（保留使用者與訂單）
    db.execute("DELETE FROM cart_item")
    db.execute("DELETE FROM cart")
    db.execute("DELETE FROM product")
    print("已清除現有商品資料。")

    for name, price, weight_g, image_url, category in PRODUCTS:
        db.execute(
            "INSERT INTO product (name, price, weight_g, image_url, category) VALUES (?, ?, ?, ?, ?)",
            (name, price, weight_g, image_url, category)
        )
        print(f"  + {name:<45} NT${price}")

    sync_display_names(db)
    rows = db.query("SELECT COUNT(*) as cnt FROM product")
    print(f"\n完成！資料庫共 {rows[0]['cnt']} 筆商品。")
    db.close()

if __name__ == "__main__":
    seed()
