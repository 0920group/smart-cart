"""
AI 模型行為模擬器（更新版）
模擬 main.py 的 Socket.IO 輸出格式，供無攝影機時 demo 全系統流程。
商品序列取自 main.py 的 PRODUCT_MAP，保證與資料庫 seed 一致。

執行：python simulate.py            # 預設連 127.0.0.1:5000
      SMART_CART_SERVER=http://web:5000 python simulate.py
"""
import os
import random
import time
import socketio

# 與 main.py 相同的商品對映（db_key 對齊 seed_products.py）
DEMO_SEQUENCE = [
    {"display_name": "寶礦力水得", "name": "POCARI_SWEAT"},
    {"display_name": "多喝水礦泉水", "name": "water"},
    {"display_name": "寶礦力水得", "name": "POCARI_SWEAT"},   # 再掃一次 → 數量 +1
    {"display_name": "鮮奶",       "name": "milk"},
    {"display_name": "紅蘋果",     "name": "apple_red"},
    {"display_name": "蚵仔煎洋芋片", "name": "Oyster_Omelet_Flavor_Potato_Chips"},
    {"display_name": "紅蘋果",     "name": "apple_red"},      # 再掃一次 → 數量 +1
]

SERVER = os.environ.get("SMART_CART_SERVER", "http://127.0.0.1:5000")

sio = socketio.Client()
try:
    sio.connect(SERVER)
    print(f"已連線至後端伺服器 {SERVER}")
except Exception as e:
    print(f"無法連線至伺服器，請先啟動 app.py ({e})")
    exit(1)

print("AI 視覺模擬啟動...")

for product in DEMO_SEQUENCE:
    # 模擬相機找到商品所需的時間（1.5 ~ 3 秒）
    time.sleep(random.uniform(1.5, 3.0))
    score = random.randint(84, 97)
    sio.emit('ai_detected_product', {
        'name': product['name'],
        'display_name': product['display_name'],
        'confidence': f"{score}%"
    })
    print(f"訊號已送出: {product['display_name']} ({score}%)")

sio.disconnect()
print("模擬結束。")
