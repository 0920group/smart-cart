#!/usr/bin/env bash
# 實車開車前的一鍵檢查：在 AGX 上、run_follow_car.sh 之前跑一次。
#
#   tools/robot/preflight.sh            # 全部項目（ROS 項目用環境裡的 ROS_DOMAIN_ID，必須是 30）
#   tools/robot/preflight.sh --skip-ros # 只檢查本機項目
#   tools/robot/preflight.sh --only-odom-hz  # 只量 /odom 頻率（不檢查 ROS_DOMAIN_ID；測試用）
#   tools/robot/preflight.sh --dry-cmd  # 要跑 run_follow_car.sh --dry-cmd：guard 沒開不算失敗（指令本來就不經過它）
#
# 唯讀：不發布任何 ROS 訊息、不開相機（只讀 lsusb 與 /sys）、不用 sudo、不改任何設定。
# 需要 sudo 才能修正的項目只印出指令，不執行。
# 每一項印 PASS／WARN／FAIL，最後印總結；有 FAIL 時 exit 1，否則 exit 0。
#
# 環境變數：
#   CAR_ENV   相機外參設定檔（預設同目錄的 car.env）
#   B0_REC    錄影輸出根目錄（預設 /home/user01/project/b0_recordings）
#   WIFI_IF   WiFi 介面（預設 wlP1p1s0）
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAR_ENV="${CAR_ENV:-$HERE/car.env}"
B0_REC="${B0_REC:-/home/user01/project/b0_recordings}"
WIFI_IF="${WIFI_IF:-wlP1p1s0}"
MIN_FREE_GB=5
ROS_EXPECTED_DOMAIN=30

ODOM_MIN_HZ=15
ODOM_WAIT_S=10      # 等 /odom 出現在 topic list 的上限
ODOM_MEASURE_S=8    # 量測視窗

SKIP_ROS=0
ONLY_ODOM_HZ=0
DRY_CMD=0
for arg in "$@"; do
  case "$arg" in
    --skip-ros) SKIP_ROS=1 ;;
    --only-odom-hz) ONLY_ODOM_HZ=1 ;;
    --dry-cmd) DRY_CMD=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "未知參數：$arg（只接受 --skip-ros、--only-odom-hz、--dry-cmd）" >&2; exit 2 ;;
  esac
done

N_PASS=0; N_WARN=0; N_FAIL=0
FAILED=()
report() {  # report STATUS 名稱 說明
  local status="$1" name="$2" detail="$3"
  printf '[%s] %s：%s\n' "$status" "$name" "$detail"
  case "$status" in
    PASS) N_PASS=$((N_PASS + 1)) ;;
    WARN) N_WARN=$((N_WARN + 1)) ;;
    FAIL) N_FAIL=$((N_FAIL + 1)); FAILED+=("$name") ;;
  esac
}

# /odom 頻率：先等 topic 出現（DDS 探索），再量 ODOM_MEASURE_S 秒。
# 「看不到 topic」「看得到但量不到」「量到但低於門檻」是三種不同的訊息。
check_odom_hz() {
  local waited_start=$SECONDS seen=0 listing
  while [ $((SECONDS - waited_start)) -lt "$ODOM_WAIT_S" ]; do
    listing="$(timeout 4 ros2 topic list --no-daemon --spin-time 1 2>&1)"
    if printf '%s\n' "$listing" | command grep -qx "/odom"; then
      seen=1
      break
    fi
  done
  if [ "$seen" != "1" ]; then
    report FAIL "/odom 頻率" "量不到：${ODOM_WAIT_S} 秒內 topic list 看不到 /odom（bringup 有開嗎？domain 對嗎？）"
    return
  fi
  local hz
  # PYTHONUNBUFFERED：timeout 結束 ros2 時，管線裡還沒 flush 的輸出會整段遺失
  hz="$(PYTHONUNBUFFERED=1 timeout "$ODOM_MEASURE_S" ros2 topic hz /odom 2>&1 \
        | sed -n 's/^average rate: \([0-9.]*\)$/\1/p' | tail -1)"
  if [ -z "$hz" ]; then
    report FAIL "/odom 頻率" "量不到：/odom 在 topic list 裡，但 ${ODOM_MEASURE_S} 秒內 ros2 topic hz 算不出頻率（收到的訊息少於兩筆）"
  elif awk -v h="$hz" -v m="$ODOM_MIN_HZ" 'BEGIN { exit !(h >= m) }'; then
    report PASS "/odom 頻率" "${hz} Hz（≥ ${ODOM_MIN_HZ}，量 ${ODOM_MEASURE_S} 秒）"
  else
    report FAIL "/odom 頻率" "低於門檻：${hz} Hz < ${ODOM_MIN_HZ} Hz（量 ${ODOM_MEASURE_S} 秒）；WiFi 省電、Nav2、DDS 流量？"
  fi
}

if [ "$ONLY_ODOM_HZ" = "1" ]; then
  if [ -z "$(command -v ros2)" ] && [ -f /opt/ros/humble/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
  fi
  check_odom_hz
  echo "總結：PASS $N_PASS，WARN $N_WARN，FAIL $N_FAIL${FAILED:+（FAIL：${FAILED[*]}）}"
  [ "$N_FAIL" -eq 0 ]
  exit $?
fi

# 1. tmux
if [ -n "${TMUX:-}" ]; then
  report PASS "tmux" "在 tmux 裡（$TMUX）"
else
  report WARN "tmux" "不在 tmux 裡；SSH 斷線會連帶殺掉 runner。先 tmux new -s car"
fi

# 2. WiFi 省電
ps_out="$(timeout 3 iw dev "$WIFI_IF" get power_save 2>&1)"; rc=$?
if [ $rc -eq 0 ] && printf '%s' "$ps_out" | command grep -qi "power save: off"; then
  report PASS "WiFi 省電" "$WIFI_IF $ps_out"
else
  report FAIL "WiFi 省電" "$WIFI_IF：${ps_out:-（無輸出）}（exit $rc）；請執行：sudo iw dev $WIFI_IF set power_save off"
fi

# 3. 相機：只讀 lsusb 與 /sys，不開裝置
cam_line="$(lsusb -d 8086:0b07 2>&1)"; rc=$?
if [ $rc -ne 0 ] || [ -z "$cam_line" ]; then
  report FAIL "相機 D435" "lsusb 找不到 8086:0b07（exit $rc）；檢查 USB 線與插座"
else
  speed=""
  for d in /sys/bus/usb/devices/*; do
    if [ -f "$d/idVendor" ] && [ "$(cat "$d/idVendor")" = "8086" ] && [ "$(cat "$d/idProduct")" = "0b07" ]; then
      speed="$(cat "$d/speed")"
      break
    fi
  done
  if [ "$speed" = "5000" ] || [ "$speed" = "10000" ]; then
    report PASS "相機 D435" "$cam_line；連線速度 ${speed}M"
  else
    report FAIL "相機 D435" "$cam_line；連線速度 ${speed:-讀不到}M，應為 5000M（USB 3）；換線或換 USB 3 插座"
  fi
fi

# 4. 沒有其他 runner／b0_capture 在跑（會搶相機）
# 只看 python 行程本身（包著它的 shell 不算），每個行程印 pid 與指令前 100 字
others="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^python/ && /follow\.runner|b0_capture/' | cut -c1-100)"
if [ -z "$others" ]; then
  report PASS "其他行程" "沒有 follow.runner 或 b0_capture 在跑"
else
  report FAIL "其他行程" "已有行程在跑，先結束它們：$(printf '%s' "$others" | tr '\n' ';' | sed 's/;$//')"
fi

# 5. 錄影目錄空間
probe="$B0_REC"
[ -d "$probe" ] || probe="$(dirname "$probe")"
avail="$(df -B1 --output=avail "$probe" 2>&1 | tail -1 | tr -d ' ')"
if printf '%s' "$avail" | command grep -Eq '^[0-9]+$'; then
  gb="$(awk -v b="$avail" 'BEGIN { printf "%.1f", b / 1e9 }')"
  if awk -v b="$avail" -v m="$MIN_FREE_GB" 'BEGIN { exit !(b > m * 1e9) }'; then
    report PASS "錄影空間" "$B0_REC 可用 ${gb} GB"
  else
    report WARN "錄影空間" "$B0_REC 只剩 ${gb} GB（< ${MIN_FREE_GB} GB）"
  fi
else
  report WARN "錄影空間" "讀不到 $probe 的可用空間：$avail"
fi

# 6. car.env 相機外參（不 source，只讀設定行）
if [ ! -f "$CAR_ENV" ]; then
  report FAIL "car.env" "找不到 $CAR_ENV"
else
  vals=""
  for key in CAMERA_PITCH_DEG CAMERA_HEIGHT_M CAMERA_FORWARD_M CAMERA_LATERAL_M CAMERA_YAW_DEG; do
    v="$(awk -v k="$key" '!/^[[:space:]]*#/ && $0 ~ "^[[:space:]]*(export[[:space:]]+)?" k "=" {
           sub(/^[[:space:]]*(export[[:space:]]+)?[A-Z_]+=/, ""); val = $0 } END { print val }' "$CAR_ENV")"
    if [ -z "$v" ] && [ "$key" = "CAMERA_YAW_DEG" ]; then
      v="0（未設定，視為 0）"
    fi
    vals="$vals $key=${v:-（未設定）}"
  done
  if awk '!/^[[:space:]]*#/ && /REPLACE_ME/ { found = 1 } END { exit !found }' "$CAR_ENV"; then
    report FAIL "car.env" "還有 REPLACE_ME：$vals"
  else
    report PASS "car.env" "$vals"
  fi
fi

# 7. nvpmodel
nvp="$(timeout 3 nvpmodel -q 2>&1)"; rc=$?
mode="$(printf '%s\n' "$nvp" | command grep -m1 "NV Power Mode")"
if [ $rc -eq 0 ] && [ -n "$mode" ]; then
  report PASS "nvpmodel" "$mode"
else
  report WARN "nvpmodel" "UNKNOWN（exit $rc）"
fi

# 8. tegrastats 取樣一次
teg="$(timeout 3 tegrastats --interval 500 2>&1 | head -1)"
if [ -n "$teg" ] && printf '%s' "$teg" | command grep -q "mW"; then
  if printf '%s' "$teg" | command grep -q "VDD_IN"; then
    p="$(printf '%s' "$teg" | command grep -o 'VDD_IN [0-9]*mW')"
    report PASS "tegrastats" "$p"
  else
    # AGX Orin 沒有 VDD_IN 這條 rail；印出三條 rail 與總和
    rails="$(printf '%s' "$teg" | command grep -oE '(VDD_GPU_SOC|VDD_CPU_CV|VIN_SYS_5V0) [0-9]+mW')"
    sum="$(printf '%s\n' "$rails" | awk '{ gsub("mW", "", $2); s += $2 } END { print s }')"
    temp="$(printf '%s' "$teg" | command grep -oE 'tj@[0-9.]+C')"
    report PASS "tegrastats" "沒有 VDD_IN；$(printf '%s' "$rails" | tr '\n' ' ')；合計 ${sum}mW；$temp"
  fi
else
  report WARN "tegrastats" "取樣失敗：${teg:-（無輸出）}"
fi

# 9. ROS（唯讀：topic list／info／hz，不發布）
if [ "$SKIP_ROS" = "1" ]; then
  echo "[SKIP] ROS：--skip-ros"
else
  if [ -z "$(command -v ros2)" ] && [ -f /opt/ros/humble/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
  fi
  if [ -z "$(command -v ros2)" ]; then
    report FAIL "ROS" "找不到 ros2（/opt/ros/humble/setup.bash 不存在？）"
  else
    if [ "${ROS_DOMAIN_ID:-}" = "$ROS_EXPECTED_DOMAIN" ]; then
      report PASS "ROS_DOMAIN_ID" "$ROS_DOMAIN_ID"
    else
      report FAIL "ROS_DOMAIN_ID" "${ROS_DOMAIN_ID:-（未設）}，實車必須是 $ROS_EXPECTED_DOMAIN；export ROS_DOMAIN_ID=$ROS_EXPECTED_DOMAIN"
    fi
    topics="$(timeout 6 ros2 topic list --no-daemon --spin-time 3 2>&1)"; rc=$?
    missing=""
    for t in /odom /scan /cmd_vel; do
      printf '%s\n' "$topics" | command grep -qx "$t" || missing="$missing $t"
    done
    if [ $rc -eq 0 ] && [ -z "$missing" ]; then
      # 注意：本機 ros2 bag record 的訂閱也會讓話題出現在 list 裡；樹莓派是否可見看下面的 guard／發布者／頻率
      report PASS "topic list" "/odom /scan /cmd_vel 都在"
    else
      report FAIL "topic list" "缺少：${missing:- }（exit $rc）；bringup 有開嗎？domain 對嗎？"
    fi
    count_of() {  # count_of topic 欄位（Publisher|Subscription）→ 數字或空字串
      timeout 6 ros2 topic info --no-daemon --spin-time 3 "$1" 2>&1 \
        | sed -n "s/^$2 count: \([0-9]*\)$/\1/p"
    }
    # 只算節點名稱是 cmd_vel_guard 的訂閱者：AGX 本機的 ros2 bag record 也會訂閱 /follow/cmd_vel，
    # 只看 Subscription count 的話，樹莓派整台不可見時這項仍會誤判成 PASS。
    guard_subs_of() {
      timeout 6 ros2 topic info -v --no-daemon --spin-time 3 /follow/cmd_vel 2>&1 \
        | awk '/^Node name:/{n=$3} /^Endpoint type: SUBSCRIPTION/{if (n=="cmd_vel_guard") c++} END{print c+0}'
    }
    subs="$(guard_subs_of)"
    if [ -n "$subs" ] && [ "$subs" -ge 1 ]; then
      report PASS "guard 訂閱" "/follow/cmd_vel 的 cmd_vel_guard 訂閱者 $subs"
    elif [ "$DRY_CMD" = "1" ]; then
      report WARN "guard 訂閱" "/follow/cmd_vel 訂閱者 ${subs:-讀不到}；乾跑不經過 guard，不影響校正，但要開車前一定要開"
    else
      report FAIL "guard 訂閱" "/follow/cmd_vel 訂閱者 ${subs:-讀不到}；樹莓派上的 cmd_vel_guard.py 沒在跑"
    fi
    pubs="$(count_of /cmd_vel Publisher)"
    if [ "$pubs" = "1" ]; then
      report PASS "/cmd_vel 發布者" "1（只有 guard）"
    elif [ "$DRY_CMD" = "1" ] && [ "$pubs" = "0" ]; then
      report PASS "/cmd_vel 發布者" "0（guard 沒開；乾跑時沒有人送指令給底盤）"
    elif [ "$DRY_CMD" = "1" ]; then
      report WARN "/cmd_vel 發布者" "${pubs:-讀不到}；乾跑本身不發布 /cmd_vel，但 teleop 之類的程式還能讓車子動，校正前先關掉"
    else
      report FAIL "/cmd_vel 發布者" "${pubs:-讀不到}，必須剛好 1（只有 guard）；> 1 代表 teleop 還開著，0 代表 guard 沒在跑"
    fi
    if [ "$DRY_CMD" = "1" ]; then
      # 乾跑期間 /follow/cmd_vel 不該有任何發布者，否則 guard 會把別人的指令轉給底盤
      follow_pubs="$(count_of /follow/cmd_vel Publisher)"
      if [ "${follow_pubs:-0}" = "0" ]; then
        report PASS "/follow/cmd_vel 發布者" "0（乾跑不會發到這裡）"
      else
        report FAIL "/follow/cmd_vel 發布者" "$follow_pubs；有別的程式（沒加 --dry-cmd 的 runner？）在發指令給 guard，車子可能會動"
      fi
    fi
    check_odom_hz
  fi
fi

echo "總結：PASS $N_PASS，WARN $N_WARN，FAIL $N_FAIL${FAILED:+（FAIL：${FAILED[*]}）}"
[ "$N_FAIL" -eq 0 ]
