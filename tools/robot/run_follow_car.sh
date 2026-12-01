#!/usr/bin/env bash
# 實車啟動：在 AGX 上執行。讀 car.env，拒絕還有 REPLACE_ME 的設定，然後執行
#   python3 -m follow.runner --live --ros2 --detector <engine> --out-dir "$B0_REC/car_<時間戳>" "$@"
# 其餘參數（--max-linear、--max-angular、--no-publish、--dry-cmd、--max-seconds…）由命令列帶入。
# --dry-cmd：整條流程照跑、照常記錄，但速度指令改發到 /follow/dry_cmd_vel，不會送到底盤。
#
# 車上要先跑 bringup 與 tools/robot/cmd_vel_guard.py（見 tools/robot/README.md）。
#
# 環境變數：
#   CAR_ENV             改用別的設定檔（預設同目錄的 car.env）
#   B0_REC              輸出根目錄（預設 /home/user01/project/b0_recordings）
#   FOLLOW_DETECTOR     YOLO-pose engine 路徑（預設 $FOLLOW_ASSETS/yolo26n-pose.engine）
#   LIBREALSENSE_PY     自行編譯的 pyrealsense2 所在目錄（預設 /home/user01/librealsense/build/Release）
#   FOLLOW_CAR_DRY_RUN  設為 1 時只印出要執行的指令與環境，不執行（連 runner 都不會啟動；和 --dry-cmd 不同）
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
CAR_ENV="${CAR_ENV:-$HERE/car.env}"
# 偵測模型：預設 $FOLLOW_ASSETS/yolo26n-pose.engine；FOLLOW_DETECTOR 可直接指定
DETECTOR="${FOLLOW_DETECTOR:-${FOLLOW_ASSETS:-/home/user01/follow_pipeline}/yolo26n-pose.engine}"

if [ ! -f "$CAR_ENV" ]; then
  echo "錯誤：找不到 $CAR_ENV" >&2
  exit 2
fi
# 只看設定行：第一個非空白字元是 # 的註解行不算（說明文字裡提到 REPLACE_ME 不該擋下）
if awk '!/^[[:space:]]*#/ && /REPLACE_ME/ { print FILENAME ":" FNR ": " $0; found = 1 } END { exit !found }' \
    "$CAR_ENV" >&2; then
  echo "錯誤：$CAR_ENV 裡還有 REPLACE_ME（上面列出的行）。先量好相機外參再填，見 docs/car_demo_runbook.md 第 1 步" >&2
  exit 2
fi

# ROS 的 setup.bash 會讀未設定的變數，所以不開 set -u
if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
elif [ "${FOLLOW_CAR_DRY_RUN:-0}" != "1" ]; then
  echo "錯誤：找不到 /opt/ros/humble/setup.bash" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$CAR_ENV"
# 鏡頭偏航：舊的 car.env 沒有這一行時視為 0
export CAMERA_YAW_DEG="${CAMERA_YAW_DEG:-0}"
# pyrealsense2 是自行編譯的；非互動 shell 不會讀 ~/.bashrc 的 PYTHONPATH
export PYTHONPATH="${LIBREALSENSE_PY:-/home/user01/librealsense/build/Release}${PYTHONPATH:+:$PYTHONPATH}"

B0_REC="${B0_REC:-/home/user01/project/b0_recordings}"
OUT_DIR="$B0_REC/car_$(date +%Y%m%d_%H%M%S)"
CMD=(python3 -m follow.runner --live --ros2 --detector "$DETECTOR" --out-dir "$OUT_DIR" "$@")

for arg in "$@"; do
  if [ "$arg" = "--dry-cmd" ]; then
    echo "=================================================================="
    echo "⚠️  乾跑模式：指令不會送到底盤（速度指令改發到 /follow/dry_cmd_vel）"
    echo "=================================================================="
    break
  fi
done
echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-} CONTROL_MODE=${CONTROL_MODE:-}"
echo "CAMERA_PITCH_DEG=$CAMERA_PITCH_DEG CAMERA_HEIGHT_M=$CAMERA_HEIGHT_M CAMERA_FORWARD_M=$CAMERA_FORWARD_M CAMERA_LATERAL_M=$CAMERA_LATERAL_M CAMERA_YAW_DEG=$CAMERA_YAW_DEG"
echo "${CMD[*]}"
if [ "${FOLLOW_CAR_DRY_RUN:-0}" = "1" ]; then
  exit 0
fi
cd "$REPO_ROOT"
exec "${CMD[@]}"
