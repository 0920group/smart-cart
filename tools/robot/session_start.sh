#!/usr/bin/env bash
# 開工：在 AGX 由人執行一次。檢查環境，開好 tmux 視窗：0 操作、1 守門狀態、2 bag 錄影、3 tegrastats。
#   tools/robot/session_start.sh [--dry-run]
# 不用 sudo。WiFi 省電是 on 時只印出要你自己執行的指令。--dry-run 只印出會執行的指令。
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
B0_REC="${B0_REC:-/home/user01/project/b0_recordings}"
WIFI_IF="${WIFI_IF:-wlP1p1s0}"
SESSION="${FIELD_TMUX:-field}"
TS="$(date +%Y%m%d_%H%M%S)"
BAG_DIR="$B0_REC/scan_$TS"
TEGRA_LOG="$B0_REC/analysis/tegrastats_$TS.log"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
TOPICS="/scan /cmd_vel_guard/status /odom /follow/cmd_vel /cmd_vel"
ROS_ENV="source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=30"

run() {  # 印出再執行
  echo "+ $*"
  [ "$DRY" = "1" ] || eval "$@"
}

if [ "$(pwd)" != "$REPO_ROOT" ]; then
  echo "切到 $REPO_ROOT"
  cd "$REPO_ROOT" || exit 2
fi
if [ "${ROS_DOMAIN_ID:-}" != "30" ]; then
  echo "提醒：這個終端機的 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-（未設）}，下面的視窗一律設成 30"
fi
export ROS_DOMAIN_ID=30
if [ "$DRY" = "1" ]; then
  echo "+ iw dev $WIFI_IF get power_save（是 on 就印出：sudo iw dev $WIFI_IF set power_save off，不會自己執行）"
  echo "+ tools/robot/preflight.sh（FAIL 就停在這裡）"
else
  ps="$(iw dev "$WIFI_IF" get power_save 2>&1)"
  echo "WiFi 省電：$ps"
  case "$ps" in
    *on*) echo "請自己執行：sudo iw dev $WIFI_IF set power_save off"; ;;
  esac
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
  if ! "$HERE/preflight.sh"; then
    echo "preflight 有 FAIL，先處理完再重跑這個腳本" >&2
    exit 1
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session $SESSION 已經存在，先用 session_stop.sh 收掉，或用 FIELD_TMUX 換名字" >&2
    exit 1
  fi
fi
run "tmux new-session -d -s $SESSION -n ops -c '$REPO_ROOT'"
run "tmux send-keys -t $SESSION:0 '$ROS_ENV' Enter"
run "tmux new-window -t $SESSION:1 -n status"
run "tmux send-keys -t $SESSION:1 '$ROS_ENV; ros2 topic echo /cmd_vel_guard/status' Enter"
run "tmux new-window -t $SESSION:2 -n bag"
run "tmux send-keys -t $SESSION:2 '$ROS_ENV; ros2 bag record -o $BAG_DIR $TOPICS' Enter"
run "tmux new-window -t $SESSION:3 -n tegra"
run "tmux send-keys -t $SESSION:3 'tegrastats --interval 1000 --logfile $TEGRA_LOG' Enter"
if [ "$DRY" != "1" ]; then
  mkdir -p "$B0_REC/analysis"
  printf 'BAG_DIR=%s\nTEGRA_LOG=%s\nSESSION=%s\nSTARTED=%s\n' "$BAG_DIR" "$TEGRA_LOG" "$SESSION" "$TS" > "$B0_REC/analysis/.field_session"
fi
echo
echo "下一步：tmux attach -t $SESSION，在視窗 0 執行"
echo "  tools/robot/run_profile.sh demo_avoid6_slow"
echo "視窗 1 的 nearest_front_m 要等於箱子到車體前緣的距離（用捲尺對）。"
