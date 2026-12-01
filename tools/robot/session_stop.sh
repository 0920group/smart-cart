#!/usr/bin/env bash
# 收工：在 AGX 由人執行。用 SIGINT 停 bag 與 tegrastats、確認 metadata.yaml、抓樹莓派的守門紀錄、列出今天場次、提醒關機順序。
#   RPI_HOST=ubuntu@<樹莓派 IP> tools/robot/session_stop.sh [--dry-run]
# 沒給 RPI_HOST 就跳過抓守門紀錄並提醒。--dry-run 只印出會執行的指令。
set -o pipefail
B0_REC="${B0_REC:-/home/user01/project/b0_recordings}"
STATE="$B0_REC/analysis/.field_session"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
BAG_DIR="" TEGRA_LOG="" SESSION="${FIELD_TMUX:-field}" STARTED=""
if [ -f "$STATE" ]; then
  # shellcheck disable=SC1090
  source "$STATE"
fi
BAG_DIR="${BAG_DIR:-<session_start.sh 建立的 bag 資料夾>}"
DAY="$(date +%Y%m%d)"
ONSITE="$B0_REC/analysis/onsite_$DAY"
run() {
  echo "+ $*"
  [ "$DRY" = "1" ] || eval "$@"
}
run "tmux send-keys -t $SESSION:2 C-c"
run "tmux send-keys -t $SESSION:3 C-c"
run "tegrastats --stop"
if [ "$DRY" = "1" ]; then
  echo "+ 最多等 20 秒，確認 $BAG_DIR/metadata.yaml 產生"
else
  for _ in $(seq 1 20); do
    [ -f "$BAG_DIR/metadata.yaml" ] && break
    sleep 1
  done
  if [ -f "$BAG_DIR/metadata.yaml" ]; then
    echo "OK：$BAG_DIR/metadata.yaml"
  else
    echo "錯誤：沒有 $BAG_DIR/metadata.yaml，bag 可能沒有正常結束。不要刪，之後可用 breadcrumb_run_review.py bag 解析" >&2
  fi
fi
if [ -n "${RPI_HOST:-}" ]; then
  run "mkdir -p '$ONSITE'"
  run "scp '$RPI_HOST:~/guard_*.log' '$ONSITE/'"
else
  echo "沒給 RPI_HOST：守門紀錄沒抓。要抓請 RPI_HOST=ubuntu@<樹莓派 IP> 再跑一次，或手動 scp ~/guard_*.log"
fi
echo
echo "今天的場次："
for d in "$B0_REC"/car_"$DAY"_*; do
  [ -d "$d" ] || continue
  miss=""
  for f in per_frame.csv cmd_log.csv meta.json camera.mp4 summary.txt; do
    [ -f "$d/$f" ] || miss="$miss $f"
  done
  if [ -z "$miss" ]; then echo "  OK    $(basename "$d")"; else echo "  缺檔  $(basename "$d")：$miss"; fi
done
echo
echo "關機順序：1. 先停 run_profile（視窗 0 按 Ctrl+C）→ 2. 樹莓派 Ctrl+C 停 rpi_start_guard.sh 與 bringup → 3. 樹莓派 sudo shutdown now，等燈滅再斷電"
echo "→ 4. AGX 最後才關：sudo shutdown now。斷電前先確認資料寫完（per_frame.csv 有內容）。"
[ "$DRY" = "1" ] || run "tmux kill-session -t $SESSION"
[ "$DRY" = "1" ] && echo "+ tmux kill-session -t $SESSION"
exit 0
