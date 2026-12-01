#!/usr/bin/env bash
# 部署守門程式到樹莓派：在 AGX 由人執行。備份舊版、scp 新版、比對 sha256、產生 ~/rpi_start_guard.sh。
#   RPI_HOST=ubuntu@<樹莓派 IP> tools/robot/deploy_guard.sh [--dry-run]
# --dry-run：只印出會執行的指令與啟動腳本內容，不連線。
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RPI_HOST="${RPI_HOST:-}"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
if [ -z "$RPI_HOST" ]; then
  if [ "$DRY" = "1" ]; then
    RPI_HOST="ubuntu@<樹莓派 IP>"
  else
    echo "錯誤：要給 RPI_HOST，例如 RPI_HOST=ubuntu@<樹莓派 IP> $0" >&2
    exit 2
  fi
fi
# 車身附屬物遮罩：唯一一份在 self_mask.conf，規劃器（follow/swept_geom.py）讀同一檔
SELF_MASK=""
# shellcheck source=/dev/null
source "$HERE/self_mask.conf"
if ! [[ "$SELF_MASK" =~ ^[0-9.:@,-]*$ ]]; then
  echo "錯誤：self_mask.conf 的 SELF_MASK 只能有數字、. : @ , -：$SELF_MASK" >&2
  exit 2
fi
GUARD_SHA="$(sha256sum "$HERE/cmd_vel_guard.py" | cut -c1-12)"
MASK_SHA="$(sha256sum "$HERE/scan_mask_tool.py" | cut -c1-12)"
TS="$(date +%Y%m%d_%H%M%S)"
gen_start() {
cat <<'RPI' | sed "s/@SELF_MASK@/$SELF_MASK/"
#!/usr/bin/env bash
# 樹莓派上啟動守門程式。車體與光達尺寸是現場量好的。
#   ~/rpi_start_guard.sh new   開新功能（預設）：路徑預測、外圈 0.15 m、車側 0.15 m、低速直接停、車尾盲區記憶 5 s
#   ~/rpi_start_guard.sh old   不開新功能，行為和舊版相同
#   ~/rpi_start_guard.sh rotate  new 的全部功能，再加原地轉向防撞 --rotate-check（遇障礙尋人用）
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30
MODE="${1:-new}"
SELF_MASK='@SELF_MASK@'   # 由 deploy_guard.sh 從 AGX 的 tools/robot/self_mask.conf 填入
MASK=()
[ -n "$SELF_MASK" ] && MASK=(--scan-mask "$SELF_MASK")
BASE=(--obstacle-guard --footprint-front-m 0.09 --footprint-rear-m 0.275 --footprint-half-width-m 0.16
      --lidar-offset-x-m -0.025 --lidar-offset-y-m 0 --lidar-yaw-deg 0
      --log-file "$HOME/guard_$(date +%Y%m%d_%H%M%S).log" "${MASK[@]}")
NEW=(--swept-path --swept-margin-m 0.15 --side-margin-m 0.15 --side-stop-m 0.05 --stop-below-mps 0.01 --scan-memory-s 5)
case "$MODE" in
  new) exec python3 "$HOME/cmd_vel_guard.py" "${BASE[@]}" "${NEW[@]}" ;;
  old) exec python3 "$HOME/cmd_vel_guard.py" "${BASE[@]}" ;;
  rotate) exec python3 "$HOME/cmd_vel_guard.py" "${BASE[@]}" "${NEW[@]}" --rotate-check ;;
  *) echo "用法：$0 [new|old|rotate]" >&2; exit 2 ;;
esac
RPI
}
run() {
  echo "+ $*"
  [ "$DRY" = "1" ] || eval "$@"
}
echo "要部署：cmd_vel_guard.py $GUARD_SHA、scan_mask_tool.py $MASK_SHA；車身附屬物遮罩 SELF_MASK='$SELF_MASK'"
run "ssh $RPI_HOST 'cp ~/cmd_vel_guard.py ~/cmd_vel_guard.py.bak_$TS; cp ~/scan_mask_tool.py ~/scan_mask_tool.py.bak_$TS; true'"
run "scp '$HERE/cmd_vel_guard.py' '$HERE/scan_mask_tool.py' $RPI_HOST:~/"
if [ "$DRY" = "1" ]; then
  echo "+ 產生 ~/rpi_start_guard.sh，內容："
  gen_start | sed 's/^/    /'
  echo "+ ssh $RPI_HOST 'sha256sum ~/cmd_vel_guard.py ~/scan_mask_tool.py'（前 12 碼要是 $GUARD_SHA、$MASK_SHA）"
else
  gen_start | ssh "$RPI_HOST" 'cat > ~/rpi_start_guard.sh; chmod +x ~/rpi_start_guard.sh'
  got="$(ssh "$RPI_HOST" 'sha256sum ~/cmd_vel_guard.py' | cut -c1-12)"
  got2="$(ssh "$RPI_HOST" 'sha256sum ~/scan_mask_tool.py' | cut -c1-12)"
  if [ "$got" != "$GUARD_SHA" ] || [ "$got2" != "$MASK_SHA" ]; then
    echo "錯誤：sha256 不符：cmd_vel_guard.py $got（應為 $GUARD_SHA）、scan_mask_tool.py $got2（應為 $MASK_SHA）" >&2
    exit 1
  fi
  echo "OK：sha256 相符"
fi
echo "下一步：在樹莓派執行 ~/rpi_start_guard.sh new（要回舊行為用 old）"
