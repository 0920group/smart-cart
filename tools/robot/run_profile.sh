#!/usr/bin/env bash
# 用設定檔啟動一場實車跟隨（在 AGX 的 tmux 視窗 0 由人執行）。結束後自動跑摘要並存檔。
#   tools/robot/run_profile.sh [--dry-run] <設定檔名> [其他 run_follow_car.sh 參數]
#   例：tools/robot/run_profile.sh demo_avoid6_slow
# --dry-run：只印出會執行的指令，不啟動。
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
B0_REC="${B0_REC:-/home/user01/project/b0_recordings}"
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
NAME="${1:-}"
if [ -z "$NAME" ]; then
  echo "用法：$0 [--dry-run] <設定檔名>；可用：$(cd "$HERE/profiles" && ls ./*.env | sed 's#^\./##; s/\.env$//' | tr '\n' ' ')" >&2
  exit 2
fi
shift
PROFILE="$HERE/profiles/$NAME.env"
if [ ! -f "$PROFILE" ]; then
  echo "錯誤：找不到設定檔 $PROFILE" >&2
  exit 2
fi
# 啟動時的環境變數 FOLLOW_WEB_BIND 優先於設定檔（例如實車整合測試要多綁 followtest 網路閘道）
ENV_WEB_BIND_SET="${FOLLOW_WEB_BIND+1}"
ENV_WEB_BIND="${FOLLOW_WEB_BIND-}"
# shellcheck disable=SC1090
source "$PROFILE"
if [ -n "$ENV_WEB_BIND_SET" ] && [ "${FOLLOW_WEB_BIND-}" != "$ENV_WEB_BIND" ]; then
  echo "FOLLOW_WEB_BIND 由環境變數覆寫：$ENV_WEB_BIND（設定檔是 ${FOLLOW_WEB_BIND-}）"
  export FOLLOW_WEB_BIND="$ENV_WEB_BIND"
fi
echo "設定檔：$NAME"
sed -n '/^#/p' "$PROFILE"
echo "環境變數：$(sed -n 's/^export //p' "$PROFILE" | tr '\n' ' ')"
# 設定檔設 WEB_LINK_NET_CHECK=1 時（demo_direct_web），啟動前做一次 web link 網路預檢：只印結果，不阻擋啟動
if [ "${WEB_LINK_NET_CHECK:-0}" = "1" ]; then
  FOLLOW_WEB_BIND="${FOLLOW_WEB_BIND-}" "$HERE/check_web_link_net.sh" || echo "（網路預檢未通過：網頁可能看不到這場跟隨，跟隨本身照常啟動）"
fi
# 原始串流錄影（raw.db3，約 4.2 GB/分鐘）預設關閉；展示設定檔啟動時帶 RECORD_RAW=1 才加 --record-bag
# （環境變數優先於設定檔，同 FOLLOW_WEB_BIND）。其他設定檔不看 RECORD_RAW，行為不變。
RAW_PROFILES=" demo_avoid6_slow "
RAW_MAX_S=360
RAW_ARGS=()
case " $PROFILE_ARGS $* " in
  *" --record-bag "*) RAW_STATE="開（設定檔或命令列已指定 --record-bag）" ;;
  *)
    if [ "${RECORD_RAW:-0}" = "1" ] && [[ "$RAW_PROFILES" != *" $NAME "* ]]; then
      RAW_STATE="關（RECORD_RAW 只對${RAW_PROFILES}有效；這個設定檔要錄請在指令後面加 --record-bag --record-bag-max-s $RAW_MAX_S）"
    elif [ "${RECORD_RAW:-0}" = "1" ]; then
      RAW_ARGS=(--record-bag --record-bag-max-s "$RAW_MAX_S")
      RAW_STATE="開（$B0_REC/car_<時間戳>/raw.db3，最多 ${RAW_MAX_S} s）"
    elif [[ "$RAW_PROFILES" == *" $NAME "* ]]; then
      RAW_STATE="關（只存 camera.mp4；要高畫質疊圖請加 RECORD_RAW=1）"
    else
      RAW_STATE="關"
    fi ;;
esac
echo "錄原始串流：$RAW_STATE"
# shellcheck disable=SC2086
CMD=("$HERE/run_follow_car.sh" $PROFILE_ARGS "${RAW_ARGS[@]}" "$@")
echo "將執行：${CMD[*]}"
if [ "$DRY" = "1" ]; then
  echo "將執行：python3 tools/analysis/car_run_summary.py <最新的 car_* 資料夾> > <資料夾>/summary.txt"
  exit 0
fi
before="$(ls -d "$B0_REC"/car_* 2>/dev/null | sort | tail -1)"
"${CMD[@]}"
rc=$?
latest="$(ls -d "$B0_REC"/car_* 2>/dev/null | sort | tail -1)"
if [ -z "$latest" ] || [ "$latest" = "$before" ]; then
  echo "錯誤：這場沒有產生新的資料夾（runner 結束碼 $rc）" >&2
  exit 3
fi
cd "$REPO_ROOT" || exit 3
python3 tools/analysis/car_run_summary.py "$latest" > "$latest/summary.txt" 2>&1
echo "摘要（完整內容在 $latest/summary.txt）："
sed -n '/^總結/p; /^隱藏問題/,$p' "$latest/summary.txt"
echo "這場資料夾：$latest（runner 結束碼 $rc）"
exit "$rc"
