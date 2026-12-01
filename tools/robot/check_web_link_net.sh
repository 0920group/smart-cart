#!/usr/bin/env bash
# web link 網路預檢（唯讀）：比對 docker compose 網路的閘道和即將使用的 FOLLOW_WEB_BIND。
#   tools/robot/check_web_link_net.sh                       # 檢查目前環境變數 FOLLOW_WEB_BIND
#   FOLLOW_WEB_BIND=127.0.0.1,172.18.0.1,172.19.0.1 tools/robot/check_web_link_net.sh
# 只執行 docker network inspect／ls，不建立、不修改任何東西。
# 結束碼：0＝PASS 或 WARN（docker 無法存取、正式網路不存在），1＝FAIL（正式網路閘道不在 FOLLOW_WEB_BIND 內）。
# 環境變數：
#   FOLLOW_WEB_BIND      要比對的綁定位址（逗號分隔；未設時用預設 127.0.0.1,172.18.0.1）
#   WEB_NET_PROD         正式 compose 網路名稱（預設 graduation-project_default；不存在時改找 compose 專案 graduation-project 的網路）
#   WEB_NET_TEST         followtest 網路名稱（預設 followtest_default）
#   DOCKER               docker 指令（測試用）
set -o pipefail
BIND="${FOLLOW_WEB_BIND:-127.0.0.1,172.18.0.1}"
PROD_NET="${WEB_NET_PROD:-graduation-project_default}"
TEST_NET="${WEB_NET_TEST:-followtest_default}"
DOCKER="${DOCKER:-docker}"
PORT="${FOLLOW_WEB_PORT:-8765}"

echo "web link 網路預檢：FOLLOW_WEB_BIND=$BIND（埠 $PORT）"

in_bind() {   # $1 位址 是否在 BIND 內
  local a
  IFS=',' read -r -a _arr <<< "$BIND"
  for a in "${_arr[@]}"; do
    a="${a//[[:space:]]/}"
    [ "$a" = "$1" ] && return 0
  done
  return 1
}

gateway_of() {   # 印出網路的 IPv4 閘道；網路不存在時回 1
  "$DOCKER" network inspect "$1" --format '{{range .IPAM.Config}}{{.Gateway}} {{end}}' 2>/dev/null \
    | tr ' ' '\n' | command grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | head -1
}

if ! command -v "$DOCKER" > /dev/null 2>&1 || ! "$DOCKER" network ls --format '{{.Name}}' > /dev/null 2>&1; then
  echo "[WARN] 無法存取 docker（沒有權限或 daemon 沒在跑），略過網路檢查；跟隨照常啟動"
  exit 0
fi

if ! "$DOCKER" network inspect "$PROD_NET" > /dev/null 2>&1; then
  alt="$("$DOCKER" network ls --filter label=com.docker.compose.project=graduation-project --format '{{.Name}}' 2>/dev/null | head -1)"
  [ -n "$alt" ] && PROD_NET="$alt"
fi
PROD_GW=""
TEST_GW=""
if "$DOCKER" network inspect "$PROD_NET" > /dev/null 2>&1; then PROD_GW="$(gateway_of "$PROD_NET")"; fi
if "$DOCKER" network inspect "$TEST_NET" > /dev/null 2>&1; then TEST_GW="$(gateway_of "$TEST_NET")"; fi

suggest="127.0.0.1"
[ -n "$PROD_GW" ] && suggest="$suggest,$PROD_GW"
[ -n "$TEST_GW" ] && suggest="$suggest,$TEST_GW"

rc=0
if [ -z "$PROD_GW" ]; then
  echo "[WARN] 找不到正式網路 $PROD_NET 或它的閘道（正式網頁沒有在跑？），正式網頁目前連不到跟隨端"
elif in_bind "$PROD_GW"; then
  echo "[PASS] 正式網頁可連線：$PROD_NET 閘道 $PROD_GW 在 FOLLOW_WEB_BIND 內（網頁用 FOLLOW_URL=http://$PROD_GW:$PORT）"
else
  echo "[FAIL] 正式網路閘道已變成 $PROD_GW，請以 FOLLOW_WEB_BIND=$suggest 啟動（網頁的 FOLLOW_URL 也要改成 http://$PROD_GW:$PORT）"
  rc=1
fi

if [ -z "$TEST_GW" ]; then
  echo "[INFO] 沒有 followtest 網路 $TEST_NET（8091 測試網頁沒在跑），不影響正式網頁"
elif in_bind "$TEST_GW"; then
  echo "[PASS] followtest 測試網頁（8091）可連線：$TEST_NET 閘道 $TEST_GW 在 FOLLOW_WEB_BIND 內（需先執行 followtest_mode.sh real）"
else
  echo "[INFO] followtest 網路閘道是 $TEST_GW，不在 FOLLOW_WEB_BIND 內：8091 測試網頁連不到真車。要做實車整合測試請以 FOLLOW_WEB_BIND=$suggest 啟動"
fi
exit "$rc"
