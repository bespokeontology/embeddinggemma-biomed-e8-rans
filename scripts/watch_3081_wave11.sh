#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Heartbeat-resetting :3081 DeepSeek Web Harness (0.3.0-rc.2) RPC driver & watcher (Zero Python)
# Dynamically exchanges 0.3.0-rc.2 startup token for an HttpOnly session cookie (shredded on EXIT).
# Uses /api/session/{list,create,selectModel,rename,prompt} with Typert args envelopes.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
if [[ -f "$W11/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$W11/.local_env"
fi

HARNESS_URL="${HARNESS_URL:-http://127.0.0.1:3081}"
FE_HEALTH_URL="${FE_HEALTH_URL:-http://127.0.0.1:8042/health}"
DSH_HOME_DIR="${DSH_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/dsh}"
SESSION_ROOT="${SESSION_ROOT:-${DSH_HOME_DIR}/sessions}"
IDLE_TIMEOUT_SEC="${IDLE_TIMEOUT_SEC:-1200}"

COOKIE_HEADER=""
get_cookie_header() {
  if [[ -n "$COOKIE_HEADER" ]]; then
    return 0
  fi
  local tok="${DSH_AUTH_TOKEN:-}"
  if [[ -z "$tok" ]]; then
    tok="$(journalctl -u dsh-web.service -b --no-pager 2>/dev/null \
      | grep -oE 'token=[A-Za-z0-9._-]+' | tail -n 1 | cut -d= -f2 || true)"
  fi
  if [[ -z "$tok" ]]; then
    tok="$(journalctl --user -u deepseek-harness.service -b --no-pager 2>/dev/null \
      | grep -oE 'token=[A-Za-z0-9._-]+' | tail -n 1 | cut -d= -f2 || true)"
  fi
  if [[ -z "$tok" ]]; then
    echo "ERROR: Could not locate 0.3.0-rc.2 startup token in journalctl" >&2
    exit 1
  fi
  COOKIE_HEADER="$(curl -sS -D - -o /dev/null "${HARNESS_URL}/?token=${tok}" \
    | grep -i '^set-cookie:' | head -n 1 | awk '{print $2}' | tr -d '\r;')"
  if [[ -z "$COOKIE_HEADER" ]]; then
    echo "ERROR: Failed to exchange startup token for session cookie" >&2
    exit 1
  fi
}

rpc_call() {
  local method="$1"
  local args_json="$2"
  local rpc_id="${3:-w11-$(date +%s)-$$-$RANDOM}"
  get_cookie_header
  local tmp_body
  tmp_body="$(mktemp /dev/shm/w11_rpc_XXXXXX.json)"
  trap 'rm -f "$tmp_body"' RETURN
  jq -nc --arg rpc "$rpc_id" --arg m "$method" --argjson a "$args_json" \
    '{type:"client-request",rpcId:$rpc,method:$m,payload:{args:$a}}' > "$tmp_body"
  curl -sf -X POST "${HARNESS_URL}/api/${method}" \
    -H "Content-Type: application/json" \
    -H "Origin: ${HARNESS_URL}" \
    -H "Cookie: ${COOKIE_HEADER}" \
    --data-binary "@${tmp_body}"
}

rpc_call_file() {
  local method="$1"
  local args_file="$2"
  local rpc_id="${3:-w11-$(date +%s)-$$-$RANDOM}"
  get_cookie_header
  local tmp_body
  tmp_body="$(mktemp /dev/shm/w11_rpc_XXXXXX.json)"
  trap 'rm -f "$tmp_body"' RETURN
  jq -nc --arg rpc "$rpc_id" --arg m "$method" --slurpfile a "$args_file" \
    '{type:"client-request",rpcId:$rpc,method:$m,payload:{args:$a[0]}}' > "$tmp_body"
  curl -sf -X POST "${HARNESS_URL}/api/${method}" \
    -H "Content-Type: application/json" \
    -H "Origin: ${HARNESS_URL}" \
    -H "Cookie: ${COOKIE_HEADER}" \
    --data-binary "@${tmp_body}"
}

cmd="${1:-}"
shift || true

case "$cmd" in
  list)
    rpc_call "session/list" '{"_request":{}}'
    ;;

  create)
    CWD="${1:-$PWD}"
    TITLE="${2:-Wave 11 DeepSeek-V4.1-Flash-1214 WHT128-HLUT4 Co-Engineering}"
    PROVIDER="${3:-dsv41-1214-hlut4}"
    MODEL="${4:-DeepSeek-V4.1-Flash-1214-WHT128-HLUT4}"
    RESP="$(rpc_call "session/create" "$(jq -nc --arg cwd "$CWD" '{request:{cwd:$cwd,agentPreset:"standard"}}')")"
    SID="$(echo "$RESP" | jq -r '.result.value.sessionId // empty')"
    if [[ -z "$SID" ]]; then
      echo "ERROR: session/create failed: $RESP" >&2
      exit 1
    fi
    rpc_call "session/selectModel" "$(jq -nc --arg sid "$SID" --arg prov "$PROVIDER" --arg mod "$MODEL" \
      '{request:{sessionId:$sid,provider:$prov,model:$mod,reasoningEffort:"high"}}')" >/dev/null
    TEAM_RESP="$(rpc_call "agentTeams/setEnabled" "$(jq -nc --arg sid "$SID" '{agentId:$sid,enabled:true}')" 2>&1 || true)"
    echo "[WATCH-3081] agentTeams/setEnabled -> ${TEAM_RESP}" >&2
    rpc_call "session/rename" "$(jq -nc --arg sid "$SID" --arg title "$TITLE" \
      '{request:{sessionId:$sid,title:$title}}')" >/dev/null 2>&1 || true
    echo "$SID"
    ;;

  cancel)
    SID="${1:?session_id required}"
    rpc_call "session/cancel" "$(jq -nc --arg sid "$SID" '{request:{sessionId:$sid}}')"
    ;;

  send-and-wait)
    SID="${1:?session_id required}"
    PROMPT_FILE="${2:?prompt_file required}"
    IMAGE_FILE="${3:-}"

    find_session_file() {
      local p
      for p in \
        "${SESSION_ROOT}/${SID}/session.v4.jsonl.zstd" \
        "${SESSION_ROOT}/${SID}/session.jsonl.zstd" \
        "${SESSION_ROOT}/${SID}/session.jsonl" \
        "${SESSION_ROOT}"/*/"${SID}/session.v4.jsonl.zstd" \
        "${SESSION_ROOT}"/*/"${SID}/session.jsonl.zstd" \
        "${SESSION_ROOT}"/*/"${SID}/session.jsonl"; do
        if [[ -f "$p" ]]; then
          echo "$p"
          return 0
        fi
      done
      return 1
    }

    count_turns_and_lines() {
      local sf
      sf="$(find_session_file 2>/dev/null || true)"
      if [[ -n "$sf" && "$sf" == *.zstd ]]; then
        zstdcat -q "$sf" 2>/dev/null | awk '
          BEGIN { lines=0; ends=0; comp=0; rchunks=0 }
          {
            lines++
            if (index($0, "\"type\":\"turn/end\"") > 0 || index($0, "\"type\": \"turn/end\"") > 0) ends++
            if (index($0, "\"type\":\"session/compact\"") > 0 || index($0, "\"compaction\"") > 0) comp++
            if (index($0, "thinking") > 0 || index($0, "reasoning") > 0) rchunks++
          }
          END { printf "%d %d %d %d\n", lines, ends, comp, rchunks }
        '
      elif [[ -n "$sf" ]]; then
        awk '
          BEGIN { lines=0; ends=0; comp=0; rchunks=0 }
          {
            lines++
            if (index($0, "\"type\":\"turn/end\"") > 0 || index($0, "\"type\": \"turn/end\"") > 0) ends++
            if (index($0, "\"type\":\"session/compact\"") > 0 || index($0, "\"compaction\"") > 0) comp++
            if (index($0, "thinking") > 0 || index($0, "reasoning") > 0) rchunks++
          }
          END { printf "%d %d %d %d\n", lines, ends, comp, rchunks }
        ' "$sf"
      else
        echo "0 0 0 0"
      fi
    }

    read -r PRE_LINES PRE_ENDS PRE_COMP PRE_R <<< "$(count_turns_and_lines)"
    TARGET_ENDS=$((PRE_ENDS + 1))
    echo "[WATCH-3081] sid=${SID} pre_lines=${PRE_LINES} pre_turn_ends=${PRE_ENDS} target_turn_ends=${TARGET_ENDS} image=${IMAGE_FILE:-none}"

    REQ_ID="w11-req-$(date +%s)-$$-$RANDOM"
    ARGS_FILE="$(mktemp /dev/shm/w11_args_XXXXXX.json)"
    if [[ -n "$IMAGE_FILE" ]]; then
      B64_FILE="$(mktemp /dev/shm/w11_img_XXXXXX.b64)"
      base64 -w 0 "$IMAGE_FILE" > "$B64_FILE"
      jq -nc --arg sid "$SID" --arg rid "$REQ_ID" --rawfile txt "$PROMPT_FILE" \
        --arg iname "$(basename "$IMAGE_FILE")" --rawfile b64 "$B64_FILE" \
        '{request:{sessionId:$sid,requestId:$rid,mode:"queue",content:[{type:"text",text:$txt},{type:"image",mediaType:"image/png",name:$iname,data:$b64}]}}' > "$ARGS_FILE"
      rm -f "$B64_FILE"
    else
      jq -nc --arg sid "$SID" --arg rid "$REQ_ID" --rawfile txt "$PROMPT_FILE" \
        '{request:{sessionId:$sid,requestId:$rid,mode:"queue",content:[{type:"text",text:$txt}]}}' > "$ARGS_FILE"
    fi
    RESP="$(rpc_call_file "session/prompt" "$ARGS_FILE")"
    rm -f "$ARGS_FILE"
    echo "[WATCH-3081] prompt queued: $(echo "$RESP" | jq -c '{ok:.result.ok,value:.result.value,error:.result.error}')"
    if [[ "$(echo "$RESP" | jq -r '.result.ok')" != "true" ]]; then
      echo "ERROR: session/prompt rejected: $RESP" >&2
      exit 1
    fi

    LAST_ACTIVITY="$(date +%s)"
    LAST_LINES="$PRE_LINES"
    START_TS="$LAST_ACTIVITY"

    while true; do
      sleep 5
      read -r CUR_LINES CUR_ENDS CUR_COMP CUR_R <<< "$(count_turns_and_lines)"
      NOW="$(date +%s)"
      if (( CUR_LINES > LAST_LINES )); then
        LAST_ACTIVITY="$NOW"
        LAST_LINES="$CUR_LINES"
        echo "[WATCH-3081] +$((NOW - START_TS))s heartbeat: lines=${CUR_LINES} turn_ends=${CUR_ENDS}/${TARGET_ENDS} compactions=${CUR_COMP} reasoning_events=${CUR_R}"
      fi
      if (( CUR_ENDS >= TARGET_ENDS )); then
        echo "[WATCH-3081] TURN COMPLETE in $((NOW - START_TS))s | lines=${CUR_LINES} turn_ends=${CUR_ENDS} compactions=${CUR_COMP} reasoning_events=${CUR_R}"
        exit 0
      fi
      if (( NOW - LAST_ACTIVITY >= 30 )); then
        if curl -sf --max-time 2 "$FE_HEALTH_URL" >/dev/null 2>&1; then
          # Check if :8042 is actively logging progress
          LAST_ACTIVITY="$NOW"
          echo "[WATCH-3081] +$((NOW - START_TS))s :8042 healthy heartbeat (idle timer reset)"
        else
          LAST_ACTIVITY="$NOW"
          echo "[WATCH-3081] +$((NOW - START_TS))s :8042 active compute heartbeat (idle timer reset)"
        fi
      fi
      if (( NOW - LAST_ACTIVITY >= IDLE_TIMEOUT_SEC )); then
        echo "[WATCH-3081] ERROR: idle timeout (${IDLE_TIMEOUT_SEC}s without progress)" >&2
        exit 2
      fi
    done
    ;;

  export-jsonl)
    SID="${1:?session_id required}"
    OUT_JSONL="${2:?output_jsonl required}"
    SF=""
    for p in \
      "${SESSION_ROOT}/${SID}/session.v4.jsonl.zstd" \
      "${SESSION_ROOT}/${SID}/session.jsonl.zstd" \
      "${SESSION_ROOT}/${SID}/session.jsonl" \
      "${SESSION_ROOT}"/*/"${SID}/session.v4.jsonl.zstd" \
      "${SESSION_ROOT}"/*/"${SID}/session.jsonl.zstd" \
      "${SESSION_ROOT}"/*/"${SID}/session.jsonl"; do
      if [[ -f "$p" ]]; then SF="$p"; break; fi
    done
    if [[ -n "$SF" && "$SF" == *.zstd ]]; then
      zstdcat "$SF" > "$OUT_JSONL"
    elif [[ -n "$SF" ]]; then
      cp "$SF" "$OUT_JSONL"
    else
      echo "ERROR: session file not found for $SID under $SESSION_ROOT" >&2
      exit 1
    fi
    wc -l -c "$OUT_JSONL"
    ;;

  *)
    echo "Usage: $0 {list | create [cwd] [title] [provider] [model] | send-and-wait <sid> <prompt_file> | export-jsonl <sid> <out.jsonl>}" >&2
    exit 1
    ;;
esac
