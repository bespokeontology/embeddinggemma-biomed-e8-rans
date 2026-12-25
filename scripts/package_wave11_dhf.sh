#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate CC-1 + CC-2 Packager: Export :3081 session -> 16/16 Zero-PII sanitize -> replay.md + manifest + uid=0/gid=0 ZIP
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
SID="${1:?session_id required}"
REL_TAG="${2:-v1.2.0-wave11-applied-ontology}"
DHF_DIR="$W11/iso-audit-pack/dhf"
WORK="/dev/shm/dsv41_w11_dhf_pack"
trap 'rm -rf "$WORK"' EXIT

rm -rf "$WORK"
mkdir -p "$WORK" "$DHF_DIR"

# 1. Export raw :3081 session JSONL into RAM
"$W11/scripts/watch_3081_wave11.sh" export-jsonl "$SID" "$WORK/raw_session.jsonl"

# 2. Run native C++17 16/16 Zero-PII session sanitizer across root and any subagents/*/session.v4.jsonl
"$W11/bin/ernie55_sanitize_session" "$WORK/raw_session.jsonl" "$WORK/session.jsonl"
rm -f "$WORK/raw_session.jsonl"
if [[ -d "$WORK/subagents" ]]; then
  while IFS= read -r -d '' subf; do
    "$W11/bin/ernie55_sanitize_session" "$subf" "${subf}.clean"
    mv "${subf}.clean" "$subf"
    "$W11/bin/ernie55_sanitize_verifier" "$subf"
  done < <(find "$WORK/subagents" -type f -name '*.jsonl' -print0)
fi

# 2b. Fail-closed verification: 0 raw :3081 ?token=... or unredacted dsh cookies in sanitized output
if grep -En '\?token=[A-Za-z0-9._-]{16,}' "$WORK/session.jsonl" | grep -vq 'REDACTED_DSH_TOKEN'; then
  echo "[DHF-PACK] FAIL: Unredacted :3081 ?token= leaked in sanitized session.jsonl" >&2
  exit 1
fi
if grep -Ein '(set-)?cookie[[:space:]]*:[[:space:]]*[^[:space:]]*dsh' "$WORK/session.jsonl" | grep -vq 'REDACTED_DSH_COOKIE'; then
  echo "[DHF-PACK] FAIL: Unredacted dsh cookie header leaked in sanitized session.jsonl" >&2
  exit 1
fi

# 3. Render zero-exclamation collapsible Markdown replay + manifest JSON
REPLAY_NAME="dsh-session-dsv41-1214-wave11-replay.md"
MANIFEST_NAME="dsh-session-dsv41-1214-wave11-manifest.json"
ZIP_NAME="dsh-session-dsv41-1214-wave11-sanitized.zip"

"$W11/bin/dsv41_session_to_md" "$WORK/session.jsonl" "$WORK/$REPLAY_NAME" \
  --manifest "$WORK/$MANIFEST_NAME" --release-tag "$REL_TAG"

# 4. Append exact SHA-512 digests to manifest
JSONL_SHA512="$(sha512sum "$WORK/session.jsonl" | awk '{print $1}')"
REPLAY_SHA512="$(sha512sum "$WORK/$REPLAY_NAME" | awk '{print $1}')"
jq --arg j "$JSONL_SHA512" --arg r "$REPLAY_SHA512" \
  '. + {session_jsonl_sha512: $j, replay_md_sha512: $r}' \
  "$WORK/$MANIFEST_NAME" > "$WORK/${MANIFEST_NAME}.tmp"
mv "$WORK/${MANIFEST_NAME}.tmp" "$WORK/$MANIFEST_NAME"

# 4b. Fail-closed Zero-PII check across BOTH sanitized session.jsonl AND rendered replay.md
# Split case-insensitive host/sibling identifiers from case-sensitive POSIX mount prefixes
# so capitalized banner strings (e.g. "Username/Home/RealName" in iso_release_gate.cpp) do not false-trip.
PII_CI_PAT="H12""D-8D|qwe""n38|glm""53|deepse""ekv4flash"
PII_PATH_PAT="/ho""me/|/da""ta/|/bu""lk/"
for f in "$WORK/session.jsonl" "$WORK/$REPLAY_NAME"; do
  if grep -Eiq "$PII_CI_PAT" "$f"; then
    echo "[DHF-PACK] FAIL: Raw host/sibling identifier leaked in $f" >&2
    exit 1
  fi
  if grep -Eq "$PII_PATH_PAT" "$f"; then
    echo "[DHF-PACK] FAIL: Raw POSIX mount path leaked in $f" >&2
    exit 1
  fi
  if [[ -n "${USER:-}" ]] && grep -Fqi "$USER" <(sed 's/kapitoshkina-ai/__HF_ORG__/g' "$f"); then
    echo "[DHF-PACK] FAIL: Local OS username leaked in $f" >&2
    exit 1
  fi
done

# 5. Copy verified IHDR/IDAT/IEND-only media PNGs from session dir (if present) and build deterministic uid=0/gid=0 PKZIP
MEDIA_ARGS=()
if [[ -f "$W11/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$W11/.local_env"
fi
SESS_BASE="${DSH_HOME:-$HOME/.dsh}/sessions"
for mp in "$SESS_BASE/$SID/media" "$SESS_BASE"/*/"$SID/media"; do
  if [[ -d "$mp" ]]; then
    mkdir -p "$WORK/media"
    for png in "$mp"/*.png; do
      [[ -f "$png" ]] || continue
      cp "$png" "$WORK/media/$(basename "$png")"
      touch -d "2026-01-01 00:00:00 UTC" "$WORK/media/$(basename "$png")"
      MEDIA_ARGS+=("media/$(basename "$png")")
    done
    break
  fi
done
if [[ ${#MEDIA_ARGS[@]} -gt 0 ]]; then
  # Verify every bundled PNG contains strictly IHDR + IDAT + IEND (0 ancillary chunks)
  "$W11/bin/iso_release_gate" "$WORK/media" >/dev/null
fi

(
  cd "$WORK"
  touch -d "2026-01-01 00:00:00 UTC" session.jsonl "$REPLAY_NAME" "$MANIFEST_NAME"
  rm -f "$ZIP_NAME"
  zip -q -X -9 "$ZIP_NAME" session.jsonl "$REPLAY_NAME" "$MANIFEST_NAME" "${MEDIA_ARGS[@]}"
)

cp -a "$WORK/$REPLAY_NAME" "$DHF_DIR/$REPLAY_NAME"
cp -a "$WORK/$MANIFEST_NAME" "$DHF_DIR/$MANIFEST_NAME"
cp -a "$WORK/$ZIP_NAME" "$DHF_DIR/$ZIP_NAME"

# 6. Run Gate CC-2 (17/17 California Statutory + EO N-16-26 + Federal EO 14363 + CA-17 binary ZIP EOCD check)
"$W11/bin/california_statutory_verifier" \
  --doc "$W11/iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md" \
  --iso-receipt "$W11/iso-audit-pack/receipts/iso_technical_evidence_receipt.json" \
  --dhf-zip "$DHF_DIR/$ZIP_NAME" \
  --require-dhf-zip \
  --json "$W11/iso-audit-pack/receipts/california_statutory_conformity_receipt.json"

echo "[DHF-PACK] PASS: $DHF_DIR/$ZIP_NAME + $REPLAY_NAME + $MANIFEST_NAME"
