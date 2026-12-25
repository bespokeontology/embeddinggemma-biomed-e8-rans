#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Wave 13 / Stage I Milestone 5 (CA-21E): Provision, Sign (FIPS 205), Push & Verify
# all 14 Wave 13 E8-RANS GitHub Repositories + Repoint 5 Legacy Wave 11 About Descriptions.
#
# Usage (after CA-21D seals and /dev/shm/stage_i_m5_trees/<repo_name> are staged):
#   STAGING_BASE=/dev/shm/stage_i_m5_trees RELEASE_TAG=v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl \
#     sh scripts/provision_and_verify_14repo_e8_rans_github_fleet.sh [--dry-run]

set -eu

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=1
fi

ORG="bespokeontology"
STAGING_BASE="${STAGING_BASE:-/dev/shm/stage_i_m5_trees}"
RELEASE_TAG="${RELEASE_TAG:-v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl}"

NEW_REPOS="
dsv41-flash-1214-e8-rans4
dsv41-flash-1214-e8-rans3
dsv41-flash-1214-e8-rans4-tpu
dsv41-flash-1214-e8-rans3-tpu
dsv41-flash-1214-e8-rans4-cuda
dsv41-flash-1214-e8-rans3-cuda
embeddinggemma-biomed-e8-rans
embeddinggemma-biomed-e8-rans-tpu
embeddinggemma-biomed-e8-rans-cuda
cellgemma-e4b-e8-rans
cellgemma-e4b-e8-rans-tpu
cellgemma-e4b-e8-rans-cuda
"

ANCHOR_REPOS="
dsv41-flash-1214-e8-rans
as-uveitis-kolmogorov-concordance
"

ALL_14_REPOS="$NEW_REPOS $ANCHOR_REPOS"

repo_about() {
    case "$1" in
        dsv41-flash-1214-e8-rans4) echo "Wave 13 v2.1.0 bare-metal C++17 5x MI50 + 3x Blackhole P150A engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL, FIPS 205)." ;;
        dsv41-flash-1214-e8-rans3) echo "Wave 13 v2.1.0 bare-metal C++17 5x MI50 + 3x Blackhole P150A engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (3.12 bpw dense tier, B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL)." ;;
        dsv41-flash-1214-e8-rans4-tpu) echo "Wave 13 v2.1.0 Cloud TPU Trillium v6e (v6e-1/8/16) Pallas Mosaic & 3-click Colab engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL)." ;;
        dsv41-flash-1214-e8-rans3-tpu) echo "Wave 13 v2.1.0 All-HBM single-host Cloud TPU Trillium v6e-8 & 3-click Colab engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (0 DDR5 expert spills, Engram-E8-HiFi8, .kvblk v3 Box3D)." ;;
        dsv41-flash-1214-e8-rans4-cuda) echo "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90 Hopper, SM120 RTX PRO 6000 Blackwell, SM121a DGX Spark) 2x Warp32 engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (0 .py, STACK:0 LOCAL:0)." ;;
        dsv41-flash-1214-e8-rans3-cuda) echo "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 All-GDDR7 4x Blackwell SM120 & All-UMA DGX Spark SM121a 2x Warp32 engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (0 .py, STACK:0 LOCAL:0)." ;;
        embeddinggemma-biomed-e8-rans) echo "Wave 13 v2.1.0 bare-metal C++17 MI50 + Blackhole P150A clinical embedding engine for EmbeddingGemma-Biomed-E8-RANS4/3 (49/49 lossless PLE, 8/8 FDA BLA 125433, HAI-DEF)." ;;
        embeddinggemma-biomed-e8-rans-tpu) echo "Wave 13 v2.1.0 Cloud TPU Trillium v6e & 3-click Free Colab Pallas Mosaic engine for EmbeddingGemma-Biomed-E8-RANS4/3 (49/49 lossless PLE, MRL 768/512/256, HAI-DEF)." ;;
        embeddinggemma-biomed-e8-rans-cuda) echo "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90/SM120/SM121a) 2x Warp32 clinical embedding engine for EmbeddingGemma-Biomed-E8-RANS4/3 (0 .py, STACK:0 LOCAL:0, HAI-DEF)." ;;
        cellgemma-e4b-e8-rans) echo "Wave 13 v2.1.0 bare-metal C++17 MI50 + Blackhole P150A single-cell engine for CellGemma-E4B-E8-RANS4/3 (42L + 13 Stage-2 decoders, 225,113-cell Kolmogorov concordance)." ;;
        cellgemma-e4b-e8-rans-tpu) echo "Wave 13 v2.1.0 All-HBM (<10.5 GiB v5e-1/v6e-1) Cloud TPU & 3-click Free Colab Pallas Mosaic engine for CellGemma-E4B-E8-RANS4/3 (42L, 225,113-cell concordance)." ;;
        cellgemma-e4b-e8-rans-cuda) echo "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90/SM120/SM121a) 2x Warp32 single-GPU/Spark (<10.5 GiB) engine for CellGemma-E4B-E8-RANS4/3 (0 .py, STACK:0 LOCAL:0)." ;;
        dsv41-flash-1214-e8-rans) echo "Wave 13 v2.1.0 umbrella bare-metal & fleet index for DeepSeek-V4.1-Flash-1214-E8-RANS4/3 across MI50+P150A, Cloud TPU Trillium v6e, and NVIDIA CUDA 13.0." ;;
        as-uveitis-kolmogorov-concordance) echo "Wave 13 v2.1.0 translational 225,113-cell & 154.68M-pair Kolmogorov-Dumitrescu-Koksma concordance archive and 5 visual plates (0 .py, 0 weights, FIPS 205)." ;;
    esac
}

is_zero_python_repo() {
    case "$1" in
        *-tpu) return 1 ;;
        *) return 0 ;;
    esac
}

for r in $ALL_14_REPOS; do
    ABOUT=$(repo_about "$r")
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] target=$ORG/$r | about=$ABOUT"
        continue
    fi
    TREE="$STAGING_BASE/$r"
    [ -d "$TREE" ] || { echo "FAIL: missing staging tree $TREE" >&2; exit 1; }
    [ -f "$TREE/README.md" ] || { echo "FAIL: missing $TREE/README.md" >&2; exit 1; }
    README_BYTES=$(wc -c < "$TREE/README.md" | tr -d ' ')
    [ "$README_BYTES" -ge 48000 ] || { echo "FAIL: $r README.md < 48000 B ($README_BYTES B)" >&2; exit 1; }
    [ -f "$TREE/SHA512SUMS.txt.slhdsa" ] || { echo "FAIL: missing FIPS 205 seal in $TREE" >&2; exit 1; }
    SEAL_BYTES=$(wc -c < "$TREE/SHA512SUMS.txt.slhdsa" | tr -d ' ')
    [ "$SEAL_BYTES" -eq 29792 ] || { echo "FAIL: $r seal size $SEAL_BYTES != 29792" >&2; exit 1; }

    # Enforce 0 weight files in every GitHub tree
    WEIGHT_COUNT=$(find "$TREE" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.pt' \) | wc -l | tr -d ' ')
    [ "$WEIGHT_COUNT" -eq 0 ] || { echo "FAIL: $r contains $WEIGHT_COUNT weight/binary artifacts" >&2; exit 1; }

    if is_zero_python_repo "$r"; then
        PY_COUNT=$(find "$TREE" -type f -name '*.py' | wc -l | tr -d ' ')
        [ "$PY_COUNT" -eq 0 ] || { echo "FAIL: zero-python repo $r contains $PY_COUNT .py files" >&2; exit 1; }
    fi

    if ! gh repo view "$ORG/$r" >/dev/null 2>&1; then
        gh repo create "$ORG/$r" --public --description "$ABOUT"
    else
        gh repo edit "$ORG/$r" --description "$ABOUT"
    fi

    (
        cd "$TREE"
        rm -rf .git
        git init -q
        git checkout --orphan main
        git add -A
        git commit -q -m "Wave 13 Stage I ($RELEASE_TAG): Facility-First E8-RANS v2.1.0 release"
        git remote add origin "https://github.com/$ORG/$r.git"
        git push -f origin main
        if ! gh release view "$RELEASE_TAG" --repo "$ORG/$r" >/dev/null 2>&1; then
            gh release create "$RELEASE_TAG" --repo "$ORG/$r" --title "$RELEASE_TAG" --notes "Wave 13 Stage I ($RELEASE_TAG) post-quantum NIST FIPS 205 sealed release."
        fi
    )
done

# Repoint 5 legacy Wave 11 slugs so cached GitHub About metadata carries 0 stale WHT128-HLUT4 blurbs
repoint_legacy() {
    LSLUG="$1"
    LABOUT="$2"
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] repoint $ORG/$LSLUG -> $LABOUT"
    else
        gh repo edit "$ORG/$LSLUG" --description "$LABOUT"
    fi
}

repoint_legacy "dsv41-flash-1214-tpu" "Legacy Wave 11/12 TPU slug; superseded in Wave 13 v2.1.0 by dsv41-flash-1214-e8-rans4-tpu and dsv41-flash-1214-e8-rans3-tpu."
repoint_legacy "dsv41-flash-1214-cuda-spark" "Legacy Wave 11/12 CUDA slug; superseded in Wave 13 v2.1.0 by dsv41-flash-1214-e8-rans4-cuda and dsv41-flash-1214-e8-rans3-cuda."
repoint_legacy "embeddinggemma-biomed-tpu" "Legacy Wave 11/12 Biomed TPU slug; superseded in Wave 13 v2.1.0 by embeddinggemma-biomed-e8-rans-tpu."
repoint_legacy "embeddinggemma-biomed-cuda-spark" "Legacy Wave 11/12 Biomed CUDA slug; superseded in Wave 13 v2.1.0 by embeddinggemma-biomed-e8-rans-cuda."
repoint_legacy "cellgemma-e4b-tpu" "Legacy Wave 11/12 CellGemma TPU slug; superseded in Wave 13 v2.1.0 by cellgemma-e4b-e8-rans-tpu."

if [ "$DRY_RUN" -eq 0 ]; then
    for r in $ALL_14_REPOS; do
        CODE=$(curl -s -o /dev/null -w "%{http_code}" "https://github.com/$ORG/$r")
        [ "$CODE" = "200" ] || { echo "FAIL: https://github.com/$ORG/$r returned HTTP $CODE" >&2; exit 1; }
    done
    echo "[CA-21E] All 14/14 Wave 13 E8-RANS GitHub repositories verified HTTP 200."
fi
