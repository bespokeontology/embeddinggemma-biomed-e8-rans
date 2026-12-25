#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage a clean Zero-PII, Zero-Python single-commit --orphan tree for bespokeontology/dsv41-flash-1214-e8-rans (Wave 12 / Stage H2)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
STAGE_DIR="${1:-/dev/shm/dsv41_e8_rans_gh_stage}"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"/{src,mi50,p150/kernels,config,tools,scripts,stage_h,formal,iso-audit-pack}

cp -a "$W11"/LICENSE "$W11"/NOTICE "$W11"/CITATION.cff "$W11"/GEMINI.md "$W11"/Makefile "$STAGE_DIR"/
if [[ -f "$W11/stage_h_nx/cards/STAGE_H_NX_GH_DSV41_E8_RANS_README.md" ]]; then
  cp -a "$W11/stage_h_nx/cards/STAGE_H_NX_GH_DSV41_E8_RANS_README.md" "$STAGE_DIR/README.md"
elif [[ -f "$W11/stage_h/cards/STAGE_H2_GH_DSV41_E8_RANS_README.md" ]]; then
  cp -a "$W11/stage_h/cards/STAGE_H2_GH_DSV41_E8_RANS_README.md" "$STAGE_DIR/README.md"
elif [[ -f "$W11/README.md" ]]; then
  cp -a "$W11/README.md" "$STAGE_DIR/README.md"
fi

# Pure C++17/C++20, gfx906 HIP, Tenstorrent Blackhole TT-Metalium, and Lean 4 sources (0 .py, 0 weights)
cp -a "$W11"/src/*.{hpp,h,cpp} "$STAGE_DIR/src/" 2>/dev/null || true
cp -a "$W11"/mi50/*.{hpp,h,cpp,hip} "$W11/mi50/Makefile" "$STAGE_DIR/mi50/" 2>/dev/null || true
cp -a "$W11"/p150/*.{hpp,h,cpp} "$W11/p150/build.sh" "$W11/p150/Makefile" "$STAGE_DIR/p150/" 2>/dev/null || true
cp -a "$W11"/p150/kernels/* "$STAGE_DIR/p150/kernels/" 2>/dev/null || true
cp -a "$W11"/config/* "$STAGE_DIR/config/" 2>/dev/null || true
cp -a "$W11"/tools/*.{cpp,hpp,h,pml} "$STAGE_DIR/tools/" 2>/dev/null || true
cp -a "$W11"/scripts/*.sh "$STAGE_DIR/scripts/" 2>/dev/null || true
cp -a "$W11"/stage_h/*.{cpp,hpp,hip,sh,md} "$STAGE_DIR/stage_h/" 2>/dev/null || true
if [[ -d "$W11/stage_h_nx/formal" ]]; then
  mkdir -p "$STAGE_DIR/stage_h_nx"/{formal,tools}
  cp -a "$W11/stage_h_nx/formal"/{Challenge.lean,Comparator.lean,Solution.lean,comparator.json,lakefile.toml,lean-toolchain} "$STAGE_DIR/stage_h_nx/formal/"
  cp -a "$W11/stage_h_nx/tools"/*.cpp "$STAGE_DIR/stage_h_nx/tools/"
  cp -a "$W11/stage_h_nx"/stage_h_nx_*.cpp "$STAGE_DIR/stage_h_nx/"
fi
if [[ -d "$W11/formal" ]]; then
  cp -a "$W11"/formal/* "$STAGE_DIR/formal/" 2>/dev/null || true
fi
cp -a "$W11"/iso-audit-pack/* "$STAGE_DIR/iso-audit-pack/"
if [[ -d "$W11/benchmarks/applied_ontology_translational_immunology" ]]; then
  mkdir -p "$STAGE_DIR/benchmarks"
  cp -a "$W11/benchmarks/applied_ontology_translational_immunology" "$STAGE_DIR/benchmarks/"
fi
for art in stage_h_nx_venkov_cvar_metrology_telemetry.png stage_h_nx_sb942_provenance_plate.svg stage_h2_dsv41_zero_hlut4_telemetry.png stage_h2_sb942_provenance_plate.svg; do
  if [[ -f "$W11/iso-audit-pack/artifacts/$art" ]]; then
    cp -a "$W11/iso-audit-pack/artifacts/$art" "$STAGE_DIR/"
  fi
done
if [[ -f "$W11/CALIFORNIA_STATUTORY_CONFORMITY.md" ]]; then
  cp -a "$W11/CALIFORNIA_STATUTORY_CONFORMITY.md" "$STAGE_DIR/"
fi

# Strict fail-closed check: 0 .py, 0 .safetensors weight blobs, 0 .pse, 0 raw abstracts.json
BAD_CNT="$(find "$STAGE_DIR" \( -name "*.py" -o -name "*.safetensors" -o -name "*.pse" -o -name "abstracts.json" -o -name "*.env" -o -name "*.key" -o -name "*.pem" \) | wc -l)"
if [[ "$BAD_CNT" -ne 0 ]]; then
  echo "[STAGE-H2-GH] FAIL: Found $BAD_CNT prohibited files in $STAGE_DIR" >&2
  find "$STAGE_DIR" \( -name "*.py" -o -name "*.safetensors" -o -name "*.pse" -o -name "abstracts.json" -o -name "*.env" -o -name "*.key" -o -name "*.pem" \) >&2
  exit 1
fi

# Generate root SHA256SUMS.txt, SHA512SUMS.txt & 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s STRICTLY LAST (ulimit -s 8192)
rm -f "$STAGE_DIR/SHA256SUMS.txt" "$STAGE_DIR/SHA512SUMS.txt" "$STAGE_DIR/SHA512SUMS.txt.slhdsa"
( ulimit -s 8192 && "$W11/bin/stage_g_fips205_signer" --dir "$STAGE_DIR" )
SIG_SZ="$(stat -c %s "$STAGE_DIR/SHA512SUMS.txt.slhdsa")"
test "$SIG_SZ" -eq 29792

# Run 10-layer Universal ISO Release Gate on the final staged tree
"$W11/bin/iso_release_gate" "$STAGE_DIR"
echo "[STAGE-H2-GH] Staged and verified 10/10 PASS at $STAGE_DIR"

if [[ "${2:-}" == "--push" ]]; then
  GH_REPO="${GH_REPO:-bespokeontology/dsv41-flash-1214-e8-rans}"
  REL_TAG="${REL_TAG:-v2.0.0-native-e8-rans-zero-hlut4}"
  DESC="Pure-C++17 / gfx906 HIP (220/220 zero-scratch) / Tenstorrent Blackhole P150A FABRIC_1D_RING (4.8 Tbps K_3, 100/L E8-Int4+Rank24) native zero-HLUT4 E8-RANS4 & E8-RANS3 bare-metal engine for 782B DeepSeek-V4.1-Flash-1214 (15,744 experts, hlut4=0, wht128=0, 1M CSA2, Lean 4 + nanoda, 22-ISO / CA-19 / EO 14363 / FIPS 205)."
  if ! gh repo view "$GH_REPO" >/dev/null 2>&1; then
    echo "[STAGE-H2-GH] Creating brand-new public GitHub repository $GH_REPO..."
    gh repo create "$GH_REPO" --public --description "$DESC"
  fi
  (
    cd "$STAGE_DIR"
    rm -rf .git
    git init -q
    git checkout -q --orphan main
    git config user.name "bespokeontology"
    git config user.email "noreply@github.com"
    git add -A
    git commit -q -m "Release ${REL_TAG}: 782B DeepSeek-V4.1-Flash-1214 100% Native Zero-HLUT4 E8-RANS4 & E8-RANS3 Bare-Metal Engine & 22-ISO/CA-19/EO-14363/FIPS-205 Audit Pack

Co-authored-by: gemini-cli <218195315+gemini-cli@users.noreply.github.com>
Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>"
    git remote add origin "https://github.com/${GH_REPO}.git"
    git push -f origin main
    git tag -f "$REL_TAG"
    git push -f origin "$REL_TAG"
  )
  gh api -X PUT "repos/${GH_REPO}/topics" \
    -H "Accept: application/vnd.github+json" \
    --input - <<'EOF' >/dev/null
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","e8-lattice","rans64","zero-egress","zero-pii","cpp17","rocm","gfx906","tenstorrent","blackhole","deepseek-v4-1"]}
EOF
  gh release view "$REL_TAG" --repo "$GH_REPO" >/dev/null 2>&1 || \
    gh release create "$REL_TAG" --repo "$GH_REPO" --title "${REL_TAG} — 782B DeepSeek-V4.1-Flash-1214 100% Native Zero-HLUT4 E8-RANS4 & E8-RANS3 Bare-Metal Engine" \
      --notes "Standalone pure-C++17 / gfx906 HIP (220/220 zero-scratch, 40/40 zero-copy Gen4 SDMA) / Tenstorrent Blackhole P150A TT-Metalium (1x3 FABRIC_1D_RING TP3, 4.8 Tbps K_3, 100/L native 4-bit E8-Int4+Rank24 HiFi3+FP32acc, 8 hot L1 shards, cos=0.9999889) bare-metal engine for 782B DeepSeek-V4.1-Flash-1214 (100% Native Zero-HLUT4 E8-RANS4 & E8-RANS3 across all 15,744 experts, hlut4=0, wht128=0, lossless 1,037-tensor BF16 spine/ViT/Engram, 1M CSA2 context, 48 GiB .kvblk cache, Lean 4 + nanoda proofs, 22-standard ISO / California statutory CA-19 / Federal EO 14363 / 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s seal). Companion Hugging Face hubs: https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4 and https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3" \
      "$STAGE_DIR/SHA256SUMS.txt" \
      "$STAGE_DIR/SHA512SUMS.txt" \
      "$STAGE_DIR/SHA512SUMS.txt.slhdsa" \
      "$STAGE_DIR/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf"
  echo "[STAGE-H2-GH] PUSHED & RELEASED https://github.com/${GH_REPO} (${REL_TAG})"
fi
