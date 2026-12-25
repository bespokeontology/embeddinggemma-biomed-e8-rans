#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage a clean Zero-PII, Zero-Python single-commit --orphan tree for bespokeontology/dsv41-flash-1214-wht128-hlut4 (Track 1)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
STAGE_DIR="${1:-/dev/shm/dsv41_wave11_gh_stage}"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"/{src,mi50,p150/kernels,config,tools,scripts,iso-audit-pack}

cp -a "$W11"/LICENSE "$W11"/NOTICE "$W11"/CITATION.cff "$W11"/GEMINI.md "$W11"/Makefile "$STAGE_DIR"/
if [[ -f "$W11/README.md" ]]; then
  cp -a "$W11/README.md" "$STAGE_DIR/README.md"
fi

# Copy pure-C++17 / HIP / TT-Metalium source trees (strictly 0 .py files, 0 binary blobs, 0 untracked local env)
cp -a "$W11"/src/*.{hpp,h,cpp} "$STAGE_DIR/src/" 2>/dev/null || true
cp -a "$W11"/mi50/*.{hpp,h,cpp,hip} "$W11/mi50/Makefile" "$STAGE_DIR/mi50/" 2>/dev/null || true
cp -a "$W11"/p150/*.{hpp,h,cpp} "$W11/p150/build.sh" "$STAGE_DIR/p150/" 2>/dev/null || true
cp -a "$W11"/p150/kernels/* "$STAGE_DIR/p150/kernels/" 2>/dev/null || true
cp -a "$W11"/config/* "$STAGE_DIR/config/" 2>/dev/null || true
cp -a "$W11"/tools/*.{cpp,hpp,h,pml} "$STAGE_DIR/tools/" 2>/dev/null || true
cp -a "$W11"/scripts/*.sh "$STAGE_DIR/scripts/" 2>/dev/null || true
cp -a "$W11"/iso-audit-pack/* "$STAGE_DIR/iso-audit-pack/"
if [[ -d "$W11/benchmarks/applied_ontology_translational_immunology" ]]; then
  mkdir -p "$STAGE_DIR/benchmarks"
  cp -a "$W11/benchmarks/applied_ontology_translational_immunology" "$STAGE_DIR/benchmarks/"
fi

# Include clean 800x480 telemetry PNG if generated
if [[ -f "$W11/dsv41_1214_wave11_telemetry.png" ]]; then
  cp -a "$W11/dsv41_1214_wave11_telemetry.png" "$STAGE_DIR/"
fi

# Include clean root receipts if present
for rf in WAVE11_1M_E2E_RECEIPT.md; do
  if [[ -f "$W11/$rf" ]]; then cp -a "$W11/$rf" "$STAGE_DIR/"; fi
done

# Fail-closed check: 0 .py files, 0 .pse pickles, 0 raw abstracts.json
PY_CNT="$(find "$STAGE_DIR" -name "*.py" -o -name "*.pse" -o -name "abstracts.json" | wc -l)"
if [[ "$PY_CNT" -ne 0 ]]; then
  echo "[STAGE-TRACK1A] FAIL: Found $PY_CNT prohibited (.py/.pse/abstracts.json) files in staged tree" >&2
  exit 1
fi

# Generate root SHA256SUMS.txt covering 100% of staged files before running the 10-layer gate
(
  cd "$STAGE_DIR"
  find . -type f -not -name "SHA256SUMS.txt" | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt
)

# Run 10-layer Universal ISO Release Gate on the final staged tree
"$W11/bin/iso_release_gate" "$STAGE_DIR"
echo "[STAGE-TRACK1] Staged and verified 10/10 PASS at $STAGE_DIR"

if [[ "${2:-}" == "--push" ]]; then
  GH_REPO="${GH_REPO:-bespokeontology/dsv41-flash-1214-wht128-hlut4}"
  REL_TAG="${REL_TAG:-v1.3.0-wave11-tp3-ring-224g-kolmogorov-dumitrescu}"
  DESC="Pure-C++17 / gfx906 HIP / Tenstorrent Blackhole P150A FABRIC_1D_RING (4.8 Tbps K_3) Full-Gen4 SB-M5-P3-224G engine for DeepSeek-V4.1-Flash-1214 (100% WHT128-HLUT4, lossless spine/ViT/Engram, 1M CSA2, 9/9 Sub-ISA, 22-ISO / CA-17 / EO 14363)."
  if ! gh repo view "$GH_REPO" >/dev/null 2>&1; then
    echo "[STAGE-TRACK1] Creating brand-new public GitHub repository $GH_REPO..."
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
    git commit -q -m "Release ${REL_TAG}: DeepSeek-V4.1-Flash-1214 Wave 11 Stage E FABRIC_1D_RING (4.8 Tbps K_3) Full-Gen4 SB-M5-P3-224G Pure-C++17 Engine & 22-ISO/CA-17/EO-14363 Audit Pack

Co-authored-by: gemini-cli <218195315+gemini-cli@users.noreply.github.com>
Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>"
    git remote add origin "https://github.com/${GH_REPO}.git"
    git push -f origin main
    git tag -f "$REL_TAG"
    git push -f origin "$REL_TAG"
  )
  # Apply 20/20 GitHub topics
  gh api -X PUT "repos/${GH_REPO}/topics" \
    -H "Accept: application/vnd.github+json" \
    --input - <<'EOF' >/dev/null
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","backward-stability","zero-egress","zero-pii","cpp17","rocm","gfx906","tenstorrent","blackhole","wht128-hlut4","deepseek-v4-1"]}
EOF
  gh release view "$REL_TAG" --repo "$GH_REPO" >/dev/null 2>&1 || \
    gh release create "$REL_TAG" --repo "$GH_REPO" --title "${REL_TAG} — DeepSeek-V4.1-Flash-1214 Wave 11 Stage E FABRIC_1D_RING (4.8 Tbps K_3) SB-M5-P3-224G" \
      --notes "Standalone pure-C++17 / gfx906 HIP / Tenstorrent Blackhole P150A TT-Metalium (1x3 FABRIC_1D_RING TP3, 4.8 Tbps symmetric K_3, num_links=4, 0/12,200,960 bit-exact vs FABRIC_1D) engine for DeepSeek-V4.1-Flash-1214 (100% WHT128-HLUT4 across 15,744 experts, lossless spine/ViT/Engram, 1M CSA2 context, 9/9 Sub-ISA S1..S9, 8 MiB RLIMIT_STACK ASan/UBSan hardening, 22-standard ISO / 17/17 California statutory / Federal EO 14363 Genesis Mission conformity pack). Companion Hugging Face hub: https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4" \
      "$STAGE_DIR/SHA256SUMS.txt" \
      "$STAGE_DIR/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf" \
      "$STAGE_DIR/iso-audit-pack/STAGE_E_SUB_ISA_ISO_ENGINEERING_REPORT.md" \
      "$STAGE_DIR/iso-audit-pack/receipts/SHA512SUMS.txt" \
      "$STAGE_DIR/iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa" \
      "$STAGE_DIR/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-e-sanitized.zip"
  echo "[STAGE-TRACK1] PUSHED & RELEASED https://github.com/${GH_REPO} (${REL_TAG})"
fi
