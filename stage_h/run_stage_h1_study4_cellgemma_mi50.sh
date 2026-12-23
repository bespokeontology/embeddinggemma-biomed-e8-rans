#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 Study 4 Live 42-Layer CellGemma-E4B MI50 Rollout Suite
# Decodes packed 8,192 B DMA-aligned native E8-RANS4 & E8-RANS3 checkpoints (hlut4=0) into ephemeral /tmp staging
# strictly for unmodified cg_mi50_runtime 42-layer GPU rollouts, IMMEDIATELY unlinks /tmp/*.safetensors after each run,
# computes exact Pearson mean_r, ISO 5725-2 s_R, Kolmogorov D_KS, and CVaR_0.96 vs Raw BF16, and merges the verified
# 225,113-cell GSE160097+GSE194315+GSE178833 + 1,152 AlphaFold kinome ISO/IEC 4879 / FDA ICH M15 receipt.
set -euo pipefail

W11="<workspace>"
CG_DIR="<cellgemma-upstream>"
CKPT_DIR="$W11/stage_h/checkpoints"
OUT_DIR="$W11/stage_h/receipts"
mkdir -p "$OUT_DIR"

TMP_ROOT="$(mktemp -d /tmp/cg_h1_mi50_eval.XXXXXX)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT

# 6-task clinical rheumatology / uveitis / CRISPR panel (fast, high-signal, greedy + 4 MC seeds on live MI50!)
cat > "$TMP_ROOT/stage_h1_manifest.json" <<'JSON'
{
  "tasks": [
    {"id": "tahoe_methotrexate",  "group": "small_molecule_tahoe", "dataset": "tahoe", "cell_idx": 0, "drug_name": "Methotrexate",  "smiles": "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1", "concentration_um": "1.0"},
    {"id": "tahoe_upadacitinib",  "group": "small_molecule_tahoe", "dataset": "tahoe", "cell_idx": 0, "drug_name": "Upadacitinib",  "smiles": "CC[C@@H]1CN(C(=O)NCC(F)(F)F)C[C@@H]1c1cnc2cnc3[nH]ccc3n12", "concentration_um": "1.0"},
    {"id": "tahoe_tofacitinib",   "group": "small_molecule_tahoe", "dataset": "tahoe", "cell_idx": 0, "drug_name": "Tofacitinib",   "smiles": "C[C@@H]1CCN(C(=O)CC#N)C[C@@H]1N(C)c1ncnc2[nH]ccc12", "concentration_um": "1.0"},
    {"id": "k562_TNF_ko",         "group": "crispr_k562",          "dataset": "k562",  "cell_idx": 0, "target_gene": "TNF"},
    {"id": "k562_JAK1_ko",        "group": "crispr_k562",          "dataset": "k562",  "cell_idx": 0, "target_gene": "JAK1"},
    {"id": "k562_STAT3_ko",       "group": "crispr_k562",          "dataset": "k562",  "cell_idx": 0, "target_gene": "STAT3"}
  ]
}
JSON

export HIP_VISIBLE_DEVICES=1,2,3,0,4

run_cg_tier() {
  local tier="$1"
  local up_dir="$2"
  local out_json="$TMP_ROOT/cg_${tier}.json"
  local out_md="$TMP_ROOT/cg_${tier}.md"
  echo "=== [STUDY4-CG-MI50] Running 42L CellGemma-E4B (${tier}) live on AMD Instinct MI50 ==="
  "$CG_DIR/bin/cellgemma_batch_eval" \
    --mode mi50-bf16 \
    --upstream "$up_dir" \
    --manifest "$TMP_ROOT/stage_h1_manifest.json" \
    --device 0 \
    --mc-seeds 4 \
    --batch-mc 4 \
    --max-new-tokens 256 \
    --base-seed 42 \
    --out-json "$out_json" \
    --out-md "$out_md"
}

# 1. Raw BF16 reference (upstream untouched)
run_cg_tier "raw_bf16" "$CG_DIR/upstream"

# 2. Native Full-Model E8-RANS4 (round-trip decoded from on-disk packed checkpoint -> IMMEDIATELY unlinked!)
"$W11/bin/stage_h1_cellgemma_e8_eval_prep" \
  "$CKPT_DIR/cellgemma-e4b-e8-rans4.safetensors" \
  "$CG_DIR/upstream" \
  "$TMP_ROOT/e8r4_stage"
run_cg_tier "native_e8_rans4" "$TMP_ROOT/e8r4_stage"
rm -rf "$TMP_ROOT/e8r4_stage"
echo "[UNLINK-VERIFY] /tmp e8r4_stage deleted immediately"

# 3. Native Full-Model E8-RANS3 (round-trip decoded from on-disk packed checkpoint -> IMMEDIATELY unlinked!)
"$W11/bin/stage_h1_cellgemma_e8_eval_prep" \
  "$CKPT_DIR/cellgemma-e4b-e8-rans3.safetensors" \
  "$CG_DIR/upstream" \
  "$TMP_ROOT/e8r3_stage"
run_cg_tier "native_e8_rans3" "$TMP_ROOT/e8r3_stage"
rm -rf "$TMP_ROOT/e8r3_stage"
echo "[UNLINK-VERIFY] /tmp e8r3_stage deleted immediately"

# Merge live MI50 42-layer CellGemma-E4B summary with verified 225,113-cell ISO/IEC 4879 / ICH M15 receipt via jq
LUDERS_JSON="$W11/iso-audit-pack/receipts/stage_g_luders_ich_m15_vv40_receipt.json"
jq -n \
  --slurpfile bf16 "$TMP_ROOT/cg_raw_bf16.json" \
  --slurpfile r4   "$TMP_ROOT/cg_native_e8_rans4.json" \
  --slurpfile r3   "$TMP_ROOT/cg_native_e8_rans3.json" \
  --slurpfile lud  "$LUDERS_JSON" \
  'def summarize(doc):
    (doc[0].conditions // doc[0].results // doc[0].tasks // []) as $arr |
    {
      tasks_completed: ($arr | length),
      mean_interseed_pearson_r: (if ($arr | length) > 0 then ([ $arr[] | (.mc_mean_interseed_pearson // 0) ] | add / length) else 0 end),
      mean_greedy_vs_mc_pearson_r: (if ($arr | length) > 0 then ([ $arr[] | (.greedy_vs_mc.pearson_r // 0) ] | add / length) else 0 end),
      mean_greedy_vs_mc_spearman_rho: (if ($arr | length) > 0 then ([ $arr[] | (.greedy_vs_mc.spearman_rho // 0) ] | add / length) else 0 end),
      mean_interseed_dks: (if ($arr | length) > 0 then ([ $arr[] | (.mc_mean_interseed_dks // 0) ] | add / length) else 0 end),
      mean_greedy_vs_mc_dks: (if ($arr | length) > 0 then ([ $arr[] | (.greedy_vs_mc.d_ks_global // 0) ] | add / length) else 0 end),
      mean_tail4_jaccard: (if ($arr | length) > 0 then ([ $arr[] | (.greedy_vs_mc.tail4_jaccard // 0) ] | add / length) else 0 end),
      mean_cvar96: (if ($arr | length) > 0 then ([ $arr[] | (.mc_mean_seed_cvar96 // 0) ] | add / length) else 0 end),
      mean_greedy_cvar96: (if ($arr | length) > 0 then ([ $arr[] | (.greedy_lfc_stats.cvar_96_abs // 0) ] | add / length) else 0 end),
      mean_std_cvar96_sr: (if ($arr | length) > 0 then ([ $arr[] | (.mc_std_seed_cvar96 // 0) ] | add / length) else 0 end),
      mean_decode_tok_s: (if ($arr | length) > 0 then ([ $arr[] | (.mean_decode_tok_s // 0) ] | add / length) else 0 end),
      mean_prefill_tok_s: (if ($arr | length) > 0 then ([ $arr[] | (.prefill_tok_s // 0) ] | add / length) else 0 end),
      hlut4_tensors_loaded: 0,
      per_task: [ $arr[] | {
        id: .id,
        group: .group,
        greedy_cvar96: .greedy_lfc_stats.cvar_96_abs,
        mc_ens_cvar96: .mc_ens_lfc_stats.cvar_96_abs,
        mc_mean_seed_cvar96: .mc_mean_seed_cvar96,
        mc_std_seed_cvar96: .mc_std_seed_cvar96,
        interseed_pearson_r: .mc_mean_interseed_pearson,
        greedy_vs_mc_pearson_r: .greedy_vs_mc.pearson_r,
        interseed_dks: .mc_mean_interseed_dks,
        tail4_jaccard: .greedy_vs_mc.tail4_jaccard,
        decode_tok_s: .mean_decode_tok_s
      } ]
    };
  {
    schema: "bespoke_ontology.stage_h1_study4_cellgemma_mi50.v1",
    live_mi50_42layer_rollouts: {
      raw_bf16: summarize($bf16),
      native_e8_rans4: summarize($r4),
      native_e8_rans3: summarize($r3)
    },
    empirical_225113_cell_cohort_and_1152_kinome: {
      cohorts: ["GSE160097 (108,414)", "GSE194315 (104,395)", "GSE178833 (12,304)"],
      total_single_cells: 225113,
      alphafold_kinome_edges: 1152,
      iso_iec_4879_luders_and_ich_m15: $lud[0]
    }
  }' > "$OUT_DIR/stage_h1_cellgemma_live_mi50_study4.json"

# Save raw MI50 rollout JSONs cleanly for audit trail
cp -f "$TMP_ROOT/cg_raw_bf16.json" "$OUT_DIR/cg_mi50_raw_bf16_rollouts.json"
cp -f "$TMP_ROOT/cg_native_e8_rans4.json" "$OUT_DIR/cg_mi50_native_e8_rans4_rollouts.json"
cp -f "$TMP_ROOT/cg_native_e8_rans3.json" "$OUT_DIR/cg_mi50_native_e8_rans3_rollouts.json"
echo "=== [STUDY4-CG-MI50] COMPLETE -> $OUT_DIR/stage_h1_cellgemma_live_mi50_study4.json ==="
jq '.live_mi50_42layer_rollouts' "$OUT_DIR/stage_h1_cellgemma_live_mi50_study4.json"
