# STAGE I-M4 TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 13 Stage I-M4: .kvblk v3 Box3D, KDL EST & 6 Lean 4 + nanoda Proofs (CA-21D)

## 1. Ground Truth
- Post-I-M3 `<REPO_ROOT>` on `SB-M5-P3-224G`; `.kvblk` v3 `8,192 B` `KVBLKV03` `Box3D(b,l,a)` (`0 B` SWA, `--kvblk-v2`), `15 MiB` `P150A` L1 `KDL` `EST` (`P_exec*P_taint=0`, `0 B` prefix mutation), `6/6` `Lean 4 + nanoda` proofs (`Apache-2.0` Hayden `arXiv:2611.21749`, BDL `arXiv:2605.10943`).

## 2. Literal 28-Key Schema (`iso-audit-pack/receipts/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json`)
receipt_id("stage_i_m4_kvblk_v3_box3d_kdl_lean4_v2_1_0"), release_tag("v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"), kvblk_v3_magic("KVBLKV03"), kvblk_v3_superpage_bytes(8192), kvblk_v2_fallback_preserved(true), swa_files_on_disk(0), so512_gauge_max_inner_prod_err(double), e8_voronoi_packing_radius(0.707107), router_topk_invariance_verified(true), kolmogorov_pythagorean_max_err(double), kdl_est_total_l1_bytes(15728640), kdl_noncommutativity_verified(true), kdl_taint_exec_dot_max(0.000000), immutable_prefix_bytes_mutated(0), box3d_thermal_island_cooled(true), engram_d8_coset_bijection_verified(true), lean4_theorems_proved(6), lean4_shared_defs_locked(12), lean4_sorry_count(0), nanoda_independent_replay_pass(true), passive_quantum_memory_apache2_cited(true), mutants_total(42), mutants_killed(42), clopper_pearson_95_lcb(0.931181), blind_referee_leak_bits(0), asan_o3_byte_identical(true), ca21_gates_passed(21), all_pass(true).

## 3. Scopes
1. `lead`: `stage_i_m4_kvblk_v3_kdl_verifier.cpp` (`-O3 == ASan`, `--blind-referee`) + `make audit-gfx906`.
2. `kvblk-v3-kdl`: `dsv41_nvme_kv_cache.hpp`, `dsv41_mi50_kernels.hip` (`EST`), `p150a` `EST` sync.
3. `lean-nanoda`: `stage_i_m4/formal/{Challenge,Solution,Comparator}.lean` (`0444`, `6/6` + `nanoda`).
4. `cards-ca21`: `california_statutory_verifier.cpp` (`CA-21D`), `NOTICE`/`CITATION.cff`/`README.md`, `FIPS 205`.
- `wait_agent(3600000)`, `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`.
