# Surgical `apply_patch` Implementation Plan: Wave 13 / Stage I Milestone 4 (`CA-21D`)

## Invariant 0 — Zero-Regression & Scope Discipline
- Preserve `0444` permissions on `stage_i_m4/STAGE_I_M4_KVBLK_V3_KDL_TARGET_CONTRACT.md` and `stage_i_m4/formal/Challenge.lean`.
- Preserve `--kvblk-v2` (`114,496 B` `"DSV41KV1"`) fallback in `dsv41_nvme_kv_cache.hpp`, `swa_files_on_disk == 0`, and `ScratchSize == 0` across all `gfx906` HIP kernels.
- Keep `KDK` strictly for static weight/calibration metrology and `KDL` strictly for Kirkwood-Dirac-Luders stream conditioning; reserve `"lossless"` strictly for bit-exact (`memcmp == 0`, `0` ULP) tiers and `"post-quantum"` strictly for `29,792 B` `NIST FIPS 205` signatures.

## Hunk Group 1 (`kvblk-v3-kdl` Scope) — `.kvblk` v3 `Box3D` Store, `P150A` L1 `EST`, & `MI50` `MLA` Hook
1. **`mi50/dsv41_nvme_kv_cache.hpp` (`L393-L600`):**
   - Include `"../stage_i_m4/include/dsv41_kvblk_v3_box3d_kdl_est.hpp"`.
   - Add `write_kvblk_v3_superpage_atomic(...)` and `read_kvblk_v3_superpage_pread(...)` handling `8,192 B` `"KVBLKV03"` `Box3D(b, l, a, flags)` superpages in `/dev/shm` (`130+ GiB` unlocked by Stage I-M2) and NVMe while keeping `"DSV41KV1"` active under `--kvblk-v2`.
2. **`p150a` `ETH` Worker & `mi50/dsv41_mi50_kernels.hip` (`L9025, L9776, L11924`):**
   - Bind the `15,728,640 B` (`15.00 MiB`) L1 region pre-reserved in Stage I-M3 (`CA-21C`) to the live `KdlEstEntry` table + background `step_box3d_syndrome_cooling(...)` cleaner (`~14.7 microseconds` `K_3` ring sync).
   - Add optional `const __half* d_est_beta_f16` and `FLAG_TAINTED` `P_exec * P_taint == 0` mask to `k_ik_score_pages_32h_fast` (`L9025`) and `k_ik_score_pages_32h_direct` (`L9776`) (`ScratchSize == 0` verified via `make audit-gfx906`).

## Hunk Group 2 (`lean-nanoda` Scope) — `stage_i_m4/formal/` & `bespokeontology/passive-quantum-memory`
1. Run cold `lake build Challenge Solution comparator` inside `stage_i_m4/formal/` (using symlinked cached `Mathlib v4.35.0` packages without modifying `0444` `Challenge.lean`).
2. Run `lake env .lake/build/bin/comparator --nanoda <NANODA_BIN> --solution Solution.lean` and assert `[COMPARATOR] 12/12 shared definition kernel ASTs identical`, `6/6` `PASS theorem`, `0` forbidden tokens, `PASS independent Rust nanoda_bin kernel verification (rc=0)`, and `[COMPARATOR] ALL_GATES_PASSED`.
3. Mirror the verified `Apache-2.0` Section 4(b) bridge module onto branch `stage-i-kvblk-v3-e8-kdl` of local `passive-quantum-memory` clone (keeping `main` bit-identical to upstream `469790f`).

## Hunk Group 3 (`cards-ca21` Scope) — `CA-21D` (`21/21`), `23-ISO` 5-Tier OQ, 5-Surface Attribution & `FIPS 205`
1. **`tools/california_statutory_verifier.cpp`:** Add `--stage-i-m4-receipt <path>` verifying all `28` literal `CA-21D` keys (`kvblk_v3_superpage_bytes == 8192`, `swa_files_on_disk == 0`, `kdl_taint_exec_dot_max == 0.0`, `immutable_prefix_bytes_mutated == 0`, `lean4_theorems_proved == 6`, `lean4_sorry_count == 0`, `nanoda_independent_replay_pass == true`, `passive_quantum_memory_apache2_cited == true`, `mutants_killed == 42`, `ca21_gates_passed == 21`, `all_pass == true`).
2. **5-Surface Provenance & `FIPS 205` Seal:** Update `README.md` (`>= 48 KB` Facility-First card with 5-Tier `ISO 5725-2` / `ISO/IEC 4879` / `AB 2013` OQ table), `CITATION.cff` (`arXiv:2611.21749` & `arXiv:2605.10943`), `NOTICE` (`Copyright 2026 The Passive Quantum Memory Authors`), `formal/`, and `iso-audit-pack/`, sanitize the `:3081` DHF `.zip` (`compactions == 0`), and dual-sign `29,792 B` `SHA512SUMS.txt.slhdsa` (`UNSIGNED_COUNT == 0`).
