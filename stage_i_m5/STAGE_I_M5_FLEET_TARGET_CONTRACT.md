# STAGE I-M5 TARGET CONTRACT (0444 <= 2 KB)
# Wave 13 I-M5: 1:1 E8-RANS{4,3} GitHub Fleet (CA-21E)

## 1. Scope
- Post-I-M4 `<REPO_ROOT>`: mint `12` `-e8-rans*` GH repos (`6` DeepSeek `RANS{4,3}` x `{bare,-tpu,-cuda}` + `6` clinical `{biomed,cellgemma}-e8-rans{,-tpu,-cuda}`), sync `2` anchors (`21/21 HTTP 200`), repoint `5` Wave 11 slugs.
- Wave 13 engines: `B=4..8` `Box3D`, `103.26 GiB` `Engram-HiFi8`, `8,192 B` `KVBLKV03` + `KDL` `EST`, `>=48 KB` cards, `0` GH weights, `0444` Lean 4 + `nanoda`, `29,792 B` `FIPS 205`.

## 2. 30-Key Schema (`stage_i_m5_wave13_1to1_github_fleet_receipt.json`)
receipt_id("stage_i_m5_wave13_1to1_github_fleet_v2_1_0"), release_tag("v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"), deepseek_1to1_github_repos(6), clinical_e8_rans_github_repos(6), anchor_github_repos_synced(2), total_active_github_repos(14), legacy_wave11_slugs_repointed(5), hf_hubs_bound(6), total_fleet_endpoints(21), legacy_slug_token_leaks(0), topics_per_github_repo(20), readme_min_bytes_gate(48000), e8_rans4_effective_bpw(4.204927), e8_rans3_effective_bpw(3.117710), engram_hifi8_gib(103.260000), tpu_v6e8_rans3_hbm_used_gib(220.140000), tpu_v6e8_rans3_ddr5_expert_spills(0), cuda_tp4_rans3_all_gddr7_per_gpu_gib(82.402500), cuda_spark3_rans3_all_uma_per_node_gib(107.800000), cuda_warp32x2_smem_bytes(4608), cuda_ptx_stack_local_bytes(0), kvblk_v3_kdl_cross_silicon_parity(true), lean4_theorems_proved(5), lean4_shared_defs_locked(10), lean4_sorry_count(0), mutants_total(48), mutants_killed(48), clopper_pearson_95_lcb(0.939526), asan_o3_byte_identical(true), all_pass(true).

## 3. Streams
1. `lead`: `stage_i_m5_cross_silicon_fleet_verifier.cpp` (`-O3 == ASan`, `--blind-referee`) + `formal/`.
2. `tpu-v6e-fleet`: `4` `-tpu` trees (`Pallas` `128 MiB`, `B=4..8`, `HiFi8`, `KVBLKV03`, Colab).
3. `cuda-warp32-fleet`: `4` `-cuda` trees (`CUDA 13.0` `SM90/120/121a`, `0 .py`, `STACK:0 LOCAL:0`).
4. `cards-github-fleet`: `14` `>=48 KB` cards, `CA-21E`, `gh repo create`, `FIPS 205`.
