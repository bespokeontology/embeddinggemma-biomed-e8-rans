# Wave 13 / Stage I Milestone 5 (`CA-21E`) Disjoint 4-Agent Surgical Patch Plan

## Stream 1 (`lead`): Offline Verifier & Lean 4 + `nanoda_bin` Dual-Kernel Proof
- Own `stage_i_m5/tools/stage_i_m5_cross_silicon_fleet_verifier.cpp` and `stage_i_m5/formal/`.
- Verify `-O3 == ASan/UBSan` (`-ffp-contract=off`, `ulimit -s 8192`), `48/48` mutants killed (`LCB95 = 0.939526`), `--blind-referee == PASS`, and `lake env .lake/build/bin/comparator --nanoda <NANODA_BIN> --solution Solution.lean` (`10/10` defs, `5/5` theorems, `[]` zero axioms).
- Park immediately on `wait_agent(timeout_ms=3600000)`.

## Stream 2 (`tpu-v6e-fleet`): 4 Clean `-e8-rans*-tpu` Staging Trees (`/dev/shm/stage_i_m5_trees/tpu_*`)
- Stage `dsv41-flash-1214-e8-rans4-tpu`, `dsv41-flash-1214-e8-rans3-tpu`, `embeddinggemma-biomed-e8-rans-tpu` (with `HAI_DEF_TERMS.md`), and `cellgemma-e4b-e8-rans-tpu`.
- Upgrade `tpu/` Pallas Mosaic `128 MiB VMEM` `256x256 MXU` runtime + `dsv41_tpu_fe.py` + `src/dsv41_engram_hifi8_ddr5_gather.cpp` (`103.26 GiB` `D8`-coset `Engram-E8-HiFi8`, `B=4..8` `Box3D` scheduler, `.kvblk v3` `KVBLKV03` + `KDL` `EST`) and emit the 4 zero-provenance 3-click Colab notebooks (`0` `/drive/`, `0` `authorship_tag`).

## Stream 3 (`cuda-warp32-fleet`): 4 Clean `-e8-rans*-cuda` Staging Trees (`/dev/shm/stage_i_m5_trees/cuda_*`)
- Stage `dsv41-flash-1214-e8-rans4-cuda`, `dsv41-flash-1214-e8-rans3-cuda`, `embeddinggemma-biomed-e8-rans-cuda` (with `HAI_DEF_TERMS.md`), and `cellgemma-e4b-e8-rans-cuda`.
- Integrate `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` + `stage_h_cuda_warp32_e8_rans_moe.cu` + `src/dsv41_cuda_fe.cpp` (`TP2/EP2/CP2` & `TP4/EP4/CP4` across `sm_90`, `sm_120`, `sm_121a`, `POSIX_FADV_DONTNEED` `64 MiB` `DGX Spark` UMA loader, `B=4..8` `Box3D` leases, `Engram-E8-HiFi8`, `KVBLKV03` `KDL` `EST`), enforcing `0` `.py` files and `make audit-ptx` (`STACK:0 LOCAL:0`).

## Stream 4 (`cards-github-fleet`): 14 `>= 48 KB` Facility-First Cards, `CA-21E`, `gh repo create`, & `FIPS 205`
- Extend the facility card emitter and `tools/california_statutory_verifier.cpp` (`--stage-i-m5-receipt`, `CA-21E`) to emit all `14` `>= 48,000 B` GitHub `README.md` cards + `6` synced HF `v2.1.0` cards (`--no-dual-tag`: `E8-RANS4 = finetune`, `E8-RANS3 = quantized`).
- Stage Track 1 split trees `dsv41-flash-1214-e8-rans4`, `dsv41-flash-1214-e8-rans3`, `embeddinggemma-biomed-e8-rans`, and `cellgemma-e4b-e8-rans` (`0` `.py`, `0` weights), run `ernie55_sanitize_session` (`16/16` Zero-PII) + `iso_release_gate`, seal `29,792 B` `SHA512SUMS.txt.slhdsa` strictly last (`UNSIGNED_COUNT == 0`), and run `scripts/provision_and_verify_14repo_e8_rans_github_fleet.sh`.
