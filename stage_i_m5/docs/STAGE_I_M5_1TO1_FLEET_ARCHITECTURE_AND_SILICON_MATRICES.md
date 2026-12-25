# Wave 13 / Stage I Milestone 5 (`CA-21E`): 1:1 Multi-Silicon `E8-RANS{4,3}` GitHub Fleet Architecture

## 1. Executive Summary & Zero-Contention Deployment Order
Milestone 5 (`CA-21E`) closes the Wave 12 repository asymmetry where Hugging Face published split `--no-dual-tag` `E8-RANS4` (`finetune`) and `E8-RANS3` (`quantized`) hubs while GitHub had only a single combined Track 1 `dsv41-flash-1214-e8-rans` repository and recycled legacy Wave 11 `-tpu` / `-cuda-spark` slugs carrying single-kernel verifiers.

Executing `CA-21E` right after `CA-21D` seals ensures **Commit 1** of every newly created `-e8-rans*` GitHub repository ships with the complete **Wave 13 (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`)** stack:
1. **`B = 4..8` Continuous Decode Batching (`CA-21A`)**: `4,096` global `256`-token `Box3D` page leases across `1,048,576` tokens (`0` cross-slot overlaps, `0` ULP drift vs `B = 1`).
2. **`280 B/row tier1_e8_hifi8` `Engram-E8-HiFi8` (`CA-21B`)**: `D8`-coset `E8` + lossless outliers cutting the `196.6B` `layers.{1,14}` `Engram` table from `188.83 GiB` down to **`103.26 GiB`** (`-85.57 GiB` across DDR4, DDR5, GDDR7, and `DGX Spark` UMA).
3. **`360`-Core `P150A` `ETH` Watchdog (`CA-21C`)**: Track 1 `4.8 Tbps` `K_3` 400GbE ring fault-isolation parity.
4. **`.kvblk v3` `8,192 B` `Box3D` Superpage & `KDL` `EST` (`CA-21D`)**: `KVBLKV03` passive 3D memory (`0 B` SWA disk writes) + non-commutative Kirkwood-Dirac-Luders Execution-State Tensor (`P_exec * P_taint == 0`, `0 B` immutable prefix mutation) + dual-kernel `Lean 4 + nanoda_bin` proofs.

## 2. Complete 14-Repository Wave 13 GitHub Matrix (12 New `-e8-rans*` + 2 Synced Anchors)

| # | GitHub Repository (`bespokeontology/*`) | Bound Hugging Face Hub (`kapitoshkina-ai/*`) | Track & Silicon Target | Python / PTX Gate |
| :- | :--- | :--- | :--- | :--- |
| 1 | `dsv41-flash-1214-e8-rans4` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`) | Track 1: `5x MI50 + 3x P150A + DDR4` (`4.204927 bpw`) | `0` `.py`, `220/220` `gfx906` `Scratch:0` |
| 2 | `dsv41-flash-1214-e8-rans3` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`) | Track 1: `5x MI50 + 3x P150A + DDR4` (`3.117710 bpw`) | `0` `.py`, `220/220` `gfx906` `Scratch:0` |
| 3 | `dsv41-flash-1214-e8-rans4-tpu` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`) | Track 2: `TPU Trillium v6e-1/8/16` + 3-Click Colab | JAX/Pallas + `C++17` AVX-512 `.so` |
| 4 | `dsv41-flash-1214-e8-rans3-tpu` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`) | Track 2: **All-HBM `v6e-8` (`220.14/250 GiB`, `0` spills)** + Colab | JAX/Pallas + `C++17` AVX-512 `.so` |
| 5 | `dsv41-flash-1214-e8-rans4-cuda` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`) | Track 3: `CUDA 13.0` `SM90 / SM120 / SM121a` `2x Warp32` | `0` `.py`, `STACK:0 LOCAL:0` |
| 6 | `dsv41-flash-1214-e8-rans3-cuda` *(NEW)* | `DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`) | Track 3: **All-GDDR7 `4x SM120` (`82.40 GiB/GPU`) & `3x Spark` All-UMA** | `0` `.py`, `STACK:0 LOCAL:0` |
| 7 | `embeddinggemma-biomed-e8-rans` *(NEW)* | `EmbeddingGemma-Biomed-E8-RANS{4,3}` (`HAI-DEF`) | Track 1: `MI50 + P150A` (`49/49` `PLE`, `8/8 BLA 125433`) | `0` `.py`, `HAI_DEF_TERMS.md` |
| 8 | `embeddinggemma-biomed-e8-rans-tpu` *(NEW)* | `EmbeddingGemma-Biomed-E8-RANS{4,3}` (`HAI-DEF`) | Track 2: `TPU v6e / Free Colab v5e` + 3-Click Colab | JAX/Pallas, `HAI_DEF_TERMS.md` |
| 9 | `embeddinggemma-biomed-e8-rans-cuda` *(NEW)* | `EmbeddingGemma-Biomed-E8-RANS{4,3}` (`HAI-DEF`) | Track 3: `CUDA 13.0` `SM90 / SM120 / SM121a` `2x Warp32` | `0` `.py`, `STACK:0 LOCAL:0`, `HAI-DEF` |
| 10 | `cellgemma-e4b-e8-rans` *(NEW)* | `CellGemma-E4B-E8-RANS{4,3}` (`Apache-2.0`) | Track 1: `MI50 + P150A` (`42L`, `225,113`-cell concordance) | `0` `.py`, `Scratch:0` |
| 11 | `cellgemma-e4b-e8-rans-tpu` *(NEW)* | `CellGemma-E4B-E8-RANS{4,3}` (`Apache-2.0`) | Track 2: `All-HBM <10.5 GiB` `v5e-1 / v6e-1` + 3-Click Colab | JAX/Pallas (`0`-provenance `.ipynb`) |
| 12 | `cellgemma-e4b-e8-rans-cuda` *(NEW)* | `CellGemma-E4B-E8-RANS{4,3}` (`Apache-2.0`) | Track 3: `CUDA 13.0` `SM90 / SM120 / SM121a` (`<10.5 GiB` 1-GPU) | `0` `.py`, `STACK:0 LOCAL:0` |
| 13 | `dsv41-flash-1214-e8-rans` *(SYNC)* | `DeepSeek-V4.1-Flash-1214-E8-RANS{4,3}` | Wave 12/13 Track 1 & Multi-Silicon Fleet Index (`BO-OPEN-017`) | `0` `.py`, `v2.1.0` cross-links |
| 14 | `as-uveitis-kolmogorov-concordance` *(SYNC)* | `CellGemma-E4B` & `EmbeddingGemma-Biomed` | Translational `4`-study concordance & `5/5` PNG/SVG plates | `0` `.py`, `0` weights |

## 3. Legacy Wave 11 Slug Hygiene (`5` Repointed `About` Metadata Blurbs)
To eliminate stale cached `WHT128-HLUT4` descriptions on GitHub search without breaking historical external citations, `scripts/provision_and_verify_14repo_e8_rans_github_fleet.sh` updates the `About` descriptions on `dsv41-flash-1214-tpu`, `dsv41-flash-1214-cuda-spark`, `embeddinggemma-biomed-tpu`, `embeddinggemma-biomed-cuda-spark`, and `cellgemma-e4b-tpu` via `gh repo edit` to point directly to the new canonical `-e8-rans*` slugs with `0` `HLUT4`/`WHT128`/`RAREBAL` strings.
