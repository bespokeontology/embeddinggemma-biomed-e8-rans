// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Wave 13 / Stage I Milestone 5 (CA-21E): 1:1 Multi-Silicon E8-RANS{4,3} GitHub Fleet Specification

#ifndef DSV41_WAVE13_CROSS_SILICON_E8_RANS_FLEET_HPP_
#define DSV41_WAVE13_CROSS_SILICON_E8_RANS_FLEET_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bespoke::stage_i_m5 {

enum class SiliconTrack : uint8_t {
    kTrack1BareMetalMi50P150a = 0,
    kTrack2CloudTpuTrilliumV6e = 1,
    kTrack3NvidiaCuda13Warp32 = 2,
    kTrackUmbrellaOrConcordance = 3
};

enum class ModelTier : uint8_t {
    kDeepSeekE8Rans4Finetune = 0,
    kDeepSeekE8Rans3Quantized = 1,
    kClinicalBiomedE8Rans = 2,
    kClinicalCellGemmaE8Rans = 3,
    kUmbrellaOrTranslational = 4
};

struct GitHubRepoSpec {
    const char* slug;                  // "bespokeontology/<name>"
    const char* primary_hf_hub;        // "kapitoshkina-ai/<hub>" (or "")
    const char* secondary_hf_hub;      // sibling hub for clinical dual-tier or umbrella
    SiliconTrack track;
    ModelTier tier;
    bool is_new_repo;                  // true for the 12 newly minted -e8-rans* slugs
    bool zero_python_enforced;         // true for Track 1, Track 3 CUDA, and Concordance
    bool requires_hai_def_terms;       // true for EmbeddingGemma-Biomed repos
    const char* colab_notebook_rel;    // non-empty on Track 2 TPU repos
    const char* about_description;     // GitHub About description (0 HLUT4/WHT128/RAREBAL)
    std::array<const char*, 20> topics;
};

struct LegacySlugRepoint {
    const char* legacy_slug;
    const char* canonical_r4_or_main_slug;
    const char* canonical_r3_slug;
    const char* clean_forward_about;
};

inline constexpr double kDsv41E8Rans4EffectiveBpw = 4.204927;
inline constexpr double kDsv41E8Rans3EffectiveBpw = 3.117710;
inline constexpr double kDsv41SpineAndVitGiB      = 15.120000;
inline constexpr double kDsv41Rans4ExpertsGiB     = 272.740000; // 266.09 backbone + 6.65 MTP
inline constexpr double kDsv41Rans3ExpertsGiB     = 202.230000; // 197.30 backbone + 4.93 MTP
inline constexpr double kDsv41EngramHiFi8GiB      = 103.260000;  // 280 B/row tier1_e8_hifi8 D8-coset E8 (down from 188.83 GiB)
inline constexpr double kDsv41B8Kv1mTpuGiB        = 2.790000;   // 1M CSA2 + B=8 Box3D active lease scratch
inline constexpr double kDsv41B8Kv1mCudaTp4GiB    = 9.000000;   // 2.25 GiB/GPU * 4 GPUs (CP4 + NCCL scratch)
inline constexpr double kDsv41B8Kv1mSpark3GiB     = 2.790000;   // 0.93 GiB/Spark * 3 Sparks (CP3 + 200GbE scratch)

inline constexpr uint32_t kCudaWarp32x2SmemBytes  = 4608u;      // 4,096 B rANS64 slot LUT + 512 B lane/E8 exchange
inline constexpr uint32_t kKvblkV3SuperpageBytes  = 8192u;      // KVBLKV03 Box3D superpage
inline constexpr uint32_t kKdlEstP150aL1Bytes     = 15728640u;  // 15 MiB KDL EST across 3x P150A
inline constexpr uint32_t kFips205SealBytes       = 29792u;     // SLH-DSA-SHA2-256s detached seal
inline constexpr uint32_t kReadmeMinBytesGate     = 48000u;     // >= 48 KB Facility-First v4 card gate

inline constexpr std::array<GitHubRepoSpec, 14> kWave13GitHubFleet = {{
    // --- 6 DeepSeek-V4.1-Flash-1214 1:1 Mirror Repos (RANS4 & RANS3 x Track 1, TPU, CUDA) ---
    {
        "bespokeontology/dsv41-flash-1214-e8-rans4",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4", "",
        SiliconTrack::kTrack1BareMetalMi50P150a, ModelTier::kDeepSeekE8Rans4Finetune,
        true, true, false, "",
        "Wave 13 v2.1.0 bare-metal C++17 5x MI50 + 3x Blackhole P150A engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL, FIPS 205).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans4", "amd-mi50", "gfx906", "tenstorrent", "blackhole-p150a", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/dsv41-flash-1214-e8-rans3",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3", "",
        SiliconTrack::kTrack1BareMetalMi50P150a, ModelTier::kDeepSeekE8Rans3Quantized,
        true, true, false, "",
        "Wave 13 v2.1.0 bare-metal C++17 5x MI50 + 3x Blackhole P150A engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (3.12 bpw dense tier, B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans3", "amd-mi50", "gfx906", "tenstorrent", "blackhole-p150a", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/dsv41-flash-1214-e8-rans4-tpu",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4", "",
        SiliconTrack::kTrack2CloudTpuTrilliumV6e, ModelTier::kDeepSeekE8Rans4Finetune,
        true, false, false, "notebooks/dsv41_1214_e8_rans4_tpu_colab.ipynb",
        "Wave 13 v2.1.0 Cloud TPU Trillium v6e (v6e-1/8/16) Pallas Mosaic & 3-click Colab engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (B=4..8, Engram-E8-HiFi8, .kvblk v3 Box3D KDL).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans4", "google-cloud-tpu", "tpu-v6e", "trillium", "pallas", "colab", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/dsv41-flash-1214-e8-rans3-tpu",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3", "",
        SiliconTrack::kTrack2CloudTpuTrilliumV6e, ModelTier::kDeepSeekE8Rans3Quantized,
        true, false, false, "notebooks/dsv41_1214_e8_rans3_tpu_colab.ipynb",
        "Wave 13 v2.1.0 All-HBM single-host Cloud TPU Trillium v6e-8 & 3-click Colab engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (0 DDR5 expert spills, Engram-E8-HiFi8, .kvblk v3 Box3D).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans3", "google-cloud-tpu", "tpu-v6e", "trillium", "pallas", "colab", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/dsv41-flash-1214-e8-rans4-cuda",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4", "",
        SiliconTrack::kTrack3NvidiaCuda13Warp32, ModelTier::kDeepSeekE8Rans4Finetune,
        true, true, false, "",
        "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90 Hopper, SM120 RTX PRO 6000 Blackwell, SM121a DGX Spark) 2x Warp32 engine for DeepSeek-V4.1-Flash-1214-E8-RANS4 (0 .py, STACK:0 LOCAL:0).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans4", "cuda", "blackwell", "sm120", "dgx-spark", "sm121a", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "cpp17"}
    },
    {
        "bespokeontology/dsv41-flash-1214-e8-rans3-cuda",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3", "",
        SiliconTrack::kTrack3NvidiaCuda13Warp32, ModelTier::kDeepSeekE8Rans3Quantized,
        true, true, false, "",
        "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 All-GDDR7 4x Blackwell SM120 & All-UMA DGX Spark SM121a 2x Warp32 engine for DeepSeek-V4.1-Flash-1214-E8-RANS3 (0 .py, STACK:0 LOCAL:0).",
        {"deepseek-v4-1", "e8-lattice", "rans", "e8-rans3", "cuda", "blackwell", "sm120", "dgx-spark", "sm121a", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "cpp17"}
    },
    // --- 6 Clean -e8-rans Clinical Companion Repos (EmbeddingGemma-Biomed & CellGemma-E4B x Track 1, TPU, CUDA) ---
    {
        "bespokeontology/embeddinggemma-biomed-e8-rans",
        "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4", "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3",
        SiliconTrack::kTrack1BareMetalMi50P150a, ModelTier::kClinicalBiomedE8Rans,
        true, true, true, "",
        "Wave 13 v2.1.0 bare-metal C++17 MI50 + Blackhole P150A clinical embedding engine for EmbeddingGemma-Biomed-E8-RANS4/3 (49/49 lossless PLE, 8/8 FDA BLA 125433, HAI-DEF).",
        {"clinical-nlp", "biomedical-embeddings", "e8-lattice", "rans", "hai-def", "amd-mi50", "tenstorrent", "blackhole-p150a", "fda-bla-125433", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/embeddinggemma-biomed-e8-rans-tpu",
        "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4", "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3",
        SiliconTrack::kTrack2CloudTpuTrilliumV6e, ModelTier::kClinicalBiomedE8Rans,
        true, false, true, "notebooks/embeddinggemma_biomed_e8_rans_tpu_colab.ipynb",
        "Wave 13 v2.1.0 Cloud TPU Trillium v6e & 3-click Free Colab Pallas Mosaic engine for EmbeddingGemma-Biomed-E8-RANS4/3 (49/49 lossless PLE, MRL 768/512/256, HAI-DEF).",
        {"clinical-nlp", "biomedical-embeddings", "e8-lattice", "rans", "hai-def", "google-cloud-tpu", "tpu-v6e", "trillium", "pallas", "colab", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/embeddinggemma-biomed-e8-rans-cuda",
        "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4", "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3",
        SiliconTrack::kTrack3NvidiaCuda13Warp32, ModelTier::kClinicalBiomedE8Rans,
        true, true, true, "",
        "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90/SM120/SM121a) 2x Warp32 clinical embedding engine for EmbeddingGemma-Biomed-E8-RANS4/3 (0 .py, STACK:0 LOCAL:0, HAI-DEF).",
        {"clinical-nlp", "biomedical-embeddings", "e8-lattice", "rans", "hai-def", "cuda", "blackwell", "sm120", "dgx-spark", "sm121a", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "cpp17"}
    },
    {
        "bespokeontology/cellgemma-e4b-e8-rans",
        "kapitoshkina-ai/CellGemma-E4B-E8-RANS4", "kapitoshkina-ai/CellGemma-E4B-E8-RANS3",
        SiliconTrack::kTrack1BareMetalMi50P150a, ModelTier::kClinicalCellGemmaE8Rans,
        true, true, false, "",
        "Wave 13 v2.1.0 bare-metal C++17 MI50 + Blackhole P150A single-cell engine for CellGemma-E4B-E8-RANS4/3 (42L + 13 Stage-2 decoders, 225,113-cell Kolmogorov concordance).",
        {"single-cell", "transcriptomics", "e8-lattice", "rans", "cellgemma", "amd-mi50", "tenstorrent", "blackhole-p150a", "uveitis", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/cellgemma-e4b-e8-rans-tpu",
        "kapitoshkina-ai/CellGemma-E4B-E8-RANS4", "kapitoshkina-ai/CellGemma-E4B-E8-RANS3",
        SiliconTrack::kTrack2CloudTpuTrilliumV6e, ModelTier::kClinicalCellGemmaE8Rans,
        true, false, false, "notebooks/cellgemma_e4b_e8_rans_tpu_colab.ipynb",
        "Wave 13 v2.1.0 All-HBM (<10.5 GiB v5e-1/v6e-1) Cloud TPU & 3-click Free Colab Pallas Mosaic engine for CellGemma-E4B-E8-RANS4/3 (42L, 225,113-cell concordance).",
        {"single-cell", "transcriptomics", "e8-lattice", "rans", "cellgemma", "google-cloud-tpu", "tpu-v6e", "trillium", "pallas", "colab", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-pii", "cpp17"}
    },
    {
        "bespokeontology/cellgemma-e4b-e8-rans-cuda",
        "kapitoshkina-ai/CellGemma-E4B-E8-RANS4", "kapitoshkina-ai/CellGemma-E4B-E8-RANS3",
        SiliconTrack::kTrack3NvidiaCuda13Warp32, ModelTier::kClinicalCellGemmaE8Rans,
        true, true, false, "",
        "Wave 13 v2.1.0 pure-C++17/CUDA 13.0 (SM90/SM120/SM121a) 2x Warp32 single-GPU/Spark (<10.5 GiB) engine for CellGemma-E4B-E8-RANS4/3 (0 .py, STACK:0 LOCAL:0).",
        {"single-cell", "transcriptomics", "e8-lattice", "rans", "cellgemma", "cuda", "blackwell", "sm120", "dgx-spark", "sm121a", "kolmogorov", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "cpp17"}
    },
    // --- 2 Synced Existing Anchor Repos (Preserving 100% of Published Phase H2/H-NX & Shopify Links) ---
    {
        "bespokeontology/dsv41-flash-1214-e8-rans",
        "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4", "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3",
        SiliconTrack::kTrackUmbrellaOrConcordance, ModelTier::kUmbrellaOrTranslational,
        false, true, false, "",
        "Wave 13 v2.1.0 umbrella bare-metal & fleet index for DeepSeek-V4.1-Flash-1214-E8-RANS4/3 across MI50+P150A, Cloud TPU Trillium v6e, and NVIDIA CUDA 13.0.",
        {"deepseek-v4-1", "e8-lattice", "rans", "amd-mi50", "gfx906", "tenstorrent", "blackhole-p150a", "tpu-v6e", "cuda", "kvblk-v3", "kirkwood-dirac", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-42001", "iso-5725", "zero-egress", "cpp17"}
    },
    {
        "bespokeontology/as-uveitis-kolmogorov-concordance",
        "kapitoshkina-ai/CellGemma-E4B-E8-RANS4", "kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4",
        SiliconTrack::kTrackUmbrellaOrConcordance, ModelTier::kUmbrellaOrTranslational,
        false, true, false, "",
        "Wave 13 v2.1.0 translational 225,113-cell & 154.68M-pair Kolmogorov-Dumitrescu-Koksma concordance archive and 5 visual plates (0 .py, 0 weights, FIPS 205).",
        {"translational-medicine", "uveitis", "ankylosing-spondylitis", "single-cell", "e8-lattice", "kolmogorov", "fda-bla-125433", "alphafold3", "kinome", "lean4", "fips-205", "slh-dsa", "california-ab-2013", "iso-13485", "iso-27001", "iso-42001", "iso-5725", "iec-62304", "zero-pii", "cpp17"}
    }
}};

inline constexpr std::array<LegacySlugRepoint, 5> kLegacyWave11Repoints = {{
    {
        "bespokeontology/dsv41-flash-1214-tpu",
        "bespokeontology/dsv41-flash-1214-e8-rans4-tpu",
        "bespokeontology/dsv41-flash-1214-e8-rans3-tpu",
        "Legacy Wave 11/12 TPU slug; superseded in Wave 13 v2.1.0 by dsv41-flash-1214-e8-rans4-tpu and dsv41-flash-1214-e8-rans3-tpu."
    },
    {
        "bespokeontology/dsv41-flash-1214-cuda-spark",
        "bespokeontology/dsv41-flash-1214-e8-rans4-cuda",
        "bespokeontology/dsv41-flash-1214-e8-rans3-cuda",
        "Legacy Wave 11/12 CUDA slug; superseded in Wave 13 v2.1.0 by dsv41-flash-1214-e8-rans4-cuda and dsv41-flash-1214-e8-rans3-cuda."
    },
    {
        "bespokeontology/embeddinggemma-biomed-tpu",
        "bespokeontology/embeddinggemma-biomed-e8-rans-tpu",
        "",
        "Legacy Wave 11/12 Biomed TPU slug; superseded in Wave 13 v2.1.0 by embeddinggemma-biomed-e8-rans-tpu."
    },
    {
        "bespokeontology/embeddinggemma-biomed-cuda-spark",
        "bespokeontology/embeddinggemma-biomed-e8-rans-cuda",
        "",
        "Legacy Wave 11/12 Biomed CUDA slug; superseded in Wave 13 v2.1.0 by embeddinggemma-biomed-e8-rans-cuda."
    },
    {
        "bespokeontology/cellgemma-e4b-tpu",
        "bespokeontology/cellgemma-e4b-e8-rans-tpu",
        "",
        "Legacy Wave 11/12 CellGemma TPU slug; superseded in Wave 13 v2.1.0 by cellgemma-e4b-e8-rans-tpu."
    }
}};

}  // namespace bespoke::stage_i_m5

#endif  // DSV41_WAVE13_CROSS_SILICON_E8_RANS_FLEET_HPP_
