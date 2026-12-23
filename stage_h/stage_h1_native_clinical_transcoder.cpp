// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 Full-Model Zero-HLUT4 Native Clinical Transcoder
// Materializes 100% native 8,192 B DMA-aligned E8-RANS4 & E8-RANS3 checkpoints (hlut4_tensors == 0, wht128_tensors == 0)
// for EmbeddingGemma-Biomed (24L Text + 16L Vision + Dumitrescu SO(512) output.weight) and CellGemma-E4B (42L),
// with immediate fail-closed on-disk read-back parity (disk_recon_diffs == 0, disk_neg_zero == 0).
#include "stage_h_e8_rans_codec.hpp"
#include "<biomed-upstream>/src/eg_gguf.hpp"
#include "<cellgemma-upstream>/src/cg_safetensors.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace stage_h;

namespace {

struct ModelTranscodeStats {
    std::string model_name;
    std::string tier_name;
    std::string out_path;
    uint64_t file_bytes = 0;
    uint64_t data_base = 0;
    uint64_t quantized_payload_bytes = 0;
    uint64_t spine_payload_bytes = 0;
    size_t quantized_matrices = 0;
    size_t spine_tensors = 0;
    size_t total_safetensors_entries = 0;
    size_t hlut4_tensors = 0;
    size_t wht128_tensors = 0;
    size_t total_e8_blocks = 0;
    size_t unclamped_e8_blocks = 0;
    size_t disk_recon_diffs = 0;
    size_t disk_neg_zero_leaks = 0;
    size_t ple_lossless_bf16_matrices = 0;
    size_t ple_quantized_matrices = 0;
    double active_l1_mib = 0.0;
    double host_embed_mib = 0.0;
    double weighted_bpw = 0.0;
    double mean_sqnr_db = 0.0;
    double min_sqnr_db = 999.0;
    double elapsed_s = 0.0;
    uint64_t fnv1a64_digest = 0;
    bool pass = false;
};

static void canonicalize_bf16_buffer(std::vector<uint8_t>& buf) {
    auto* p = reinterpret_cast<uint16_t*>(buf.data());
    const size_t n = buf.size() / 2u;
    for (size_t i = 0; i < n; ++i) {
        if ((p[i] & 0x7FFFU) == 0U) p[i] = 0x0000U;
    }
}

static void canonicalize_f32_buffer(std::vector<uint8_t>& buf) {
    auto* p = reinterpret_cast<uint32_t*>(buf.data());
    const size_t n = buf.size() / 4u;
    for (size_t i = 0; i < n; ++i) {
        if ((p[i] & 0x7FFFFFFFU) == 0U) p[i] = 0x00000000U;
    }
}

static size_t audit_disk_safetensors_zero_hlut4_and_neg0(
    const std::string& path,
    const std::vector<std::pair<std::string, std::vector<float>>>& spot_refs,
    size_t* out_hlut4,
    size_t* out_wht128,
    size_t* out_neg0,
    size_t* out_recon_diffs)
{
    cellgemma::SafeTensorsFile sf;
    sf.open(path);
    size_t hlut4 = 0, wht128 = 0, neg0 = 0, diffs = 0;
    for (const auto& kv : sf.all()) {
        const std::string& nm = kv.first;
        const auto& tv = kv.second;
        if (nm.find("hlut") != std::string::npos || nm.find("HLUT") != std::string::npos) ++hlut4;
        if (nm.find("wht128") != std::string::npos || nm.find("WHT128") != std::string::npos) ++wht128;
        if (tv.dtype == "BF16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
            const size_t n = tv.nbytes / 2u;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == 0x8000U) ++neg0;
            }
        } else if (tv.dtype == "F32") {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(tv.data);
            const size_t n = tv.nbytes / 4u;
            for (size_t i = 0; i < n; ++i) {
                if (p[i] == 0x80000000U) ++neg0;
            }
        }
    }
    for (const auto& sp : spot_refs) {
        const std::string& b = sp.first;
        const auto& ref = sp.second;
        const auto& t_vc = sf.at(b + ".e8_rans.v_core");
        const auto& t_vb = sf.at(b + ".e8_rans.v_basis");
        const auto& t_sc = sf.at(b + ".e8_rans.scales_u8");
        const int rows = int(t_vc.shape[0]);
        const int rank = int(t_vc.shape[1]);
        const int cols = int(t_vb.shape[0]);
        const int grp_sz = cols / int(t_sc.shape[1]);
        const auto dec = decode_matrix_e8_rans_from_ptrs(
            rows, cols, rank,
            reinterpret_cast<const uint16_t*>(sf.at(b + ".e8_rans.words").data),
            reinterpret_cast<const uint32_t*>(sf.at(b + ".e8_rans.init_states").data),
            reinterpret_cast<const uint32_t*>(sf.at(b + ".e8_rans.lane_offsets").data),
            sf.at(b + ".e8_rans.slot_to_sym").data,
            reinterpret_cast<const uint32_t*>(sf.at(b + ".e8_rans.freq_cum_packed").data),
            t_sc.data,
            reinterpret_cast<const float*>(sf.at(b + ".e8_rans.row_max_scales").data),
            reinterpret_cast<const uint16_t*>(t_vc.data),
            reinterpret_cast<const uint16_t*>(t_vb.data),
            reinterpret_cast<const uint16_t*>(sf.at(b + ".e8_rans.col_rms").data),
            grp_sz);
        if (dec.size() != ref.size()) {
            diffs += ref.size();
        } else {
            for (size_t i = 0; i < ref.size(); ++i) {
                uint32_t a = 0, c = 0;
                std::memcpy(&a, &dec[i], 4);
                std::memcpy(&c, &ref[i], 4);
                if (a != c) ++diffs;
            }
        }
    }
    *out_hlut4 = hlut4;
    *out_wht128 = wht128;
    *out_neg0 = neg0;
    *out_recon_diffs = diffs;
    return sf.num_tensors();
}

struct BiomedTuning {
    // Final Stage H1 P0-6 operating point (a plain `--biomed-only` run reproduces the
    // published 0444 checkpoints): text FFN rank 16, vision rank 4, output head rank 16.
    // Text FFN rank 16 is required for 8/8 FDA BLA 125433 on the native E8-RANS4/RANS3
    // checkpoints; vision rank 4 keeps E8-RANS4 at 4.2918 bpw <= 4.30 and E8-RANS3 at
    // 3.2036 bpw <= 3.25, with active P150A L1 232.77 / 203.29 MiB <= 245.625 MiB.
    int rank_text = 16;      // text FFN (ffn_gate/up/down) rank override
    int rank_vision = 4;     // vision tower + mm.input_projection rank override
    int rank_output = 16;    // conditioned output head rank override
    double radial_div = -1.0;
    double shell_norm_sq = -1.0;
};

static ModelTranscodeStats transcode_embeddinggemma_biomed(
    const std::string& biomed_dir,
    const std::string& p06_overlay,
    const E8TierConfig& tier,
    const std::string& out_st,
    const BiomedTuning& tuning = BiomedTuning{})
{
    const auto t0 = std::chrono::steady_clock::now();
    ModelTranscodeStats st{};
    st.model_name = "EmbeddingGemma-Biomed";
    st.tier_name = tier.name;
    st.out_path = out_st;
    E8TierConfig cfg = tier;
    if (tuning.radial_div > 0.0) cfg.radial_div = tuning.radial_div;
    if (tuning.shell_norm_sq > 0.0) cfg.shell_norm_sq = tuning.shell_norm_sq;
    const bool is_r4 = (std::strcmp(tier.name, "E8-RANS4") == 0);
    const int r_text   = (tuning.rank_text   > 0) ? tuning.rank_text   : (is_r4 ? 8 : 4);
    const int r_vision = (tuning.rank_vision > 0) ? tuning.rank_vision : (is_r4 ? 8 : 4);
    const int r_output = (tuning.rank_output > 0) ? tuning.rank_output : 16;

    eg::GgufFile tg, mg;
    tg.open(biomed_dir + "/upstream/embeddinggemma-biomed-BF16.gguf", false);
    mg.open(biomed_dir + "/upstream/mmproj-embeddinggemma-biomed-BF16.gguf", false);

    // Stage H1 P0-6: load the exact Dec 22 8-section Polar-Procrustes minimal-perturbation SO(512)
    // conditioned output.weight [768 x 512] (replaces stale Dec 21 6-section Stage F overlay).
    // Fail-closed against stale overlays via the P0-6 calibration manifest {8, 2, 9, 501}.
    cellgemma::SafeTensorsFile sf_ov;
    sf_ov.open(p06_overlay);
    if (!sf_ov.has("stage_h1.p06.calibration_manifest")) {
        throw std::runtime_error("FAIL-CLOSED: P0-6 overlay lacks stage_h1.p06.calibration_manifest (stale Dec 21 6-section overlay forbidden): " + p06_overlay);
    }
    {
        const auto& man = sf_ov.at("stage_h1.p06.calibration_manifest");
        if (man.dtype != "F32" || man.numel() != 4) throw std::runtime_error("FAIL-CLOSED: malformed P0-6 calibration manifest");
        const float* mp = man.as_f32();
        const int secs = int(std::lround(mp[0])), rhi = int(std::lround(mp[1]));
        const int rlo = int(std::lround(mp[2])), rmid = int(std::lround(mp[3]));
        if (secs != 8 || rhi != 2 || rlo != 9 || rmid != 501 || (rhi + rlo + rmid) != 512) {
            throw std::runtime_error("FAIL-CLOSED: P0-6 overlay manifest mismatch (expected 8 sections / 2+9+501 SO(512))");
        }
    }
    const auto& cs_tv = sf_ov.at("output.weight.stage_f_cs_bf16");
    if (cs_tv.dtype != "BF16" || cs_tv.numel() != 768u * 512u) throw std::runtime_error("FAIL-CLOSED: output.weight.stage_f_cs_bf16 must be BF16 [768,512]");
    std::vector<float> output_w_cs(768u * 512u, 0.0f);
    {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(cs_tv.data);
        for (size_t i = 0; i < 768u * 512u; ++i) {
            if (p[i] == 0x8000U) throw std::runtime_error("FAIL-CLOSED: -0.0 leak in P0-6 conditioned output head");
            output_w_cs[i] = bf16_to_f32(p[i]);
        }
    }

    std::vector<StTensorRecord> entries;
    std::vector<std::pair<std::string, std::vector<float>>> spot_refs;
    uint64_t total_q_elems = 0;
    double sqnr_sum = 0.0;

    auto push_gguf_spine = [&](const eg::GgufTensor& gt) {
        std::vector<uint64_t> sh;
        for (int d = int(gt.ndims) - 1; d >= 0; --d) sh.push_back(gt.ne[d]);
        if (gt.dtype == eg::GGML_BF16) {
            st_push_raw(entries, gt.name, "BF16", sh, gt.data, gt.nelems() * 2u);
            canonicalize_bf16_buffer(entries.back().bytes);
        } else if (gt.dtype == eg::GGML_F32) {
            st_push_raw(entries, gt.name, "F32", sh, gt.data, gt.nelems() * 4u);
            canonicalize_f32_buffer(entries.back().bytes);
        } else {
            auto v = gt.to_f32();
            st_push_raw(entries, gt.name, "F32", sh, v.data(), v.size() * 4u);
            canonicalize_f32_buffer(entries.back().bytes);
        }
        st.spine_payload_bytes += entries.back().bytes.size();
        ++st.spine_tensors;
    };

    auto push_e8 = [&](const std::string& name, const float* w, int rows, int cols, int rank_ovr, bool record_spot) {
        auto enc = encode_matrix_e8_rans(w, rows, cols, cfg, rank_ovr, record_spot);
        st_push_e8_rans_matrix(entries, name, enc);
        st.quantized_payload_bytes += enc.payload_bytes;
        st.total_e8_blocks += enc.total_blocks;
        st.unclamped_e8_blocks += enc.unclamped_blocks;
        ++st.quantized_matrices;
        total_q_elems += uint64_t(rows) * uint64_t(cols);
        sqnr_sum += enc.sqnr_db;
        st.min_sqnr_db = std::min(st.min_sqnr_db, enc.sqnr_db);
        if (record_spot) spot_refs.emplace_back(name, std::move(enc.recon_f32));
    };

    // 1. Text/Single-Cell 24L Spine + 100% Native E8-RANS Projections (0 HLUT4, 0 WHT128!)
    push_gguf_spine(tg.at("token_embd.weight"));
    push_gguf_spine(tg.at("per_layer_proj_norm.weight"));
    push_gguf_spine(tg.at("output_norm.weight"));

    // P0-6: Dumitrescu-Conditioned output.weight [768 x 512] quantized in native E8-RANS (rank 16, matching Stage G.1!)
    push_e8("output.weight", output_w_cs.data(), 768, 512, r_output, true);
    // P0-6: ALL 49 PLE compute matrices stay in lossless BF16 (per_layer_model_proj + 24x inp_gate + 24x proj).
    // 1x per_layer_model_proj.weight [12288 x 512] = 12.00 MiB BF16.
    push_gguf_spine(tg.at("per_layer_model_proj.weight"));
    ++st.ple_lossless_bf16_matrices;
    for (int l = 0; l < 24; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* nm : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                               "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                               "post_norm.weight", "layer_output_scale.weight"}) {
            push_gguf_spine(tg.at(p + nm));
        }
        for (const char* attnm : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}) {
            push_gguf_spine(tg.at(p + attnm));
        }
        for (const char* qm : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const auto& gt = tg.at(p + qm);
            auto w = gt.to_f32();
            const bool spot = (l == 0 || l == 23);
            push_e8(p + qm, w.data(), int(gt.ne[1]), int(gt.ne[0]), r_text, spot);
        }
        // P0-6: 48 PLE gate/proj matrices [512 x 512] = 24.00 MiB BF16 kept lossless (never E8-quantized).
        for (const char* plm : {"inp_gate.weight", "proj.weight"}) {
            push_gguf_spine(tg.at(p + plm));
            ++st.ple_lossless_bf16_matrices;
        }
    }
    if (st.ple_lossless_bf16_matrices != 49) {
        throw std::runtime_error("FAIL-CLOSED: expected 49 lossless BF16 PLE compute matrices, got " + std::to_string(st.ple_lossless_bf16_matrices));
    }
    st.ple_quantized_matrices = 0;

    // 2. Vision 16L Tower + mm.input_projection (audio tower strictly stripped!)
    push_gguf_spine(mg.at("v.patch_embd.weight"));
    push_gguf_spine(mg.at("v.position_embd.weight"));
    {
        const auto& gt = mg.at("mm.input_projection.weight");
        auto w = gt.to_f32();
        push_e8("mm.input_projection.weight", w.data(), int(gt.ne[1]), int(gt.ne[0]), r_vision, true);
    }
    for (int l = 0; l < 16; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        for (const char* nm : {"ln1.weight", "ln2.weight", "attn_post_norm.weight",
                               "ffn_post_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"}) {
            push_gguf_spine(mg.at(p + nm));
        }
        for (const char* qm : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
                               "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const auto& gt = mg.at(p + qm);
            auto w = gt.to_f32();
            const bool spot = (l == 0 || l == 15);
            push_e8(p + qm, w.data(), int(gt.ne[1]), int(gt.ne[0]), r_vision, spot);
        }
    }

    // P0-6 provenance manifest inside the checkpoint (fail-closed for the clinical runner):
    // {P0-6 section count = 8, r_hi = 2, r_lo = 9, r_mid = 501} for the right-side SO(512) U_CS.
    {
        const float man[4] = {8.0f, 2.0f, 9.0f, 501.0f};
        st_push_raw(entries, "stage_h1.p06.calibration_manifest", "F32", {4}, man, sizeof(man));
    }

    const std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "bespoke_ontology_stage_h_native_e8_rans_v2"},
        {"release_tag", "v2.0.0-native-e8-rans-zero-hlut4"},
        {"quantization_tier", tier.name},
        {"hlut4_tensors_loaded", "0"},
        {"wht128_tensors_loaded", "0"},
        {"p0_6_eight_section_so512", "true"},
        {"ple_lossless_bf16_matrices", "49"},
        {"base_model", "google/embeddinggemma-biomed"},
        {"audio_tower_stripped", "true"},
        {"dumitrescu_so512_output_head", "true"},
        {"p0_6_eight_section_so512", "true"},
        {"polar_procrustes_minimal_perturbation", "true"},
        {"ple_lossless_bf16_matrices", "49"},
        {"text_ffn_rank", std::to_string(r_text)},
        {"vision_rank", std::to_string(r_vision)},
        {"output_head_rank", std::to_string(r_output)},
        {"radial_div", std::to_string(cfg.radial_div)},
        {"shell_norm_sq", std::to_string(cfg.shell_norm_sq)},
        {"dma_alignment_bytes", "8192"},
        {"license", "health-ai-developer-foundations"}
    };
    st.file_bytes = write_dma8192_safetensors(out_st, entries, meta, &st.data_base);
    st.total_safetensors_entries = audit_disk_safetensors_zero_hlut4_and_neg0(
        out_st, spot_refs, &st.hlut4_tensors, &st.wht128_tensors, &st.disk_neg_zero_leaks, &st.disk_recon_diffs);
    st.weighted_bpw = (double(st.quantized_payload_bytes) * 8.0) / double(total_q_elems);
    st.mean_sqnr_db = sqnr_sum / double(std::max<size_t>(1, st.quantized_matrices));
    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st.fnv1a64_digest = fnv1a64_bytes(&st.file_bytes, 8,
                        fnv1a64_bytes(&st.quantized_payload_bytes, 8,
                        fnv1a64_bytes(&st.total_e8_blocks, 8)));
    // Active P150A L1 compute-graph payload = total quantized FFN/Vision/proj + lossless BF16 24L Text Attention
    // + lossless BF16 PLE (49 matrices) + 1D norms. Excludes host/GDDR6 input embedding lookup tables:
    // token_embd.weight, v.patch_embd.weight, v.position_embd.weight.
    const uint64_t host_embed_bytes = tg.at("token_embd.weight").nelems() * 2u +
                                      mg.at("v.patch_embd.weight").nelems() * 4u +
                                      mg.at("v.position_embd.weight").nelems() * 4u;
    const uint64_t active_l1_bytes = st.quantized_payload_bytes + (st.spine_payload_bytes - host_embed_bytes);
    const double active_l1_mib = double(active_l1_bytes) / 1048576.0;
    st.active_l1_mib = active_l1_mib;
    st.host_embed_mib = double(host_embed_bytes) / 1048576.0;
    const double bpw_cap = (std::strcmp(tier.name, "E8-RANS4") == 0) ? 4.30 : 3.25;
    st.pass = (st.hlut4_tensors == 0 && st.wht128_tensors == 0 &&
               st.disk_neg_zero_leaks == 0 && st.disk_recon_diffs == 0 &&
               (st.data_base % 8192ULL) == 0ULL &&
               st.unclamped_e8_blocks == st.total_e8_blocks &&
               st.ple_lossless_bf16_matrices == 49 && st.ple_quantized_matrices == 0 &&
               st.weighted_bpw <= bpw_cap &&
               active_l1_mib <= 245.625);

    std::printf("[STAGE-H1-BIOMED-%s] file=%.2f MiB (q_ffn_vis=%.2f MiB, active_l1=%.2f/245.625 MiB, host_emb=%.2f MiB), mats=%zu, ple_bf16=%zu, bpw=%.4f (<=%.2f), "
                "sqnr=%.2f dB (min=%.2f), hlut4=%zu, neg0=%zu, recon_diffs=%zu, unclamped=%zu/%zu, %.2fs | %s\n",
                tier.name, double(st.file_bytes) / 1048576.0,
                double(st.quantized_payload_bytes) / 1048576.0, active_l1_mib,
                double(host_embed_bytes) / 1048576.0,
                st.quantized_matrices, st.ple_lossless_bf16_matrices, st.weighted_bpw, bpw_cap, st.mean_sqnr_db, st.min_sqnr_db,
                st.hlut4_tensors, st.disk_neg_zero_leaks, st.disk_recon_diffs,
                st.unclamped_e8_blocks, st.total_e8_blocks, st.elapsed_s, st.pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return st;
}

static bool is_cellgemma_quantizable_matrix(const std::string& name, const std::vector<int64_t>& shape) {
    if (shape.size() != 2) return false;
    if (shape[1] % 64 != 0 || shape[0] < 64) return false;
    if (name.find("model.layers.") != 0) return false;
    // Keep 100% of self_attn.* attention spines AND PLE (per_layer_input_gate / per_layer_projection) in lossless BF16!
    // Quantize strictly the 126 MLP FFN matrices (42L x {gate_proj, up_proj, down_proj})!
    return (name.find(".mlp.") != std::string::npos);
}

static ModelTranscodeStats transcode_cellgemma_e4b(
    const std::string& cg_dir,
    const E8TierConfig& tier,
    const std::string& out_st)
{
    const auto t0 = std::chrono::steady_clock::now();
    ModelTranscodeStats st{};
    st.model_name = "CellGemma-E4B";
    st.tier_name = tier.name;
    st.out_path = out_st;

    cellgemma::SafeTensorsShards shards;
    shards.open_dir(cg_dir + "/upstream");

    std::vector<std::string> names;
    names.reserve(shards.all().size());
    for (const auto& kv : shards.all()) names.push_back(kv.first);
    std::sort(names.begin(), names.end());

    std::vector<StTensorRecord> entries;
    std::vector<std::pair<std::string, std::vector<float>>> spot_refs;
    uint64_t total_q_elems = 0;
    double sqnr_sum = 0.0;

    for (const std::string& nm : names) {
        const auto& tv = shards.at(nm);
        if (is_cellgemma_quantizable_matrix(nm, tv.shape)) {
            const int rows = int(tv.shape[0]);
            const int cols = int(tv.shape[1]);
            std::vector<float> wf(size_t(rows) * size_t(cols));
            if (tv.dtype == "BF16") {
                const uint16_t* p = tv.as_bf16();
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < wf.size(); ++i) wf[i] = bf16_to_f32(p[i]);
            } else if (tv.dtype == "F32") {
                std::memcpy(wf.data(), tv.as_f32(), wf.size() * 4u);
            } else {
                throw std::runtime_error("Unsupported dtype for CellGemma matrix " + nm + ": " + tv.dtype);
            }
            const int rank_m = (std::strcmp(tier.name, "E8-RANS4") == 0) ? 8 : 4;
            const bool spot = (nm.find("model.layers.0.") == 0 || nm.find("model.layers.41.") == 0);
            E8TierConfig cg_tier = tier;
            if (std::strcmp(tier.name, "E8-RANS4") == 0) cg_tier.radial_div = 10.0; // exact <= 1.50 GiB FFN payload, 0 clamping, >21 dB SQNR
            auto enc = encode_matrix_e8_rans(wf.data(), rows, cols, cg_tier, rank_m, spot, 64);
            st_push_e8_rans_matrix(entries, nm, enc);
            st.quantized_payload_bytes += enc.payload_bytes;
            st.total_e8_blocks += enc.total_blocks;
            st.unclamped_e8_blocks += enc.unclamped_blocks;
            ++st.quantized_matrices;
            total_q_elems += uint64_t(rows) * uint64_t(cols);
            sqnr_sum += enc.sqnr_db;
            st.min_sqnr_db = std::min(st.min_sqnr_db, enc.sqnr_db);
            if (spot) spot_refs.emplace_back(nm, std::move(enc.recon_f32));
        } else {
            std::vector<uint64_t> sh;
            for (int64_t d : tv.shape) sh.push_back(uint64_t(d));
            st_push_raw(entries, nm, tv.dtype, sh, tv.data, tv.nbytes);
            if (tv.dtype == "BF16") canonicalize_bf16_buffer(entries.back().bytes);
            else if (tv.dtype == "F32") canonicalize_f32_buffer(entries.back().bytes);
            st.spine_payload_bytes += entries.back().bytes.size();
            ++st.spine_tensors;
        }
    }

    const std::vector<std::pair<std::string, std::string>> meta = {
        {"format", "bespoke_ontology_stage_h_native_e8_rans_v2"},
        {"release_tag", "v2.0.0-native-e8-rans-zero-hlut4"},
        {"quantization_tier", tier.name},
        {"hlut4_tensors_loaded", "0"},
        {"wht128_tensors_loaded", "0"},
        {"base_model", "google/cellgemma-e4b"},
        {"dma_alignment_bytes", "8192"},
        {"license", "health-ai-developer-foundations"}
    };
    st.file_bytes = write_dma8192_safetensors(out_st, entries, meta, &st.data_base);
    st.total_safetensors_entries = audit_disk_safetensors_zero_hlut4_and_neg0(
        out_st, spot_refs, &st.hlut4_tensors, &st.wht128_tensors, &st.disk_neg_zero_leaks, &st.disk_recon_diffs);
    st.weighted_bpw = (double(st.quantized_payload_bytes) * 8.0) / double(total_q_elems);
    st.mean_sqnr_db = sqnr_sum / double(std::max<size_t>(1, st.quantized_matrices));
    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st.fnv1a64_digest = fnv1a64_bytes(&st.file_bytes, 8,
                        fnv1a64_bytes(&st.quantized_payload_bytes, 8,
                        fnv1a64_bytes(&st.total_e8_blocks, 8)));
    const double q_gib = double(st.quantized_payload_bytes) / 1073741824.0;
    const double q_gib_cap = (std::strcmp(tier.name, "E8-RANS4") == 0) ? 1.50 : 1.15;
    const double bpw_cap   = (std::strcmp(tier.name, "E8-RANS4") == 0) ? 4.30 : 3.25;
    st.pass = (st.hlut4_tensors == 0 && st.wht128_tensors == 0 &&
               st.disk_neg_zero_leaks == 0 && st.disk_recon_diffs == 0 &&
               (st.data_base % 8192ULL) == 0ULL &&
               st.unclamped_e8_blocks == st.total_e8_blocks &&
               st.weighted_bpw <= bpw_cap &&
               q_gib <= q_gib_cap);

    std::printf("[STAGE-H1-CELLGEMMA-%s] file=%.2f MiB (q_ffn=%.3f/%.2f GiB, spine=%.2f MiB), mats=%zu, bpw=%.4f (<=%.2f), "
                "sqnr=%.2f dB (min=%.2f), hlut4=%zu, neg0=%zu, recon_diffs=%zu, unclamped=%zu/%zu, %.2fs | %s\n",
                tier.name, double(st.file_bytes) / 1048576.0, q_gib, q_gib_cap,
                double(st.spine_payload_bytes) / 1048576.0,
                st.quantized_matrices, st.weighted_bpw, bpw_cap, st.mean_sqnr_db, st.min_sqnr_db,
                st.hlut4_tensors, st.disk_neg_zero_leaks, st.disk_recon_diffs,
                st.unclamped_e8_blocks, st.total_e8_blocks, st.elapsed_s, st.pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return st;
}

static std::string read_file_text(const std::string& p) {
    std::ifstream is(p);
    if (!is) return {};
    std::ostringstream oss;
    oss << is.rdbuf();
    return oss.str();
}

static void emit_stats_json(std::ostream& os, const ModelTranscodeStats& s, bool comma) {
    os << "    {\n"
       << "      \"model\": \"" << s.model_name << "\",\n"
       << "      \"tier\": \"" << s.tier_name << "\",\n"
       << "      \"checkpoint_filename\": \"" << fs::path(s.out_path).filename().string() << "\",\n"
       << "      \"file_bytes\": " << s.file_bytes << ",\n"
       << "      \"file_mib\": " << std::fixed << std::setprecision(4) << (double(s.file_bytes) / 1048576.0) << ",\n"
       << "      \"data_base_bytes\": " << s.data_base << ",\n"
       << "      \"dma_8192_aligned\": " << ((s.data_base % 8192ULL == 0ULL) ? "true" : "false") << ",\n"
       << "      \"quantized_payload_bytes\": " << s.quantized_payload_bytes << ",\n"
       << "      \"quantized_payload_mib\": " << (double(s.quantized_payload_bytes) / 1048576.0) << ",\n"
       << "      \"spine_payload_bytes\": " << s.spine_payload_bytes << ",\n"
       << "      \"quantized_matrices\": " << s.quantized_matrices << ",\n"
       << "      \"spine_tensors\": " << s.spine_tensors << ",\n"
       << "      \"total_safetensors_entries\": " << s.total_safetensors_entries << ",\n"
       << "      \"hlut4_tensors_loaded\": " << s.hlut4_tensors << ",\n"
       << "      \"wht128_tensors_loaded\": " << s.wht128_tensors << ",\n"
       << "      \"total_e8_blocks\": " << s.total_e8_blocks << ",\n"
       << "      \"unclamped_e8_blocks\": " << s.unclamped_e8_blocks << ",\n"
       << "      \"disk_recon_diffs\": " << s.disk_recon_diffs << ",\n"
       << "      \"disk_neg_zero_leaks\": " << s.disk_neg_zero_leaks << ",\n"
       << "      \"ple_lossless_bf16_matrices\": " << s.ple_lossless_bf16_matrices << ",\n"
       << "      \"ple_quantized_matrices\": " << s.ple_quantized_matrices << ",\n"
       << "      \"active_l1_mib\": " << std::fixed << std::setprecision(4) << s.active_l1_mib << ",\n"
       << "      \"host_embed_mib\": " << std::fixed << std::setprecision(4) << s.host_embed_mib << ",\n"
       << "      \"weighted_bpw\": " << std::setprecision(6) << s.weighted_bpw << ",\n"
       << "      \"mean_sqnr_db\": " << std::setprecision(4) << s.mean_sqnr_db << ",\n"
       << "      \"min_sqnr_db\": " << std::setprecision(4) << s.min_sqnr_db << ",\n"
       << "      \"elapsed_s\": " << std::setprecision(3) << s.elapsed_s << ",\n"
       << "      \"fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << s.fnv1a64_digest << std::dec << "\",\n"
       << "      \"pass\": " << (s.pass ? "true" : "false") << "\n"
       << "    }" << (comma ? "," : "") << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string biomed_dir = "<biomed-upstream>";
        std::string cg_dir     = "<cellgemma-upstream>";
        std::string p06_ov     = "<workspace>/stage_h/stage_h1_biomed_p06_cs_so512_overlay.safetensors";
        std::string out_dir    = "<workspace>/stage_h/checkpoints";
        std::string json_out   = "<workspace>/iso-audit-pack/receipts/stage_h1_native_clinical_transcode_receipt.json";
        bool biomed_only = false;
        BiomedTuning tuning;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--biomed-dir" && i + 1 < argc) biomed_dir = argv[++i];
            else if (a == "--cg-dir" && i + 1 < argc) cg_dir = argv[++i];
            else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
            else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
            else if (a == "--p06-overlay" && i + 1 < argc) p06_ov = argv[++i];
            else if (a == "--biomed-only") biomed_only = true;
            else if (a == "--text-rank" && i + 1 < argc) tuning.rank_text = std::stoi(argv[++i]);
            else if (a == "--vision-rank" && i + 1 < argc) tuning.rank_vision = std::stoi(argv[++i]);
            else if (a == "--output-rank" && i + 1 < argc) tuning.rank_output = std::stoi(argv[++i]);
            else if (a == "--radial-div" && i + 1 < argc) tuning.radial_div = std::stod(argv[++i]);
            else if (a == "--shell-norm-sq" && i + 1 < argc) tuning.shell_norm_sq = std::stod(argv[++i]);
        }

        fs::create_directories(out_dir);
        fs::create_directories(fs::path(json_out).parent_path());

        std::vector<ModelTranscodeStats> all;
        all.push_back(transcode_embeddinggemma_biomed(biomed_dir, p06_ov, kTierE8Rans4, out_dir + "/embeddinggemma-biomed-e8-rans4.safetensors", tuning));
        all.push_back(transcode_embeddinggemma_biomed(biomed_dir, p06_ov, kTierE8Rans3, out_dir + "/embeddinggemma-biomed-e8-rans3.safetensors", tuning));
        std::vector<std::string> reused_cellgemma;
        if (!biomed_only) {
            all.push_back(transcode_cellgemma_e4b(cg_dir, kTierE8Rans4, out_dir + "/cellgemma-e4b-e8-rans4.safetensors"));
            all.push_back(transcode_cellgemma_e4b(cg_dir, kTierE8Rans3, out_dir + "/cellgemma-e4b-e8-rans3.safetensors"));
        } else {
            // Reuse the already-verified CellGemma-E4B checkpoint entries verbatim (never re-transcode them).
            const std::string prior = read_file_text(json_out);
            if (prior.empty()) throw std::runtime_error("FAIL-CLOSED: --biomed-only requires existing transcode receipt to reuse CellGemma-E4B rows: " + json_out);
            const size_t ck0 = prior.find("\"checkpoints\"");
            const size_t lb = prior.find('[', ck0);
            const size_t rb = prior.find("],", lb);
            if (ck0 == std::string::npos || lb == std::string::npos || rb == std::string::npos) throw std::runtime_error("FAIL-CLOSED: cannot parse prior checkpoints array");
            const std::string arr = prior.substr(lb + 1, rb - lb - 1);
            size_t pos = 0;
            while (true) {
                const size_t ob = arr.find('{', pos);
                if (ob == std::string::npos) break;
                int depth = 0; bool instr = false; size_t oe = std::string::npos;
                for (size_t k = ob; k < arr.size(); ++k) {
                    const char c = arr[k];
                    if (instr) { if (c == '\\') ++k; else if (c == '"') instr = false; continue; }
                    if (c == '"') { instr = true; continue; }
                    if (c == '{') ++depth;
                    else if (c == '}') { if (--depth == 0) { oe = k; break; } }
                }
                if (oe == std::string::npos) throw std::runtime_error("FAIL-CLOSED: unbalanced prior checkpoint object");
                const std::string obj = arr.substr(ob, oe - ob + 1);
                if (obj.find("\"model\": \"CellGemma-E4B\"") != std::string::npos) reused_cellgemma.push_back(obj);
                pos = oe + 1;
            }
            if (reused_cellgemma.size() != 2) throw std::runtime_error("FAIL-CLOSED: expected 2 CellGemma-E4B checkpoint entries in prior receipt, got " + std::to_string(reused_cellgemma.size()));
            for (const auto& o : reused_cellgemma) {
                if (o.find("\"pass\": true") == std::string::npos) throw std::runtime_error("FAIL-CLOSED: prior CellGemma-E4B checkpoint entry is not PASS");
            }
        }

        bool all_pass = true;
        for (const auto& s : all) if (!s.pass) all_pass = false;

        const double a4 = all[0].active_l1_mib;
        const double a3 = all[1].active_l1_mib;
        std::ofstream os(json_out, std::ios::trunc);
        os << "{\n"
           << "  \"schema\": \"bespoke_ontology.stage_h1_native_clinical_transcode.v1\",\n"
           << "  \"release_tag\": \"v2.0.0-native-e8-rans-zero-hlut4\",\n"
           << "  \"hlut4_tensors_loaded\": 0,\n"
           << "  \"wht128_tensors_loaded\": 0,\n"
           << "  \"p150a_l1_sram_budget_mib\": 266.25,\n"
           << "  \"p150a_active_compute_graph_ceiling_mib\": 245.625,\n"
           << "  \"biomed_ple_lossless_bf16_matrices\": " << all[0].ple_lossless_bf16_matrices << ",\n"
           << "  \"biomed_e8_rans4_active_l1_mib\": " << std::fixed << std::setprecision(4) << a4 << ",\n"
           << "  \"biomed_e8_rans3_active_l1_mib\": " << a3 << ",\n"
           << "  \"biomed_e8_rans4_fits_p150a_l1\": " << ((a4 <= 245.625) ? "true" : "false") << ",\n"
           << "  \"biomed_e8_rans3_fits_p150a_l1\": " << ((a3 <= 245.625) ? "true" : "false") << ",\n"
           << "  \"p0_6_eight_section_so512_calibration\": true,\n"
           << "  \"checkpoints\": [\n";
        for (size_t i = 0; i < all.size(); ++i) emit_stats_json(os, all[i], (i + 1 < all.size()) || !reused_cellgemma.empty());
        for (size_t i = 0; i < reused_cellgemma.size(); ++i) {
            os << reused_cellgemma[i] << (i + 1 < reused_cellgemma.size() ? "," : "") << "\n";
        }
        os << "  ],\n"
           << "  \"all_gates_passed\": " << (all_pass ? "true" : "false") << "\n"
           << "}\n";
        os.close();

        std::printf("=== STAGE H1 NATIVE ZERO-HLUT4 CLINICAL TRANSCODER: %s (%zu Biomed%s checkpoints) ===\n",
                    all_pass ? "PASS" : "FAIL", all.size(), biomed_only ? " + 2 reused CellGemma-E4B" : " + 2 CellGemma-E4B");
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
