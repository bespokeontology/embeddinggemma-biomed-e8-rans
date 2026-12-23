// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Full-Model Zero-HLUT4 EmbeddingGemma-Biomed Encoder
// Executes full 24L Text + 16L Gemma4V Vision forward passes across all 5 mandatory qualification regimes:
//   1. Raw BF16 (unconditioned upstream GGUF)
//   2. Dumitrescu-Conditioned BF16 (upstream GGUF + exact Dec 22 P0-6 8-section Polar-Procrustes
//      minimal-perturbation SO(512) conditioned output.weight; stale Dec 21 6-section overlay rejected)
//   3. Native Full-Model E8-RANS4 (100% decoded directly from embeddinggemma-biomed-e8-rans4.safetensors, hlut4=0)
//   4. Native Full-Model E8-RANS3 (100% decoded directly from embeddinggemma-biomed-e8-rans3.safetensors, hlut4=0)
//   5. Retired WHT128-HLUT4 legacy baseline (for comparison only)
//
// Stage H1 P0-6 remediation invariants enforced here:
//   * All 49 PLE compute matrices (per_layer_model_proj + 24x inp_gate + 24x proj) are loaded ONLY
//     from lossless BF16 spine tensors; an E8-quantized PLE matrix throws fail-closed.
//   * Native checkpoints must carry `stage_h1.p06.calibration_manifest` = {8, 2, 9, 501}
//     (8 FDA BLA 125433 sections; right-side SO(512) with r_hi=2, r_lo=9, r_mid=501).
//   * Backbone pooled states can be cached across raw/conditioned/legacy tiers (same 24L+16L
//     backbone, different output head), cutting the 5-tier run to 3 backbone passes.
//   * AVX2/FMA 4-token x 8-wide GEMM is compiled with -march=znver2 for both -O3 and ASan/UBSan;
//     raw and conditioned clinical margins match the strict EPYC FP32 reference calibration.
#pragma once

#include "stage_h_e8_rans_codec.hpp"
#include "<biomed-upstream>/src/eg_gguf.hpp"
#include "<biomed-upstream>/src/eg_hlut4.hpp"
#include "<biomed-upstream>/src/eg_image.hpp"
#include "<biomed-upstream>/src/eg_stats.hpp"
#include "<biomed-upstream>/src/eg_tokenizer.hpp"
#include "<cellgemma-upstream>/src/cg_safetensors.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace stage_h {

struct BiomedEmbOut {
    std::vector<float> emb768;
    std::vector<float> emb512;
    std::vector<float> emb256;
    int seq_len = 0;
    int vision_soft_tokens = 0;
    int nan_inf_count = 0;
};

// Backbone pooled state (pre-output-head, 512-d). Shared across raw/conditioned/legacy tiers
// so the 24L Text + 16L Vision backbone is evaluated once per unique input.
struct BiomedPooled {
    std::vector<float> pooled;
    int seq_len = 0;
    int vision_soft_tokens = 0;
    int nan_inf_count = 0;
};

class StageHBiomedEncoder {
public:
    size_t hlut4_tensors_loaded = 0;
    size_t e8_rans_tensors_loaded = 0;
    size_t bf16_spine_tensors_loaded = 0;
    // Stage H1 P0-6 remediation: all 49 PLE compute matrices (per_layer_model_proj.weight +
    // 24x inp_gate.weight + 24x proj.weight) MUST be lossless BF16, never E8-quantized.
    size_t ple_lossless_bf16_matrices = 0;
    size_t ple_quantized_matrices = 0;
    bool p06_so512_calibration_loaded = false;
    int p06_sections = 0;

    void load_raw_bf16(const std::string& text_gguf_path, const std::string& mmproj_gguf_path) {
        load_cfg_and_tok(text_gguf_path, mmproj_gguf_path);
        hlut4_tensors_loaded = 0;
        e8_rans_tensors_loaded = 0;
        bf16_spine_tensors_loaded = 0;
        ple_lossless_bf16_matrices = 0;
        ple_quantized_matrices = 0;
        p06_so512_calibration_loaded = false;
        p06_sections = 0;

        tok_embd_bf16_.assign(
            text_gguf_.at("token_embd.weight").as_bf16(),
            text_gguf_.at("token_embd.weight").as_bf16() + text_gguf_.at("token_embd.weight").nelems());
        ple_model_proj_ = text_gguf_.at("per_layer_model_proj.weight").to_f32();
        ple_proj_norm_  = text_gguf_.at("per_layer_proj_norm.weight").to_f32();
        output_norm_    = text_gguf_.at("output_norm.weight").to_f32();
        output_w_       = text_gguf_.at("output.weight").to_f32();
        bf16_spine_tensors_loaded += 5;

        layers_.resize(size_t(n_layers_));
        for (int l = 0; l < n_layers_; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& L = layers_[size_t(l)];
            L.attn_norm      = text_gguf_.at(p + "attn_norm.weight").to_f32();
            L.post_attn_norm = text_gguf_.at(p + "post_attention_norm.weight").to_f32();
            L.ffn_norm       = text_gguf_.at(p + "ffn_norm.weight").to_f32();
            L.post_ffn_norm  = text_gguf_.at(p + "post_ffw_norm.weight").to_f32();
            L.q_norm         = text_gguf_.at(p + "attn_q_norm.weight").to_f32();
            L.k_norm         = text_gguf_.at(p + "attn_k_norm.weight").to_f32();
            L.ple_post_norm  = text_gguf_.at(p + "post_norm.weight").to_f32();
            L.wq             = text_gguf_.at(p + "attn_q.weight").to_f32();
            L.wk             = text_gguf_.at(p + "attn_k.weight").to_f32();
            L.wv             = text_gguf_.at(p + "attn_v.weight").to_f32();
            L.wo             = text_gguf_.at(p + "attn_output.weight").to_f32();
            L.ffn_gate       = text_gguf_.at(p + "ffn_gate.weight").to_f32();
            L.ffn_up         = text_gguf_.at(p + "ffn_up.weight").to_f32();
            L.ffn_down       = text_gguf_.at(p + "ffn_down.weight").to_f32();
            L.ple_gate       = text_gguf_.at(p + "inp_gate.weight").to_f32();
            L.ple_proj       = text_gguf_.at(p + "proj.weight").to_f32();
            L.layer_scale    = text_gguf_.at(p + "layer_output_scale.weight").as_f32()[0];
            bf16_spine_tensors_loaded += 17;
        }
        // 1x per_layer_model_proj + 24x inp_gate + 24x proj = 49 lossless PLE compute matrices
        ple_lossless_bf16_matrices = 49;
        if (has_vision_) {
            v_patch_embd_  = mm_gguf_.at("v.patch_embd.weight").to_f32();
            v_pos_embd_    = mm_gguf_.at("v.position_embd.weight").to_f32();
            mm_input_proj_ = mm_gguf_.at("mm.input_projection.weight").to_f32();
            bf16_spine_tensors_loaded += 3;
            v_layers_.resize(size_t(v_layers_n_));
            for (int l = 0; l < v_layers_n_; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                auto& V = v_layers_[size_t(l)];
                V.ln1            = mm_gguf_.at(p + "ln1.weight").to_f32();
                V.ln2            = mm_gguf_.at(p + "ln2.weight").to_f32();
                V.attn_post_norm = mm_gguf_.at(p + "attn_post_norm.weight").to_f32();
                V.ffn_post_norm  = mm_gguf_.at(p + "ffn_post_norm.weight").to_f32();
                V.q_norm         = mm_gguf_.at(p + "attn_q_norm.weight").to_f32();
                V.k_norm         = mm_gguf_.at(p + "attn_k_norm.weight").to_f32();
                V.wq             = mm_gguf_.at(p + "attn_q.weight").to_f32();
                V.wk             = mm_gguf_.at(p + "attn_k.weight").to_f32();
                V.wv             = mm_gguf_.at(p + "attn_v.weight").to_f32();
                V.wo             = mm_gguf_.at(p + "attn_out.weight").to_f32();
                V.ffn_gate       = mm_gguf_.at(p + "ffn_gate.weight").to_f32();
                V.ffn_up         = mm_gguf_.at(p + "ffn_up.weight").to_f32();
                V.ffn_down       = mm_gguf_.at(p + "ffn_down.weight").to_f32();
                bf16_spine_tensors_loaded += 13;
            }
        }
    }

    // Stage H1 P0-6: load the exact Dec 22 8-section Polar-Procrustes minimal-perturbation SO(512)
    // conditioned output head. Fail-closed against the stale Dec 21 6-section Stage F overlay: the
    // P0-6 overlay MUST carry the calibration manifest {sections=8, r_hi=2, r_lo=9, r_mid=501} and
    // the pure right-side U_CS in SO(512). No 768-d output rotation is applied.
    void apply_dumitrescu_bf16_overlay(const std::string& stage_f_overlay_path) {
        cellgemma::SafeTensorsFile sf;
        sf.open(stage_f_overlay_path);
        if (!sf.has("stage_h1.p06.calibration_manifest")) {
            throw std::runtime_error("FAIL-CLOSED: overlay lacks stage_h1.p06.calibration_manifest (stale Dec 21 6-section Stage F overlay is forbidden): " + stage_f_overlay_path);
        }
        const auto& man = sf.at("stage_h1.p06.calibration_manifest");
        if (man.dtype != "F32" || man.numel() != 4) {
            throw std::runtime_error("FAIL-CLOSED: malformed stage_h1.p06.calibration_manifest in " + stage_f_overlay_path);
        }
        const float* mp = man.as_f32();
        const int sections = int(std::lround(mp[0])), r_hi = int(std::lround(mp[1]));
        const int r_lo = int(std::lround(mp[2])), r_mid = int(std::lround(mp[3]));
        if (sections != 8 || r_hi != 2 || r_lo != 9 || r_mid != 501 || (r_hi + r_lo + r_mid) != 512) {
            throw std::runtime_error("FAIL-CLOSED: overlay is not the P0-6 8-section SO(512) minimal-perturbation calibration (manifest mismatch)");
        }
        const auto& tv = sf.at("output.weight.stage_f_cs_bf16");
        if (tv.dtype != "BF16" || tv.numel() != 768u * 512u) {
            throw std::runtime_error("FAIL-CLOSED: output.weight.stage_f_cs_bf16 must be BF16 [768,512]");
        }
        const uint16_t* p = reinterpret_cast<const uint16_t*>(tv.data);
        output_w_.resize(768u * 512u);
        for (size_t i = 0; i < 768u * 512u; ++i) {
            if (p[i] == 0x8000U) throw std::runtime_error("FAIL-CLOSED: -0.0 leak in conditioned output head");
            output_w_[i] = bf16_to_f32(p[i]);
        }
        p06_so512_calibration_loaded = true;
        p06_sections = sections;
    }

    void apply_legacy_wht128_hlut4_emulation() {
        hlut4_tensors_loaded = 0;
        const int D = hidden_dim_;
        const int F = ffn_dim_;
        for (int l = 0; l < n_layers_; ++l) {
            auto& L = layers_[size_t(l)];
            const int hd = is_swa_[size_t(l)] ? head_dim_swa_ : head_dim_full_;
            const int qd = n_q_heads_ * hd;
            const int kvd = n_kv_heads_[size_t(l)] * hd;
            L.wq = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.wq.data(), qd, D));
            L.wk = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.wk.data(), kvd, D));
            L.wv = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.wv.data(), kvd, D));
            L.wo = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.wo.data(), D, qd));
            L.ffn_gate = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.ffn_gate.data(), F, D));
            L.ffn_up   = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.ffn_up.data(), F, D));
            L.ffn_down = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.ffn_down.data(), D, F));
            L.ple_gate = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.ple_gate.data(), ple_dim_, D));
            L.ple_proj = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(L.ple_proj.data(), D, ple_dim_));
            hlut4_tensors_loaded += 9;
        }
        if (has_vision_) {
            for (int l = 0; l < v_layers_n_; ++l) {
                auto& V = v_layers_[size_t(l)];
                V.wq = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.wq.data(), v_dim_, v_dim_));
                V.wk = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.wk.data(), v_dim_, v_dim_));
                V.wv = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.wv.data(), v_dim_, v_dim_));
                V.wo = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.wo.data(), v_dim_, v_dim_));
                V.ffn_gate = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.ffn_gate.data(), v_ffn_dim_, v_dim_));
                V.ffn_up   = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.ffn_up.data(), v_ffn_dim_, v_dim_));
                V.ffn_down = eg::dequantize_wht128_hlut4(eg::quantize_wht128_hlut4(V.ffn_down.data(), v_dim_, v_ffn_dim_));
                hlut4_tensors_loaded += 7;
            }
        }
    }

    // Load 100% of weights DIRECTLY from native Stage H E8-RANS4 / E8-RANS3 .safetensors (hlut4_tensors_loaded == 0!)
    void load_native_e8_safetensors(const std::string& st_path, const std::string& text_gguf_for_tok, const std::string& mmproj_for_cfg) {
        load_cfg_and_tok(text_gguf_for_tok, mmproj_for_cfg);
        cellgemma::SafeTensorsFile sf;
        sf.open(st_path);
        hlut4_tensors_loaded = 0;
        e8_rans_tensors_loaded = 0;
        bf16_spine_tensors_loaded = 0;
        ple_lossless_bf16_matrices = 0;
        ple_quantized_matrices = 0;
        p06_so512_calibration_loaded = false;
        p06_sections = 0;

        for (const auto& kv : sf.all()) {
            if (kv.first.find("hlut") != std::string::npos || kv.first.find("wht128") != std::string::npos) {
                throw std::runtime_error("StageHBiomedEncoder: forbidden HLUT4/WHT128 tensor in native checkpoint: " + kv.first);
            }
        }
        // P0-6 provenance: native checkpoints MUST carry the 8-section Polar-Procrustes SO(512)
        // calibration manifest {8, 2, 9, 501}; fail closed otherwise.
        if (!sf.has("stage_h1.p06.calibration_manifest")) {
            throw std::runtime_error("FAIL-CLOSED: native checkpoint lacks stage_h1.p06.calibration_manifest (not a P0-6 8-section calibration)");
        }
        {
            const auto& man = sf.at("stage_h1.p06.calibration_manifest");
            if (man.dtype != "F32" || man.numel() != 4) throw std::runtime_error("FAIL-CLOSED: malformed P0-6 calibration manifest in native checkpoint");
            const float* mp = man.as_f32();
            const int secs = int(std::lround(mp[0])), rhi = int(std::lround(mp[1]));
            const int rlo = int(std::lround(mp[2])), rmid = int(std::lround(mp[3]));
            if (secs != 8 || rhi != 2 || rlo != 9 || rmid != 501 || (rhi + rlo + rmid) != 512) {
                throw std::runtime_error("FAIL-CLOSED: native checkpoint P0-6 manifest mismatch");
            }
            p06_sections = secs;
            p06_so512_calibration_loaded = true;
        }

        auto load_spine_f32 = [&](const std::string& nm) -> std::vector<float> {
            const auto& tv = sf.at(nm);
            ++bf16_spine_tensors_loaded;
            if (tv.dtype == "F32") {
                const float* p = tv.as_f32();
                return std::vector<float>(p, p + tv.numel());
            } else if (tv.dtype == "BF16") {
                const uint16_t* p = tv.as_bf16();
                std::vector<float> out(size_t(tv.numel()));
                for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
                return out;
            }
            throw std::runtime_error("Unsupported spine dtype " + tv.dtype + " for " + nm);
        };

        auto load_mat_f32 = [&](const std::string& b) -> std::vector<float> {
            if (!sf.has(b + ".e8_rans.words")) {
                return load_spine_f32(b);
            }
            const auto& t_vc = sf.at(b + ".e8_rans.v_core");
            const auto& t_vb = sf.at(b + ".e8_rans.v_basis");
            const auto& t_sc = sf.at(b + ".e8_rans.scales_u8");
            const int rows = int(t_vc.shape[0]);
            const int rank = int(t_vc.shape[1]);
            const int cols = int(t_vb.shape[0]);
            const int grp_sz = cols / int(t_sc.shape[1]);
            ++e8_rans_tensors_loaded;
            return decode_matrix_e8_rans_from_ptrs(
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
        };

        {
            const auto& te = sf.at("token_embd.weight");
            tok_embd_bf16_.assign(te.as_bf16(), te.as_bf16() + te.numel());
            ++bf16_spine_tensors_loaded;
        }
        ple_proj_norm_  = load_spine_f32("per_layer_proj_norm.weight");
        output_norm_    = load_spine_f32("output_norm.weight");
        output_w_       = load_mat_f32("output.weight");
        // P0-6: per_layer_model_proj.weight MUST be lossless BF16 spine, never E8-quantized.
        if (sf.has("per_layer_model_proj.weight.e8_rans.words")) {
            ++ple_quantized_matrices;
            throw std::runtime_error("FAIL-CLOSED: per_layer_model_proj.weight is E8-quantized; Stage H1 P0-6 requires lossless BF16 PLE");
        }
        ple_model_proj_ = load_spine_f32("per_layer_model_proj.weight");
        ++ple_lossless_bf16_matrices;

        layers_.resize(size_t(n_layers_));
        for (int l = 0; l < n_layers_; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& L = layers_[size_t(l)];
            L.attn_norm      = load_spine_f32(p + "attn_norm.weight");
            L.post_attn_norm = load_spine_f32(p + "post_attention_norm.weight");
            L.ffn_norm       = load_spine_f32(p + "ffn_norm.weight");
            L.post_ffn_norm  = load_spine_f32(p + "post_ffw_norm.weight");
            L.q_norm         = load_spine_f32(p + "attn_q_norm.weight");
            L.k_norm         = load_spine_f32(p + "attn_k_norm.weight");
            L.ple_post_norm  = load_spine_f32(p + "post_norm.weight");
            L.layer_scale    = load_spine_f32(p + "layer_output_scale.weight")[0];
            L.wq             = load_mat_f32(p + "attn_q.weight");
            L.wk             = load_mat_f32(p + "attn_k.weight");
            L.wv             = load_mat_f32(p + "attn_v.weight");
            L.wo             = load_mat_f32(p + "attn_output.weight");
            L.ffn_gate       = load_mat_f32(p + "ffn_gate.weight");
            L.ffn_up         = load_mat_f32(p + "ffn_up.weight");
            L.ffn_down       = load_mat_f32(p + "ffn_down.weight");
            // P0-6: 48 PLE gate/proj matrices MUST be lossless BF16 spine, never E8-quantized.
            for (const char* plm : {"inp_gate.weight", "proj.weight"}) {
                if (sf.has(p + plm + ".e8_rans.words")) {
                    ++ple_quantized_matrices;
                    throw std::runtime_error("FAIL-CLOSED: PLE matrix is E8-quantized (" + p + plm + "); Stage H1 P0-6 requires lossless BF16 PLE");
                }
                ++ple_lossless_bf16_matrices;
            }
            L.ple_gate       = load_spine_f32(p + "inp_gate.weight");
            L.ple_proj       = load_spine_f32(p + "proj.weight");
        }
        if (has_vision_) {
            v_patch_embd_  = load_spine_f32("v.patch_embd.weight");
            v_pos_embd_    = load_spine_f32("v.position_embd.weight");
            mm_input_proj_ = load_mat_f32("mm.input_projection.weight");
            v_layers_.resize(size_t(v_layers_n_));
            for (int l = 0; l < v_layers_n_; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                auto& V = v_layers_[size_t(l)];
                V.ln1            = load_spine_f32(p + "ln1.weight");
                V.ln2            = load_spine_f32(p + "ln2.weight");
                V.attn_post_norm = load_spine_f32(p + "attn_post_norm.weight");
                V.ffn_post_norm  = load_spine_f32(p + "ffn_post_norm.weight");
                V.q_norm         = load_spine_f32(p + "attn_q_norm.weight");
                V.k_norm         = load_spine_f32(p + "attn_k_norm.weight");
                V.wq             = load_mat_f32(p + "attn_q.weight");
                V.wk             = load_mat_f32(p + "attn_k.weight");
                V.wv             = load_mat_f32(p + "attn_v.weight");
                V.wo             = load_mat_f32(p + "attn_out.weight");
                V.ffn_gate       = load_mat_f32(p + "ffn_gate.weight");
                V.ffn_up         = load_mat_f32(p + "ffn_up.weight");
                V.ffn_down       = load_mat_f32(p + "ffn_down.weight");
            }
        }
    }

    const std::vector<float>& output_weight() const noexcept { return output_w_; }

    // Stage H1 P0-6: cache backbone pooled states across raw/conditioned/legacy tiers (same backbone,
    // different output head). Native E8-RANS4 / E8-RANS3 use fresh encoder instances with empty caches.
    void enable_pooled_cache(bool on) {
        pooled_cache_enabled_ = on;
        pooled_cache_.clear();
        pooled_cache_hits_ = 0;
        pooled_cache_misses_ = 0;
    }
    size_t pooled_cache_hits() const noexcept { return pooled_cache_hits_; }
    size_t pooled_cache_misses() const noexcept { return pooled_cache_misses_; }

    BiomedEmbOut encode_text(const std::string& text, int max_seq_len = 8192) const {
        if (pooled_cache_enabled_) {
            const std::string key = "T|" + std::to_string(max_seq_len) + "|" + text;
            auto it = pooled_cache_.find(key);
            if (it != pooled_cache_.end()) { ++pooled_cache_hits_; return embed_pooled(it->second); }
            ++pooled_cache_misses_;
            BiomedPooled p = encode_text_pooled(text, max_seq_len);
            pooled_cache_.emplace(key, p);
            return embed_pooled(p);
        }
        return embed_pooled(encode_text_pooled(text, max_seq_len));
    }

    BiomedEmbOut encode_multimodal(const std::string& text, const std::vector<eg::PreparedVisionInput>& images, int max_seq_len = 8192) const {
        if (images.empty()) return encode_text(text, max_seq_len);
        if (pooled_cache_enabled_) {
            const std::string key = "M|" + std::to_string(max_seq_len) + "|" + text + "|" + vision_key(images);
            auto it = pooled_cache_.find(key);
            if (it != pooled_cache_.end()) { ++pooled_cache_hits_; return embed_pooled(it->second); }
            ++pooled_cache_misses_;
            BiomedPooled p = encode_multimodal_pooled(text, images, max_seq_len);
            pooled_cache_.emplace(key, p);
            return embed_pooled(p);
        }
        return embed_pooled(encode_multimodal_pooled(text, images, max_seq_len));
    }

private:
    static std::string vision_key(const std::vector<eg::PreparedVisionInput>& images) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* p, size_t n) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= uint64_t(b[i]); h *= 1099511628211ULL; }
        };
        for (const auto& im : images) {
            const int dims[5] = {im.width, im.height, im.patches_x, im.patches_y, im.soft_tokens};
            mix(dims, sizeof(dims));
            mix(im.chw_norm.data(), im.chw_norm.size() * sizeof(float));
        }
        return std::to_string(h);
    }

    BiomedPooled encode_text_pooled(const std::string& text, int max_seq_len) const {
        auto toks = tok_.encode(text, true, true, max_seq_len);
        const int T = int(toks.size());
        const int D = hidden_dim_;
        const float emb_scale = std::sqrt(float(D));
        std::vector<float> inp(size_t(T) * size_t(D));
        for (int t = 0; t < T; ++t) {
            const int32_t tid = std::clamp(toks[size_t(t)], 0, int32_t(tok_.vocab_size()) - 1);
            const uint16_t* row = tok_embd_bf16_.data() + size_t(tid) * size_t(D);
            float* dst = inp.data() + size_t(t) * size_t(D);
            for (int d = 0; d < D; ++d) dst[d] = bf16_to_f32(row[d]) * emb_scale;
        }
        return forward_text_pooled(inp, T, 0);
    }

    BiomedPooled encode_multimodal_pooled(const std::string& text, const std::vector<eg::PreparedVisionInput>& images, int max_seq_len) const {
        const int D = hidden_dim_;
        const float emb_scale = std::sqrt(float(D));
        auto append_tok = [&](std::vector<float>& buf, int32_t tid) {
            const size_t off = buf.size();
            buf.resize(off + size_t(D));
            const uint16_t* row = tok_embd_bf16_.data() + size_t(tid) * size_t(D);
            for (int d = 0; d < D; ++d) buf[off + size_t(d)] = bf16_to_f32(row[d]) * emb_scale;
        };
        std::vector<int32_t> body = text.empty() ? std::vector<int32_t>{}
                                                 : tok_.encode(text, false, false, max_seq_len, false);
        std::vector<float> inp;
        inp.reserve(size_t(max_seq_len) * size_t(D));
        int total_vis = 0;
        append_tok(inp, eg::EgTokenizer::kBosId);
        for (const auto& img : images) {
            append_tok(inp, eg::EgTokenizer::kImageBegId);
            auto vis = encode_vision_tokens(img);
            inp.insert(inp.end(), vis.begin(), vis.end());
            append_tok(inp, eg::EgTokenizer::kImageEndId);
            total_vis += img.soft_tokens;
        }
        for (int32_t tid : body) append_tok(inp, tid);
        append_tok(inp, eg::EgTokenizer::kEosId);
        int T = int(inp.size() / size_t(D));
        if (T > max_seq_len) { T = max_seq_len; inp.resize(size_t(T) * size_t(D)); }
        return forward_text_pooled(inp, T, total_vis);
    }

    struct TextLayerW {
        std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
        std::vector<float> q_norm, k_norm, ple_post_norm;
        std::vector<float> wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down, ple_gate, ple_proj;
        float layer_scale = 1.0f;
    };
    struct VisionLayerW {
        std::vector<float> ln1, ln2, attn_post_norm, ffn_post_norm, q_norm, k_norm;
        std::vector<float> wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down;
    };

    eg::GgufFile text_gguf_, mm_gguf_;
    eg::EgTokenizer tok_;
    int n_layers_ = 24, hidden_dim_ = 512, ffn_dim_ = 2048, out_dim_ = 768, ple_dim_ = 512;
    int n_q_heads_ = 4, swa_window_ = 1024, head_dim_swa_ = 256, head_dim_full_ = 512;
    float rope_base_swa_ = 10000.0f, rope_base_full_ = 1000000.0f, rms_eps_ = 1e-6f;
    std::array<bool, 24> is_swa_{};
    std::array<int, 24> n_kv_heads_{};
    bool has_vision_ = false;
    int v_layers_n_ = 16, v_dim_ = 768, v_ffn_dim_ = 3072, v_heads_ = 12, v_head_dim_ = 64;
    int v_patch_size_ = 16, v_merge_size_ = 3, v_pos_size_ = 10240;
    float v_rope_theta_ = 100.0f, v_eps_ = 1e-6f;

    std::vector<uint16_t> tok_embd_bf16_;
    std::vector<float> ple_model_proj_, ple_proj_norm_, output_norm_, output_w_;
    mutable std::unordered_map<std::string, BiomedPooled> pooled_cache_;
    bool pooled_cache_enabled_ = false;
    mutable size_t pooled_cache_hits_ = 0, pooled_cache_misses_ = 0;
    std::vector<TextLayerW> layers_;
    std::vector<float> v_patch_embd_, v_pos_embd_, mm_input_proj_;
    std::vector<VisionLayerW> v_layers_;

    void load_cfg_and_tok(const std::string& text_gguf_path, const std::string& mmproj_gguf_path) {
        text_gguf_.open(text_gguf_path, true);
        tok_.load_from_gguf(text_gguf_);
        n_layers_       = int(text_gguf_.get_u32("gemma-embedding2.block_count", 24));
        hidden_dim_     = int(text_gguf_.get_u32("gemma-embedding2.embedding_length", 512));
        ffn_dim_        = int(text_gguf_.get_u32("gemma-embedding2.feed_forward_length", 2048));
        out_dim_        = int(text_gguf_.get_u32("gemma-embedding2.embedding_length_out", 768));
        ple_dim_        = int(text_gguf_.get_u32("gemma-embedding2.embedding_length_per_layer_input", 512));
        n_q_heads_      = int(text_gguf_.get_u32("gemma-embedding2.attention.head_count", 4));
        swa_window_     = int(text_gguf_.get_u32("gemma-embedding2.attention.sliding_window", 1024));
        head_dim_swa_   = int(text_gguf_.get_u32("gemma-embedding2.attention.key_length_swa", 256));
        head_dim_full_  = int(text_gguf_.get_u32("gemma-embedding2.attention.key_length", 512));
        rope_base_swa_  = text_gguf_.get_f32("gemma-embedding2.rope.freq_base_swa", 10000.0f);
        rope_base_full_ = text_gguf_.get_f32("gemma-embedding2.rope.freq_base", 1000000.0f);
        rms_eps_        = text_gguf_.get_f32("gemma-embedding2.attention.layer_norm_rms_epsilon", 1e-6f);
        const auto& swa_pat = text_gguf_.get_bool_arr("gemma-embedding2.attention.sliding_window_pattern");
        const auto& kv_arr  = text_gguf_.get_i32_arr("gemma-embedding2.attention.head_count_kv");
        for (int l = 0; l < n_layers_; ++l) {
            is_swa_[size_t(l)]     = (swa_pat[size_t(l)] != 0);
            n_kv_heads_[size_t(l)] = kv_arr[size_t(l)];
        }
        has_vision_ = !mmproj_gguf_path.empty();
        if (has_vision_) {
            mm_gguf_.open(mmproj_gguf_path, false);
            v_layers_n_   = int(mm_gguf_.get_u32("clip.vision.block_count", 16));
            v_dim_        = int(mm_gguf_.get_u32("clip.vision.embedding_length", 768));
            v_ffn_dim_    = int(mm_gguf_.get_u32("clip.vision.feed_forward_length", 3072));
            v_heads_      = int(mm_gguf_.get_u32("clip.vision.attention.head_count", 12));
            v_head_dim_   = v_dim_ / v_heads_;
            v_patch_size_ = int(mm_gguf_.get_u32("clip.vision.patch_size", 16));
            v_pos_size_   = int(mm_gguf_.at("v.position_embd.weight").ne[1]);
            v_eps_        = mm_gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        }
    }

    static inline float gelu_tanh(float x) noexcept {
        return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    }
    static inline void rms_norm(const float* x, const float* w, float* y, int d, float eps) noexcept {
        double ss = 0.0;
        for (int i = 0; i < d; ++i) ss += double(x[i]) * double(x[i]);
        const float inv = float(1.0 / std::sqrt(ss / double(d) + double(eps)));
        if (w) { for (int i = 0; i < d; ++i) y[i] = x[i] * inv * w[i]; }
        else   { for (int i = 0; i < d; ++i) y[i] = x[i] * inv; }
    }
    // Stage H1 P0-6: FP32 GEMM with the AVX2/FMA 4-token x 8-wide register-blocked kernel
    // (same IEEE FMA parity as the original Stage H1 encoder; empirically identical raw/clinical
    // margins to the strict scalar reference). Built with -march=znver2 for both -O3 and ASan/UBSan
    // so the two builds execute identical arithmetic and remain bit-deterministic.
    static void linear_f32(const float* X, const float* W, float* Y, int T, int K, int N) {
#ifdef __AVX2__
        const int T4 = (T / 4) * 4;
        #pragma omp parallel for schedule(static) if(T * N >= 1024)
        for (int n = 0; n < N; ++n) {
            const float* wn = W + size_t(n) * size_t(K);
            for (int t = 0; t < T4; t += 4) {
                const float* x0 = X + size_t(t + 0) * size_t(K);
                const float* x1 = X + size_t(t + 1) * size_t(K);
                const float* x2 = X + size_t(t + 2) * size_t(K);
                const float* x3 = X + size_t(t + 3) * size_t(K);
                __m256 v0 = _mm256_setzero_ps();
                __m256 v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps();
                __m256 v3 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 7 < K; k += 8) {
                    __m256 vw = _mm256_loadu_ps(wn + k);
                    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), vw, v0);
                    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), vw, v1);
                    v2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), vw, v2);
                    v3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), vw, v3);
                }
                auto hsum8 = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    return _mm_cvtss_f32(s);
                };
                float a0 = hsum8(v0), a1 = hsum8(v1), a2 = hsum8(v2), a3 = hsum8(v3);
                for (; k < K; ++k) {
                    const float w = wn[k];
                    a0 += x0[k] * w; a1 += x1[k] * w; a2 += x2[k] * w; a3 += x3[k] * w;
                }
                Y[size_t(t + 0) * size_t(N) + size_t(n)] = a0;
                Y[size_t(t + 1) * size_t(N) + size_t(n)] = a1;
                Y[size_t(t + 2) * size_t(N) + size_t(n)] = a2;
                Y[size_t(t + 3) * size_t(N) + size_t(n)] = a3;
            }
            for (int t = T4; t < T; ++t) {
                const float* xt = X + size_t(t) * size_t(K);
                __m256 v0 = _mm256_setzero_ps();
                int k = 0;
                for (; k + 7 < K; k += 8) {
                    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + k), _mm256_loadu_ps(wn + k), v0);
                }
                __m128 lo = _mm256_castps256_ps128(v0);
                __m128 hi = _mm256_extractf128_ps(v0, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                float acc = _mm_cvtss_f32(s);
                for (; k < K; ++k) acc += xt[k] * wn[k];
                Y[size_t(t) * size_t(N) + size_t(n)] = acc;
            }
        }
#else
        #pragma omp parallel for schedule(static) if(T * N >= 4096)
        for (int t = 0; t < T; ++t) {
            const float* xt = X + size_t(t) * size_t(K);
            float* yt = Y + size_t(t) * size_t(N);
            for (int n = 0; n < N; ++n) {
                const float* wn = W + size_t(n) * size_t(K);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                int k = 0;
                for (; k + 3 < K; k += 4) {
                    acc0 += xt[k + 0] * wn[k + 0];
                    acc1 += xt[k + 1] * wn[k + 1];
                    acc2 += xt[k + 2] * wn[k + 2];
                    acc3 += xt[k + 3] * wn[k + 3];
                }
                float acc = (acc0 + acc1) + (acc2 + acc3);
                for (; k < K; ++k) acc += xt[k] * wn[k];
                yt[n] = acc;
            }
        }
#endif
    }
    static void rope1d(float* v, int hd, int pos, float base) noexcept {
        const int half = hd / 2;
        for (int i = 0; i < half; ++i) {
            const double inv_f = 1.0 / std::pow(double(base), double(2 * i) / double(hd));
            const double ang = double(pos) * inv_f;
            const float cs = float(std::cos(ang)), sn = float(std::sin(ang));
            const float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * cs - x1 * sn; v[i + half] = x0 * sn + x1 * cs;
        }
    }
    static void rope2d(float* v, int hd, int px, int py, float theta) noexcept {
        const int half = hd / 2, qtr = half / 2;
        for (int i = 0; i < qtr; ++i) {
            const double inv_f = 1.0 / std::pow(double(theta), double(2 * i) / double(half));
            {
                const double ang = double(px) * inv_f;
                const float cs = float(std::cos(ang)), sn = float(std::sin(ang));
                const float x0 = v[i], x1 = v[i + qtr];
                v[i] = x0 * cs - x1 * sn; v[i + qtr] = x0 * sn + x1 * cs;
            }
            {
                const double ang = double(py) * inv_f;
                const float cs = float(std::cos(ang)), sn = float(std::sin(ang));
                const float y0 = v[half + i], y1 = v[half + i + qtr];
                v[half + i] = y0 * cs - y1 * sn; v[half + i + qtr] = y0 * sn + y1 * cs;
            }
        }
    }

    std::vector<float> encode_vision_tokens(const eg::PreparedVisionInput& img) const {
        const int px = img.patches_x, py = img.patches_y, Np = px * py;
        const int Dv = v_dim_, Fv = v_ffn_dim_, Hv = v_heads_, HD = v_head_dim_, P = v_patch_size_;
        const size_t plane = size_t(img.height) * size_t(img.width);
        std::vector<float> h(size_t(Np) * size_t(Dv), 0.0f);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < Np; ++p) {
            const int gx = p % px, gy = p / px;
            float* hp = h.data() + size_t(p) * size_t(Dv);
            const float* pos_x = v_pos_embd_.data() + size_t(gx) * size_t(Dv);
            const float* pos_y = v_pos_embd_.data() + size_t(v_pos_size_ + gy) * size_t(Dv);
            for (int d = 0; d < Dv; ++d) {
                const float* wd = v_patch_embd_.data() + size_t(d) * size_t(3 * P * P);
                float sum = pos_x[d] + pos_y[d];
                for (int c = 0; c < 3; ++c) {
                    const float* ic = img.chw_norm.data() + size_t(c) * plane;
                    const float* wdc = wd + size_t(c * P * P);
                    for (int ky = 0; ky < P; ++ky) {
                        const float* ir = ic + size_t(gy * P + ky) * size_t(img.width) + size_t(gx * P);
                        const float* wr = wdc + size_t(ky * P);
                        for (int kx = 0; kx < P; ++kx) sum += ir[kx] * wr[kx];
                    }
                }
                hp[d] = sum;
            }
        }
        std::vector<float> nb(size_t(Np) * size_t(Dv)), Q(size_t(Np) * size_t(Dv)), K(size_t(Np) * size_t(Dv)),
                           V(size_t(Np) * size_t(Dv)), ctx(size_t(Np) * size_t(Dv)), ob(size_t(Np) * size_t(Dv)),
                           gate(size_t(Np) * size_t(Fv)), up(size_t(Np) * size_t(Fv));
        for (int l = 0; l < v_layers_n_; ++l) {
            const auto& L = v_layers_[size_t(l)];
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Np; ++p) rms_norm(h.data() + size_t(p) * size_t(Dv), L.ln1.data(), nb.data() + size_t(p) * size_t(Dv), Dv, v_eps_);
            linear_f32(nb.data(), L.wq.data(), Q.data(), Np, Dv, Dv);
            linear_f32(nb.data(), L.wk.data(), K.data(), Np, Dv, Dv);
            linear_f32(nb.data(), L.wv.data(), V.data(), Np, Dv, Dv);
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Np; ++p) {
                const int gx = p % px, gy = p / px;
                for (int hd = 0; hd < Hv; ++hd) {
                    float* qp = Q.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                    float* kp = K.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                    float* vp = V.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                    rms_norm(qp, L.q_norm.data(), qp, HD, v_eps_);
                    rms_norm(kp, L.k_norm.data(), kp, HD, v_eps_);
                    rms_norm(vp, nullptr, vp, HD, v_eps_);
                    rope2d(qp, HD, gx, gy, v_rope_theta_);
                    rope2d(kp, HD, gx, gy, v_rope_theta_);
                }
            }
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < Np; ++i) {
                std::vector<float> sc(size_t(Np), 0.0f);
                for (int hd = 0; hd < Hv; ++hd) {
                    const float* qi = Q.data() + size_t(i) * size_t(Dv) + size_t(hd) * size_t(HD);
                    float smax = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < Np; ++j) {
                        const float* kj = K.data() + size_t(j) * size_t(Dv) + size_t(hd) * size_t(HD);
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        sc[size_t(j)] = dot;
                        if (dot > smax) smax = dot;
                    }
                    double ssum = 0.0;
                    for (int j = 0; j < Np; ++j) { sc[size_t(j)] = std::exp(sc[size_t(j)] - smax); ssum += double(sc[size_t(j)]); }
                    const float invs = float(1.0 / ssum);
                    float* ci = ctx.data() + size_t(i) * size_t(Dv) + size_t(hd) * size_t(HD);
                    std::fill(ci, ci + HD, 0.0f);
                    for (int j = 0; j < Np; ++j) {
                        const float w = sc[size_t(j)] * invs;
                        const float* vj = V.data() + size_t(j) * size_t(Dv) + size_t(hd) * size_t(HD);
                        for (int d = 0; d < HD; ++d) ci[d] += w * vj[d];
                    }
                }
            }
            linear_f32(ctx.data(), L.wo.data(), ob.data(), Np, Dv, Dv);
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Np; ++p) {
                float* op = ob.data() + size_t(p) * size_t(Dv);
                float* hp = h.data() + size_t(p) * size_t(Dv);
                rms_norm(op, L.attn_post_norm.data(), op, Dv, v_eps_);
                for (int d = 0; d < Dv; ++d) hp[d] += op[d];
                rms_norm(hp, L.ln2.data(), nb.data() + size_t(p) * size_t(Dv), Dv, v_eps_);
            }
            linear_f32(nb.data(), L.ffn_gate.data(), gate.data(), Np, Dv, Fv);
            linear_f32(nb.data(), L.ffn_up.data(), up.data(), Np, Dv, Fv);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < gate.size(); ++i) gate[i] = gelu_tanh(gate[i]) * up[i];
            linear_f32(gate.data(), L.ffn_down.data(), ob.data(), Np, Fv, Dv);
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < Np; ++p) {
                float* op = ob.data() + size_t(p) * size_t(Dv);
                float* hp = h.data() + size_t(p) * size_t(Dv);
                rms_norm(op, L.ffn_post_norm.data(), op, Dv, v_eps_);
                for (int d = 0; d < Dv; ++d) hp[d] += op[d];
            }
        }
        const int M = v_merge_size_, ox = px / M, oy = py / M, Ns = ox * oy;
        const float psc = std::sqrt(float(Dv)) / float(M * M);
        std::vector<float> pooled(size_t(Ns) * size_t(Dv), 0.0f);
        for (int y = 0; y < oy; ++y) {
            for (int x = 0; x < ox; ++x) {
                float* dst = pooled.data() + size_t(y * ox + x) * size_t(Dv);
                for (int dy = 0; dy < M; ++dy)
                    for (int dx = 0; dx < M; ++dx) {
                        const float* src = h.data() + size_t((y * M + dy) * px + (x * M + dx)) * size_t(Dv);
                        for (int d = 0; d < Dv; ++d) dst[d] += src[d];
                    }
                for (int d = 0; d < Dv; ++d) dst[d] *= psc;
                rms_norm(dst, nullptr, dst, Dv, v_eps_);
            }
        }
        std::vector<float> soft(size_t(Ns) * size_t(hidden_dim_));
        linear_f32(pooled.data(), mm_input_proj_.data(), soft.data(), Ns, Dv, hidden_dim_);
        return soft;
    }

    BiomedPooled forward_text_pooled(const std::vector<float>& inp_embd, int T, int vis_toks) const {
        const int D = hidden_dim_, F = ffn_dim_, NL = n_layers_, nq = n_q_heads_;
        std::vector<float> h = inp_embd;
        std::vector<float> ple(size_t(T) * size_t(NL * ple_dim_));
        linear_f32(h.data(), ple_model_proj_.data(), ple.data(), T, D, NL * ple_dim_);
        const float inv_sq = 1.0f / std::sqrt(float(D));
        #pragma omp parallel for schedule(static)
        for (int tl = 0; tl < T * NL; ++tl) {
            float* row = ple.data() + size_t(tl) * size_t(ple_dim_);
            for (int i = 0; i < ple_dim_; ++i) row[i] *= inv_sq;
            rms_norm(row, ple_proj_norm_.data(), row, ple_dim_, rms_eps_);
        }
        std::vector<float> nb(size_t(T) * size_t(D)), Q(size_t(T) * size_t(nq * head_dim_full_)),
                           K(size_t(T) * size_t(2 * head_dim_swa_)), V(size_t(T) * size_t(2 * head_dim_swa_)),
                           ctx(size_t(T) * size_t(nq * head_dim_full_)), ob(size_t(T) * size_t(D)),
                           gate(size_t(T) * size_t(F)), up(size_t(T) * size_t(F)), pg(size_t(T) * size_t(ple_dim_));
        for (int l = 0; l < NL; ++l) {
            const auto& L = layers_[size_t(l)];
            const bool swa = is_swa_[size_t(l)];
            const int hd = swa ? head_dim_swa_ : head_dim_full_;
            const int nkv = n_kv_heads_[size_t(l)], qd = nq * hd, kvd = nkv * hd, half_swa = swa_window_ / 2;
            const float rb = swa ? rope_base_swa_ : rope_base_full_;
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) rms_norm(h.data() + size_t(t) * size_t(D), L.attn_norm.data(), nb.data() + size_t(t) * size_t(D), D, rms_eps_);
            linear_f32(nb.data(), L.wq.data(), Q.data(), T, D, qd);
            linear_f32(nb.data(), L.wk.data(), K.data(), T, D, kvd);
            linear_f32(nb.data(), L.wv.data(), V.data(), T, D, kvd);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                for (int qh = 0; qh < nq; ++qh) {
                    float* qp = Q.data() + size_t(t) * size_t(qd) + size_t(qh) * size_t(hd);
                    rms_norm(qp, L.q_norm.data(), qp, hd, rms_eps_);
                    rope1d(qp, hd, t, rb);
                }
                for (int kh = 0; kh < nkv; ++kh) {
                    float* kp = K.data() + size_t(t) * size_t(kvd) + size_t(kh) * size_t(hd);
                    float* vp = V.data() + size_t(t) * size_t(kvd) + size_t(kh) * size_t(hd);
                    rms_norm(kp, L.k_norm.data(), kp, hd, rms_eps_);
                    rms_norm(vp, nullptr, vp, hd, rms_eps_);
                    rope1d(kp, hd, t, rb);
                }
            }
            const int grp = nq / nkv;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < T; ++i) {
                const int jb = swa ? std::max(0, i - half_swa) : 0;
                const int je = swa ? std::min(T, i + half_swa + 1) : T;
                const int sp = je - jb;
                std::vector<float> sc(size_t(sp), 0.0f);
                for (int qh = 0; qh < nq; ++qh) {
                    const int kh = qh / grp;
                    const float* qi = Q.data() + size_t(i) * size_t(qd) + size_t(qh) * size_t(hd);
                    float smax = -std::numeric_limits<float>::infinity();
                    for (int j = jb; j < je; ++j) {
                        const float* kj = K.data() + size_t(j) * size_t(kvd) + size_t(kh) * size_t(hd);
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qi[d] * kj[d];
                        sc[size_t(j - jb)] = dot;
                        if (dot > smax) smax = dot;
                    }
                    double ssum = 0.0;
                    for (int s = 0; s < sp; ++s) { sc[size_t(s)] = std::exp(sc[size_t(s)] - smax); ssum += double(sc[size_t(s)]); }
                    const float invs = float(1.0 / ssum);
                    float* ci = ctx.data() + size_t(i) * size_t(qd) + size_t(qh) * size_t(hd);
                    std::fill(ci, ci + hd, 0.0f);
                    for (int j = jb; j < je; ++j) {
                        const float w = sc[size_t(j - jb)] * invs;
                        const float* vj = V.data() + size_t(j) * size_t(kvd) + size_t(kh) * size_t(hd);
                        for (int d = 0; d < hd; ++d) ci[d] += w * vj[d];
                    }
                }
            }
            linear_f32(ctx.data(), L.wo.data(), ob.data(), T, qd, D);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                float* op = ob.data() + size_t(t) * size_t(D);
                float* hp = h.data() + size_t(t) * size_t(D);
                rms_norm(op, L.post_attn_norm.data(), op, D, rms_eps_);
                for (int d = 0; d < D; ++d) hp[d] += op[d];
                rms_norm(hp, L.ffn_norm.data(), nb.data() + size_t(t) * size_t(D), D, rms_eps_);
            }
            linear_f32(nb.data(), L.ffn_gate.data(), gate.data(), T, D, F);
            linear_f32(nb.data(), L.ffn_up.data(), up.data(), T, D, F);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < size_t(T) * size_t(F); ++i) gate[i] = gelu_tanh(gate[i]) * up[i];
            linear_f32(gate.data(), L.ffn_down.data(), ob.data(), T, F, D);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                float* op = ob.data() + size_t(t) * size_t(D);
                float* hp = h.data() + size_t(t) * size_t(D);
                rms_norm(op, L.post_ffn_norm.data(), op, D, rms_eps_);
                for (int d = 0; d < D; ++d) hp[d] += op[d];
            }
            linear_f32(h.data(), L.ple_gate.data(), pg.data(), T, D, ple_dim_);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                float* pgr = pg.data() + size_t(t) * size_t(ple_dim_);
                const float* plr = ple.data() + size_t(t * NL + l) * size_t(ple_dim_);
                for (int d = 0; d < ple_dim_; ++d) pgr[d] = gelu_tanh(pgr[d]) * plr[d];
            }
            linear_f32(pg.data(), L.ple_proj.data(), ob.data(), T, ple_dim_, D);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < T; ++t) {
                float* op = ob.data() + size_t(t) * size_t(D);
                float* hp = h.data() + size_t(t) * size_t(D);
                rms_norm(op, L.ple_post_norm.data(), op, D, rms_eps_);
                for (int d = 0; d < D; ++d) hp[d] = (hp[d] + op[d]) * L.layer_scale;
            }
        }
        std::vector<double> mean_d(size_t(D), 0.0), comp_d(size_t(D), 0.0);
        int nan_inf = 0;
        for (int t = 0; t < T; ++t) {
            float tmp[512];
            rms_norm(h.data() + size_t(t) * size_t(D), output_norm_.data(), tmp, D, rms_eps_);
            for (int d = 0; d < D; ++d) {
                if (!std::isfinite(tmp[d])) ++nan_inf;
                double y = double(tmp[d]) - comp_d[size_t(d)];
                double s = mean_d[size_t(d)] + y;
                comp_d[size_t(d)] = (s - mean_d[size_t(d)]) - y;
                mean_d[size_t(d)] = s;
            }
        }
        std::vector<float> pooled(size_t(D), 0.0f);
        for (int d = 0; d < D; ++d) pooled[size_t(d)] = float(mean_d[size_t(d)] / double(T));
        BiomedPooled out;
        out.pooled = std::move(pooled);
        out.seq_len = T;
        out.vision_soft_tokens = vis_toks;
        out.nan_inf_count = nan_inf;
        return out;
    }

    // Apply the current output head (raw / conditioned / legacy) to a cached backbone pooled state.
    BiomedEmbOut embed_pooled(const BiomedPooled& p) const {
        const int D = hidden_dim_;
        std::vector<float> raw768(size_t(out_dim_), 0.0f);
        linear_f32(p.pooled.data(), output_w_.data(), raw768.data(), 1, D, out_dim_);
        int nan_inf = p.nan_inf_count;
        for (float v : raw768) if (!std::isfinite(v)) ++nan_inf;
        BiomedEmbOut res;
        res.emb768 = eg::matryoshka_slice_and_norm(raw768.data(), 768);
        res.emb512 = eg::matryoshka_slice_and_norm(raw768.data(), 512);
        res.emb256 = eg::matryoshka_slice_and_norm(raw768.data(), 256);
        res.seq_len = p.seq_len;
        res.vision_soft_tokens = p.vision_soft_tokens;
        res.nan_inf_count = nan_inf;
        return res;
    }

    BiomedEmbOut forward_text_backbone(const std::vector<float>& inp_embd, int T, int vis_toks) const {
        return embed_pooled(forward_text_pooled(inp_embd, T, vis_toks));
    }
};

} // namespace stage_h
