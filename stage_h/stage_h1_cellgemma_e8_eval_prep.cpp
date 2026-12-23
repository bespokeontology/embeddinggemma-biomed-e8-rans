// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 CellGemma-E4B Round-Trip Decoder for Live MI50 Rollout Eval
// Reads a true packed 8,192 B DMA-aligned native E8-RANS4 / E8-RANS3 .safetensors checkpoint from disk,
// asserts hlut4_tensors == 0 and wht128_tensors == 0, decodes every quantized matrix bit-exact via rANS64 + E8 [8,4,4] XOR,
// and materializes an ephemeral single-shard BF16 model.safetensors in /dev/shm ONLY for feeding cg_mi50_runtime's
// unmodified 42-layer GPU rollout evaluator (cleaned up immediately after MI50 evaluation).
#include "stage_h_e8_rans_codec.hpp"
#include "<cellgemma-upstream>/src/cg_safetensors.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace stage_h;

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "Usage: %s <packed_e8_rans.safetensors> <upstream_cg_dir> <out_ephemeral_dir>\n", argv[0]);
            return 2;
        }
        const std::string in_st = argv[1];
        const std::string up_dir = argv[2];
        const std::string out_dir = argv[3];
        const auto t0 = std::chrono::steady_clock::now();

        cellgemma::SafeTensorsFile sf;
        sf.open(in_st);

        // Fail-closed zero-HLUT4 / zero-WHT128 assertion
        std::set<std::string> e8_bases;
        std::vector<std::string> spine_names;
        for (const auto& kv : sf.all()) {
            const std::string& nm = kv.first;
            if (nm.find("hlut") != std::string::npos || nm.find("wht128") != std::string::npos) {
                throw std::runtime_error("Forbidden HLUT4/WHT128 tensor found: " + nm);
            }
            const std::string suf = ".e8_rans.words";
            if (nm.size() > suf.size() && nm.compare(nm.size() - suf.size(), suf.size(), suf) == 0) {
                e8_bases.insert(nm.substr(0, nm.size() - suf.size()));
            } else if (nm.find(".e8_rans.") == std::string::npos) {
                spine_names.push_back(nm);
            }
        }
        std::sort(spine_names.begin(), spine_names.end());

        std::vector<StTensorRecord> out_entries;
        out_entries.reserve(spine_names.size() + e8_bases.size());
        for (const std::string& nm : spine_names) {
            const auto& tv = sf.at(nm);
            std::vector<uint64_t> sh;
            for (int64_t d : tv.shape) sh.push_back(uint64_t(d));
            st_push_raw(out_entries, nm, tv.dtype, sh, tv.data, tv.nbytes);
        }
        for (const std::string& b : e8_bases) {
            const auto& t_vc = sf.at(b + ".e8_rans.v_core");
            const auto& t_vb = sf.at(b + ".e8_rans.v_basis");
            const auto& t_sc = sf.at(b + ".e8_rans.scales_u8");
            const int rows = int(t_vc.shape[0]);
            const int rank = int(t_vc.shape[1]);
            const int cols = int(t_vb.shape[0]);
            const int grp_sz = cols / int(t_sc.shape[1]);
            const auto wf = decode_matrix_e8_rans_from_ptrs(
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
            std::vector<uint16_t> w_bf16(wf.size());
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < wf.size(); ++i) w_bf16[i] = f32_to_bf16_rne_canonical(wf[i]);
            st_push_raw(out_entries, b, "BF16", {uint64_t(rows), uint64_t(cols)}, w_bf16.data(), w_bf16.size() * 2u);
        }

        fs::create_directories(out_dir);
        for (const char* aux : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                                "controls_sample.json", "kg_sentences.json"}) {
            if (fs::exists(up_dir + "/" + aux)) {
                fs::copy_file(up_dir + "/" + aux, out_dir + "/" + aux, fs::copy_options::overwrite_existing);
            }
        }
        if (fs::exists(up_dir + "/decoders") && !fs::exists(out_dir + "/decoders")) {
            fs::create_directory_symlink(up_dir + "/decoders", out_dir + "/decoders");
        }

        uint64_t db = 0;
        const uint64_t bytes = write_dma8192_safetensors(
            out_dir + "/model.safetensors", out_entries,
            {{"format", "ephemeral_roundtrip_from_native_e8_rans"}, {"hlut4_tensors_loaded", "0"}}, &db);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[CG-E8-EVAL-PREP] Decoded %zu E8-RANS matrices + %zu spine tensors (hlut4=0) -> %s/model.safetensors (%.2f GiB) in %.2fs\n",
                    e8_bases.size(), spine_names.size(), out_dir.c_str(), double(bytes) / 1073741824.0, sec);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
