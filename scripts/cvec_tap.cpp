// Native C++ Residual-Stream Layer Tap & GGUF Control Vector Packer for Lycheetah Lab C.
// Links directly against ~/LYCHEETAH_LOCAL_LAB/bin/libllama.so + libggml.so (b12806, Haswell AVX2).
// Subcommands:
//   tap  <bin_dir> <model.gguf> <prompts.txt> <out.bin>
//   pack <model_hint> <n_layers> <n_embd> <directions.f32> <out.gguf>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

struct TapState {
    int n_layers = 0;
    int n_embd = 0;
    int cur_n_tokens = 0;
    std::vector<float> cur_activations; // [n_layers * n_embd]
    std::vector<int> captured_flags;    // [n_layers]
};

static bool cb_eval_tap(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<TapState *>(user_data);
    const bool is_l_out = (strncmp(t->name, "l_out-", 6) == 0);
    if (ask) {
        return is_l_out;
    }
    if (!is_l_out || t->type != GGML_TYPE_F32) return true;
    if ((int)t->ne[0] != st->n_embd || (int)t->ne[1] != st->cur_n_tokens) return true;

    int layer = std::atoi(t->name + 6);
    if (layer < 0 || layer >= st->n_layers) return true;

    size_t offset = (size_t)(st->cur_n_tokens - 1) * (size_t)t->nb[1];
    float * dst = st->cur_activations.data() + (size_t)layer * (size_t)st->n_embd;
    ggml_backend_tensor_get(t, dst, offset, (size_t)st->n_embd * sizeof(float));
    st->captured_flags[layer] = 1;
    return true;
}

static int cmd_tap(const char * bin_dir, const char * model_path, const char * prompts_path, const char * out_path) {
    ggml_backend_load_all_from_path(bin_dir);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load model %s\n", model_path);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_layers = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);

    TapState st;
    st.n_layers = n_layers;
    st.n_embd = n_embd;
    st.cur_activations.resize((size_t)n_layers * (size_t)n_embd, 0.0f);
    st.captured_flags.resize((size_t)n_layers, 0);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 128;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 4;
    cparams.cb_eval = cb_eval_tap;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "ERROR: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    std::ifstream pin(prompts_path);
    std::vector<std::string> prompts;
    std::string line;
    while (std::getline(pin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) prompts.push_back(line);
    }

    std::ofstream fout(out_path, std::ios::binary);
    int32_t header[3] = { (int32_t)prompts.size(), (int32_t)n_layers, (int32_t)n_embd };
    fout.write(reinterpret_cast<const char *>(header), sizeof(header));

    int total_captured = 0;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const std::string & text = prompts[i];
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, true);
        if (n < 0) {
            toks.resize((size_t)(-n) + 4);
            n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, true);
        }
        if (n <= 0) {
            fprintf(stderr, "WARN: skipping empty tokenization for prompt %zu\n", i);
            continue;
        }
        toks.resize((size_t)n);

        std::fill(st.cur_activations.begin(), st.cur_activations.end(), 0.0f);
        std::fill(st.captured_flags.begin(), st.captured_flags.end(), 0);
        st.cur_n_tokens = n;

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(toks.data(), n);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "ERROR: llama_decode failed on prompt %zu\n", i);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }

        int cap_layers = 0;
        for (int f : st.captured_flags) cap_layers += f;
        total_captured = cap_layers;
        fout.write(reinterpret_cast<const char *>(st.cur_activations.data()),
                   (std::streamsize)(st.cur_activations.size() * sizeof(float)));
        fprintf(stderr, "  tapped [%zu/%zu] (%d toks, %d/%d layers)\n", i + 1, prompts.size(), n, cap_layers, n_layers);
    }

    fout.close();
    printf("TAP_OK prompts=%zu layers=%d embd=%d captured_layers=%d out=%s\n",
           prompts.size(), n_layers, n_embd, total_captured, out_path);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int cmd_pack(const char * model_hint, int n_layers, int n_embd, const char * dirs_path, const char * out_gguf) {
    std::ifstream fin(dirs_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "ERROR: cannot open %s\n", dirs_path);
        return 1;
    }
    std::vector<float> buf((size_t)n_layers * (size_t)n_embd);
    fin.read(reinterpret_cast<char *>(buf.data()), (std::streamsize)(buf.size() * sizeof(float)));
    if (!fin) {
        fprintf(stderr, "ERROR: short read on %s\n", dirs_path);
        return 1;
    }

    size_t mem_sz = buf.size() * sizeof(float) + (size_t)n_layers * 512 + 2 * 1024 * 1024;
    struct ggml_init_params gp = { mem_sz, nullptr, false };
    struct ggml_context * ctx = ggml_init(gp);
    struct gguf_context * gctx = gguf_init_empty();

    gguf_set_val_str(gctx, "general.architecture", "controlvector");
    gguf_set_val_str(gctx, "controlvector.model_hint", model_hint);
    gguf_set_val_i32(gctx, "controlvector.layer_count", n_layers);

    for (int il = 0; il < n_layers; ++il) {
        struct ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_format_name(t, "direction.%d", il + 1); // 1-indexed as required by common_control_vector_load_one
        std::memcpy(t->data, buf.data() + (size_t)il * (size_t)n_embd, (size_t)n_embd * sizeof(float));
        gguf_add_tensor(gctx, t);
    }

    bool ok = gguf_write_to_file(gctx, out_gguf, false);
    gguf_free(gctx);
    ggml_free(ctx);
    if (!ok) {
        fprintf(stderr, "ERROR: gguf_write_to_file failed for %s\n", out_gguf);
        return 1;
    }
    printf("PACK_OK layers=%d embd=%d out=%s\n", n_layers, n_embd, out_gguf);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 6 && std::strcmp(argv[1], "tap") == 0) {
        return cmd_tap(argv[2], argv[3], argv[4], argv[5]);
    }
    if (argc >= 7 && std::strcmp(argv[1], "pack") == 0) {
        return cmd_pack(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5], argv[6]);
    }
    fprintf(stderr, "Usage:\n  %s tap <bin_dir> <model.gguf> <prompts.txt> <out.bin>\n  %s pack <model_hint> <n_layers> <n_embd> <dirs.f32> <out.gguf>\n", argv[0], argv[0]);
    return 2;
}
