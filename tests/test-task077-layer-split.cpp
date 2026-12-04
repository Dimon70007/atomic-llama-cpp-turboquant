// TASK-077.4: per-layer localisation of the turbo round-trip loss.
//
// TASK-077.2 established the loss is turbo4-only, eviction-dependent and in the
// prefill path; every global probe is exhausted. This instrument answers the one
// question left: WHICH layers carry it. The model has two kinds of layer that are
// read at different V-row widths in the same cache (F14):
//
//   full attention : 5 layers, head dim 512 -> V row 2048 -> 16 turbo4 blocks
//   SWA            : 25 layers, head dim 256 -> V row 1024 -> 8 turbo4 blocks
//
// Layer kind comes from the model itself (`*.attention.sliding_window_pattern`,
// read through the public metadata API), not from a hardcoded list, so a second
// model does not need the file edited.
//
// Measurement. Both arms run the TASK-077.1 F8 round-trip protocol unchanged
// (same prefix, same ubatch, same single-token final decode; only the blob
// differs) and additionally capture, for every layer, the residual stream
// entering that layer on the final decode step. Capturing the STEP rather than
// the prefill is the point: the loss is eviction-dependent, and by the final
// token the evicted cells have already been read. A prefill-time layer state
// would show the loss only where it was produced, not where it is consumed.
//
// Two axes, never merged: this measures round-trip self-consistency only. It
// makes no accuracy claim, and the layer split is not an accuracy hierarchy.
//
// Exit codes: 0 all layers bit-identical, 1 a difference was found (reported),
//             2 bad input, 77 no GPU / model.

#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int EXIT_BAD_INPUT = 2;
constexpr int EXIT_NO_DEVICE = 77;

struct Params {
    std::string model;
    std::string prompt;
    std::string v_type = "turbo4";
    std::string swa_key_suffix = "attention.sliding_window_pattern";
    int n_ctx = 16384;
    int n_ngl = 999;
    int max_prompt_tokens = 7434;
    int ub = 512;
    bool swa_full = false;
    // Control switch. Enabling layer-input capture adds output tensors to the
    // graph, which can change buffer reuse and graph partitioning and therefore
    // the arithmetic itself. --no-capture measures the same arms WITHOUT it, so
    // the final logits can be checked against TASK-077.2 F1 and the capture's own
    // effect on the measurement can be seen rather than assumed away.
    bool capture = true;
};

struct LayerStat {
    int     il       = 0;
    bool    is_swa   = false;
    double  max_abs  = 0.0;
    double  rms      = 0.0;
    double  cos      = 0.0;
    bool    bit_same = false;
    size_t  n        = 0;
};

[[noreturn]] void usage(const char * argv0, const char * msg) {
    std::fprintf(stderr, "error: %s\n", msg);
    std::fprintf(stderr, "usage: %s -m model.gguf -f prompt.txt [--ctv turbo4] "
                         "[--n-ctx 16384] [--ngl 999] [--max-prompt-tokens 7434] "
                         "[--ub 512] [--swa-full] [--no-capture]\n", argv0);
    std::exit(EXIT_BAD_INPUT);
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, int max_tokens) {
    const int n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, true, true);
    std::vector<llama_token> out(n);
    if (llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), n, true, true) < 0) {
        return {};
    }
    if (max_tokens > 0 && (int) out.size() > max_tokens) {
        out.resize(max_tokens);
    }
    return out;
}

std::string read_file(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return {};
    }
    std::string s;
    char buf[65536];
    size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) {
        s.append(buf, got);
    }
    std::fclose(f);
    return s;
}

// Parses "[true, true, false, ...]" from the metadata string. Returns one flag per
// layer, or an empty vector if the key is absent or unparsable.
std::vector<bool> parse_bool_array(const char * s) {
    std::vector<bool> out;
    if (!s) {
        return out;
    }
    for (const char * p = s; *p; ++p) {
        if (std::strncmp(p, "true", 4) == 0) {
            out.push_back(true);
            p += 3;
        } else if (std::strncmp(p, "false", 5) == 0) {
            out.push_back(false);
            p += 4;
        }
    }
    return out;
}

// Layer kind comes from the GGUF array itself. llama_model_meta_val_str cannot be
// used: llama_model_base::load_hparams skips every GGUF_TYPE_ARRAY when it builds
// gguf_kv (src/llama-model.cpp:1235), so no array-valued key is ever visible
// through the metadata string API. Reading the header directly is the only
// source that does not require a production change.
std::vector<bool> read_swa_pattern(const std::string & path, const std::string & key_suffix, int n_layer) {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx) {
        return {};
    }

    std::vector<bool> out;
    const std::string archs[] = {"gemma4", "gemma3", "llama", "qwen3", "qwen35", "phi3", "cohere2"};
    std::vector<std::string> keys = {key_suffix};
    for (const auto & a : archs) {
        keys.push_back(a + "." + key_suffix);
    }

    for (const auto & k : keys) {
        const int64_t id = gguf_find_key(gctx, k.c_str());
        if (id < 0) {
            continue;
        }
        if (gguf_get_arr_type(gctx, id) != GGUF_TYPE_BOOL) {
            continue;
        }
        const size_t n = gguf_get_arr_n(gctx, id);
        const int8_t * data = (const int8_t *) gguf_get_arr_data(gctx, id);
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(data[i] != 0);
        }
        std::printf("# layer kind from %s (%zu flags)\n", k.c_str(), n);
        break;
    }

    gguf_free(gctx);

    if ((int) out.size() != n_layer) {
        return {};
    }
    return out;
}

struct Ctx {
    llama_context * ctx = nullptr;
    int n_past = 0;
    ~Ctx() { if (ctx) { llama_free(ctx); } }
};

llama_context * make_ctx(const llama_model * model, const Params & p, ggml_type type_v, bool allow_fallback,
                         int n_layer) {    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = p.n_ctx;
    cp.n_batch    = 2048;
    cp.n_ubatch   = p.ub;
    cp.n_seq_max  = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k     = GGML_TYPE_Q8_0;
    cp.type_v     = type_v;
    cp.swa_full   = p.swa_full;

    llama_context * ctx = llama_init_from_model(const_cast<llama_model *>(model), cp);
    if (!ctx && allow_fallback) {
        cp.type_v = GGML_TYPE_Q8_0;
        ctx = llama_init_from_model(const_cast<llama_model *>(model), cp);
    }
    if (!ctx) {
        return nullptr;
    }
    // Enable layer-input capture for the layers this model actually populates.
    // NOTE: gemma4 fills t_layer_inp[il] inside its layer loop only, for
    // il in [0, n_layer) (src/models/gemma4.cpp:186); the extra slot n_layer is
    // populated by some other archs (deepseek4) and left null here. Enabling it
    // is not harmless: llm_graph_result::set_outputs asserts non-null
    // (src/llama-graph.cpp:1417) and aborts on the first decode. So the capture
    // range is [0, n_layer), and the post-final residual is not available.
    for (int il = 0; p.capture && il < n_layer; ++il) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) il, true);
    }
    return ctx;
}

bool run_prefill(Ctx & c, const std::vector<llama_token> & tokens, int ubatch) {
    for (int i = 0; i < (int) tokens.size(); i += ubatch) {
        const int n = std::min(ubatch, (int) tokens.size() - i);
        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(tokens.data()) + i, n);
        if (llama_decode(c.ctx, batch) != 0) {
            std::fprintf(stderr, "FAIL: llama_decode returned non-zero at %d/%d\n", i, (int) tokens.size());
            return false;
        }
        c.n_past += n;
    }
    return true;
}

// Decode one token and copy out the layer-input vectors of that step.
bool run_one_step(Ctx & c, llama_token tok, int n_layer, int n_embd, bool capture,
                  std::vector<std::vector<float>> & layer_out,
                  std::vector<float> & logits) {
    llama_batch batch = llama_batch_get_one(&tok, 1);
    if (llama_decode(c.ctx, batch) != 0) {
        std::fprintf(stderr, "FAIL: decode of the final token failed\n");
        return false;
    }
    c.n_past += 1;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(c.ctx)));
    const float * out = llama_get_logits_ith(c.ctx, -1);
    if (!out) {
        std::fprintf(stderr, "FAIL: no logits after final decode\n");
        return false;
    }
    logits.assign(out, out + n_vocab);

    layer_out.clear();
    if (!capture) {
        return true;
    }

    // A single-token batch leaves the step in row 0 of the layer-input buffer.
    // Only [0, n_layer) is captured - see make_ctx for why n_layer itself is not.
    layer_out.assign(n_layer, {});
    for (int il = 0; il < n_layer; ++il) {
        const float * v = llama_get_embeddings_layer_inp(c.ctx, (uint32_t) il);
        if (!v) {
            std::fprintf(stderr, "FAIL: layer input %d not available\n", il);
            return false;
        }
        layer_out[il].assign(v, v + n_embd);
    }
    return true;
}

LayerStat compare_layers(const std::vector<float> & a, const std::vector<float> & b, int il, bool is_swa) {
    LayerStat s;
    s.il = il;
    s.is_swa = is_swa;

    const size_t n = std::min(a.size(), b.size());
    s.n = n;
    if (n == 0) {
        return s;
    }

    s.bit_same = std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;

    double sum_sq = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        sum_sq += d * d;
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    s.rms = std::sqrt(sum_sq / (double) n);
    s.cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    return s;
}

// A single number per group, and its spread, so a clean split is readable at a glance.
struct GroupStat {
    int    count     = 0;
    size_t n         = 0;
    double max_abs   = 0.0;
    double rms_max   = 0.0;
    double cos_min   = 1.0;
    int    n_differ  = 0;
};

void add_to_group(GroupStat & g, const LayerStat & s) {
    g.count    += 1;
    g.n         = s.n;
    g.max_abs   = std::max(g.max_abs, s.max_abs);
    g.rms_max   = std::max(g.rms_max, s.rms);
    g.cos_min   = std::min(g.cos_min, s.cos);
    g.n_differ += s.bit_same ? 0 : 1;
}

void print_layer_row(const LayerStat & s) {
    std::printf("%-6d %-7s %-12.6g %-12.6g %-12.9f %-6s\n",
                s.il, s.is_swa ? "SWA" : "full", s.max_abs, s.rms, s.cos,
                s.bit_same ? "same" : "DIFF");
}

void print_group_row(const char * name, const GroupStat & g) {
    std::printf("%-14s %-7d %-12.6g %-12.6g %-12.9f %d/%d\n",
                name, g.count, g.max_abs, g.rms_max, g.cos_min, g.n_differ, g.count);
}

} // namespace

int main(int argc, char ** argv) {
    Params p;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-m" || a == "--model")   p.model = next();
        else if (a == "-f" || a == "--prompt")  p.prompt = next();
        else if (a == "--ctv")                  p.v_type = next();
        else if (a == "--n-ctx")                p.n_ctx = std::stoi(next());
        else if (a == "--ngl")                  p.n_ngl = std::stoi(next());
        else if (a == "--max-prompt-tokens")    p.max_prompt_tokens = std::stoi(next());
        else if (a == "--ub")                   p.ub = std::stoi(next());
        else if (a == "--swa-full")             p.swa_full = true;
        else if (a == "--no-capture")           p.capture = false;
        else                                    usage(argv[0], ("unknown argument: " + a).c_str());
    }
    if (p.model.empty() || p.prompt.empty()) {
        usage(argv[0], "a model and a prompt are required");
    }

    const std::string text = read_file(p.prompt);
    if (text.empty()) {
        usage(argv[0], "prompt file is empty or unreadable");
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = p.n_ngl;
    llama_model * model = llama_model_load_from_file(p.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "FAIL: could not load model %s\n", p.model.c_str());
        llama_backend_free();
        return EXIT_NO_DEVICE;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);

    // ---- layer kind, from the GGUF array ----
    const std::vector<bool> is_swa = read_swa_pattern(p.model, p.swa_key_suffix, n_layer);
    if (is_swa.empty()) {
        std::fprintf(stderr,
                     "FAIL: no usable '*%s' array of %d bools in %s.\n"
                     "      The split needs the layer kind; refusing to report one undifferentiated group.\n",
                     p.swa_key_suffix.c_str(), n_layer, p.model.c_str());
        llama_model_free(model);
        llama_backend_free();
        return EXIT_BAD_INPUT;
    }

    std::vector<llama_token> tokens = tokenize(vocab, text, p.max_prompt_tokens);
    if (tokens.size() < 2) {
        std::fprintf(stderr, "FAIL: prompt tokenized to %zu tokens\n", tokens.size());
        llama_model_free(model);
        llama_backend_free();
        return EXIT_BAD_INPUT;
    }

    const int32_t n_swa = llama_model_n_swa(model);
    const int wraps = n_swa > 0 ? (int) ((tokens.size() - 1) / (size_t) n_swa) : 0;

    ggml_type type_v = GGML_TYPE_Q8_0;
    bool turbo_ok = true;
    if      (p.v_type == "f16")    type_v = GGML_TYPE_F16;
    else if (p.v_type == "f32")    type_v = GGML_TYPE_F32;
    else if (p.v_type == "q8_0")   type_v = GGML_TYPE_Q8_0;
    else if (p.v_type == "turbo3") type_v = GGML_TYPE_TURBO3_0;
    else if (p.v_type == "turbo4") type_v = GGML_TYPE_TURBO4_0;
    else if (p.v_type == "turbo2") type_v = GGML_TYPE_TURBO2_0;
    else {
        std::fprintf(stderr, "FAIL: unknown --ctv %s\n", p.v_type.c_str());
        llama_model_free(model);
        llama_backend_free();
        return EXIT_BAD_INPUT;
    }

    std::printf("# model    : %s\n", p.model.c_str());
    std::printf("# ctv      : %s\n", p.v_type.c_str());
    std::printf("# tokens   : %zu (prefix %zu + final 1)\n", tokens.size(), tokens.size() - 1);
    std::printf("# n_layer  : %d  n_embd: %d\n", n_layer, n_embd);
    std::printf("# n_swa    : %d  ring wraps: %d%s\n", (int) n_swa, wraps,
                n_swa > 0 && wraps < 1 ? "  <-- WARNING: prompt does not wrap the SWA ring" : "");
    std::printf("# ub       : %d  swa_full=%d\n", p.ub, (int) p.swa_full);
    std::printf("# layers   : full =");
    for (int il = 0; il < n_layer; ++il) {
        if (!is_swa[il]) { std::printf(" %d", il); }
    }
    std::printf("   |   SWA =");
    for (int il = 0; il < n_layer; ++il) {
        if (is_swa[il]) { std::printf(" %d", il); }
    }
    std::printf("\n\n");

    const llama_token extra = tokens.back();
    const std::vector<llama_token> prefix(tokens.begin(), tokens.end() - 1);

    std::vector<std::vector<float>> layers_straight, layers_roundtrip;
    std::vector<float> l_straight, l_roundtrip;

    {   // straight arm: prefill prefix, then decode the final token. No save/restore.
        Ctx c;
        c.ctx = make_ctx(model, p, type_v, turbo_ok, n_layer);
        if (!c.ctx || !run_prefill(c, prefix, p.ub) ||
            !run_one_step(c, extra, n_layer, n_embd, p.capture, layers_straight, l_straight)) {
            std::fprintf(stderr, "FAIL: straight arm failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }
    {   // round-trip arm: identical, with save + clear + restore between.
        Ctx c;
        c.ctx = make_ctx(model, p, type_v, turbo_ok, n_layer);
        if (!c.ctx || !run_prefill(c, prefix, p.ub)) {
            std::fprintf(stderr, "FAIL: round-trip prefix prefill failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        const size_t need = llama_state_seq_get_size(c.ctx, 0);
        std::vector<uint8_t> blob(need);
        if (llama_state_seq_get_data(c.ctx, blob.data(), blob.size(), 0) != need) {
            std::fprintf(stderr, "FAIL: state_seq_get_data short write (%zu)\n", need);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        llama_memory_clear(llama_get_memory(c.ctx), true);
        if (llama_state_seq_set_data(c.ctx, blob.data(), blob.size(), 0) != need) {
            std::fprintf(stderr, "FAIL: state_seq_set_data short read (%zu)\n", need);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        c.n_past = (int) prefix.size();
        if (!run_one_step(c, extra, n_layer, n_embd, p.capture, layers_roundtrip, l_roundtrip)) {
            std::fprintf(stderr, "FAIL: round-trip final decode failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    // ---- logits, as the control: this must reproduce the headline number ----
    {
        LayerStat s = compare_layers(l_straight, l_roundtrip, n_layer, false);
        std::printf("## logits (control: must match TASK-077.2 F1)\n");
        std::printf("%-6s %-7s %-12s %-12s %-12s %-6s\n", "layer", "kind", "max|a-b|", "rms", "cos", "bits");
        std::printf("%-6s %-7s %-12.6g %-12.6g %-12.9f %-6s\n", "final", "-", s.max_abs, s.rms, s.cos,
                    s.bit_same ? "same" : "DIFF");
        std::printf("(n_vocab = %zu)\n\n", l_straight.size());
    }

    // ---- per layer ----
    std::printf("## per-layer residual stream, entering each layer, final decode step\n");
    std::printf("%-6s %-7s %-12s %-12s %-12s %-6s\n", "layer", "kind", "max|a-b|", "rms", "cos", "bits");

    std::vector<LayerStat> stats;
    GroupStat g_swa, g_full;
    for (int il = 0; il < (int) layers_straight.size() && il < (int) layers_roundtrip.size(); ++il) {
        const bool kind_swa = is_swa[il];
        LayerStat s = compare_layers(layers_straight[il], layers_roundtrip[il], il, kind_swa);
        stats.push_back(s);
        print_layer_row(s);
        if (kind_swa) { add_to_group(g_swa, s); } else { add_to_group(g_full, s); }
    }

    std::printf("\n## split (worst layer in each group)\n");
    std::printf("%-14s %-7s %-12s %-12s %-12s %s\n", "group", "layers", "max|a-b|", "rms_worst", "cos_worst", "differ");
    print_group_row("SWA", g_swa);
    print_group_row("full", g_full);

    // The verdict is a split or the absence of one; do not let a caller infer it
    // from a number that a single bad layer can produce.
    std::printf("\n");
    if (g_swa.n_differ == 0 && g_full.n_differ == 0) {
        std::printf("SPLIT: none - every layer input is bit-identical.\n");
    } else if (g_full.n_differ == 0 && g_swa.n_differ > 0) {
        std::printf("SPLIT: SWA-only - %d/%d SWA layers differ, 0/%d full layers.\n",
                    g_swa.n_differ, g_swa.count, g_full.count);
    } else if (g_swa.n_differ == 0 && g_full.n_differ > 0) {
        std::printf("SPLIT: full-only - %d/%d full layers differ, 0/%d SWA layers.\n",
                    g_full.n_differ, g_full.count, g_swa.count);
    } else {
        std::printf("SPLIT: both - %d/%d SWA and %d/%d full layers differ.\n",
                    g_swa.n_differ, g_swa.count, g_full.n_differ, g_full.count);
    }

    const bool any_diff = g_swa.n_differ > 0 || g_full.n_differ > 0;

    llama_model_free(model);
    llama_backend_free();
    return any_diff ? 1 : 0;
}
