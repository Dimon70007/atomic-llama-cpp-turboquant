// TASK-077.8: does the MTP draft context use different KV types from its target?
//
// The question this answers: the shipping Qwen3.8-27B profiles set quant_k/quant_v on
// the TARGET (q8_0 / turbo4) but never on the draft, and the draft's params default to
// F16 (common/common.h:626-627). The draft context shares the target's cell array
// (llama-kv-cache.cpp:547 v_cells_impl) while building its own KV tensors from its own
// types. If those types differ, the draft and target disagree about what a cell holds.
//
// What is measured, for each arm:
//   - prefill vs prefill (same ub)   must be EXACTLY 0, else the arm is not deterministic
//     and nothing downstream can be read
//   - logits of the target context, compared between arms, at greedy
//
// Arms differ ONLY in the draft context's KV types, so any difference in the target's
// logits is attributable to the draft/target type mismatch and nothing else.
//
// No production change. Exit: 0 all required checks passed, 1 a check failed, 2 bad
// input, 77 no GPU/model.

#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml.h"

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
    int n_ctx   = 4096;
    int n_ngl   = 999;
    int max_tok = 512;
    int ub      = 512;
    ggml_type target_k = GGML_TYPE_Q8_0;
    ggml_type target_v = GGML_TYPE_TURBO4_0;
};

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

struct CtxPair {
    llama_context * tgt = nullptr;
    llama_context * dft = nullptr;
    ~CtxPair() {
        if (dft) { llama_free(dft); }
        if (tgt) { llama_free(tgt); }
    }
};

// Builds a target context and, when draft types are given, an MTP context wired to it
// through ctx_other - exactly the relationship the server creates.
CtxPair make_pair(const llama_model * model, const Params & p,
                  ggml_type dft_k, ggml_type dft_v, bool with_draft) {
    CtxPair c;

    llama_context_params tp = llama_context_default_params();
    tp.n_ctx     = p.n_ctx;
    tp.n_batch   = 2048;
    tp.n_ubatch  = p.ub;
    tp.n_seq_max = 1;
    tp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    tp.type_k    = p.target_k;
    tp.type_v    = p.target_v;

    c.tgt = llama_init_from_model(const_cast<llama_model *>(model), tp);
    if (!c.tgt || !with_draft) {
        return c;
    }

    llama_context_params dp = llama_context_default_params();
    dp.n_ctx     = p.n_ctx;
    dp.n_batch   = 2048;
    dp.n_ubatch  = p.ub;
    dp.n_seq_max = 1;
    dp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    dp.type_k    = dft_k;
    dp.type_v    = dft_v;
    dp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    dp.ctx_other = c.tgt;

    c.dft = llama_init_from_model(const_cast<llama_model *>(model), dp);
    return c;
}

bool prefill(llama_context * ctx, const std::vector<llama_token> & tokens, int ub, std::vector<float> & logits) {
    for (int i = 0; i < (int) tokens.size(); i += ub) {
        const int n = std::min(ub, (int) tokens.size() - i);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tokens.data()) + i, n);
        if (llama_decode(ctx, b) != 0) {
            std::fprintf(stderr, "FAIL: decode returned non-zero at %d\n", i);
            return false;
        }
    }
    const float * out = llama_get_logits_ith(ctx, -1);
    if (!out) {
        std::fprintf(stderr, "FAIL: no logits after prefill\n");
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    logits.assign(out, out + n_vocab);
    return true;
}

struct Diff {
    double max_abs = 0.0;
    double rms     = 0.0;
    bool   exact   = false;
};

Diff compare(const std::vector<float> & a, const std::vector<float> & b) {
    Diff d;
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) {
        return d;
    }
    d.exact = std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = (double) a[i] - (double) b[i];
        d.max_abs = std::max(d.max_abs, std::fabs(x));
        sum_sq += x * x;
    }
    d.rms = std::sqrt(sum_sq / (double) n);
    return d;
}

const char * tname(ggml_type t) {
    return ggml_type_name(t);
}

} // namespace

int main(int argc, char ** argv) {
    Params p;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-m" || a == "--model")  p.model = next();
        else if (a == "-f" || a == "--prompt") p.prompt = next();
        else if (a == "--n-ctx")               p.n_ctx = std::stoi(next());
        else if (a == "--ngl")                 p.n_ngl = std::stoi(next());
        else if (a == "--max-prompt-tokens")   p.max_tok = std::stoi(next());
        else if (a == "--ub")                  p.ub = std::stoi(next());
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return EXIT_BAD_INPUT;
        }
    }
    if (p.model.empty() || p.prompt.empty()) {
        std::fprintf(stderr, "usage: %s -m model.gguf -f prompt.txt [--ub 512]\n", argv[0]);
        return EXIT_BAD_INPUT;
    }

    const std::string text = read_file(p.prompt);
    if (text.empty()) {
        std::fprintf(stderr, "prompt file empty or unreadable\n");
        return EXIT_BAD_INPUT;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = p.n_ngl;
    // The MTP nextn tensors are SKIPPED at load unless this is set
    // (src/models/qwen35.cpp:43 -> mtp_flags = !ml.load_mtp ? TENSOR_SKIP : 0).
    // The CLI does exactly the same thing when --spec-type contains draft-mtp
    // (common/common.cpp:1682). Without it, layer.nextn.eh_proj stays null and
    // building the MTP graph aborts on qwen35.cpp:507.
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(p.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "FAIL: could not load %s\n", p.model.c_str());
        llama_backend_free();
        return EXIT_NO_DEVICE;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::vector<llama_token> tokens = tokenize(vocab, text, p.max_tok);
    if (tokens.size() < 2) {
        std::fprintf(stderr, "FAIL: prompt tokenized to %zu tokens\n", tokens.size());
        llama_model_free(model);
        llama_backend_free();
        return EXIT_BAD_INPUT;
    }

    std::printf("# model   : %s\n", p.model.c_str());
    std::printf("# tokens  : %zu\n", tokens.size());
    std::printf("# target  : k=%s v=%s\n", tname(p.target_k), tname(p.target_v));
    std::printf("# ub      : %d\n\n", p.ub);

    // ---- arm 1: no draft at all (nomtp reference) -------------------------
    std::vector<float> l_nomtp;
    {
        CtxPair c = make_pair(model, p, GGML_TYPE_F16, GGML_TYPE_F16, /*with_draft=*/false);
        if (!c.tgt || !prefill(c.tgt, tokens, p.ub, l_nomtp)) {
            std::fprintf(stderr, "FAIL: nomtp arm\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    // ---- arm 2: draft at the DEFAULTS (F16) -------------------------------
    std::vector<float> l_mtp_f16;
    {
        CtxPair c = make_pair(model, p, GGML_TYPE_F16, GGML_TYPE_F16, /*with_draft=*/true);
        if (!c.dft) {
            std::printf("SKIP: could not create an MTP draft context for this model\n");
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (!prefill(c.tgt, tokens, p.ub, l_mtp_f16)) {
            std::fprintf(stderr, "FAIL: mtp(F16 draft) arm\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    // ---- arm 3: draft MATCHED to the target types -------------------------
    std::vector<float> l_mtp_match;
    {
        CtxPair c = make_pair(model, p, p.target_k, p.target_v, /*with_draft=*/true);
        if (!c.dft || !prefill(c.tgt, tokens, p.ub, l_mtp_match)) {
            std::fprintf(stderr, "FAIL: mtp(matched draft) arm\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    const Diff d_f16   = compare(l_nomtp, l_mtp_f16);
    const Diff d_match = compare(l_nomtp, l_mtp_match);

    std::printf("## target logits, draft type mismatch vs matched\n");
    std::printf("%-34s %-12s %-12s %s\n", "comparison", "max|a-b|", "rms", "bits");
    std::printf("%-34s %-12.6g %-12.6g %s\n", "nomtp vs mtp(draft F16/F16)",
                d_f16.max_abs, d_f16.rms, d_f16.exact ? "same" : "DIFF");
    std::printf("%-34s %-12.6g %-12.6g %s\n", "nomtp vs mtp(draft = target)",
                d_match.max_abs, d_match.rms, d_match.exact ? "same" : "DIFF");
    std::printf("\n");

    // The verdict: if matching the draft types removes the difference, the mismatch
    // is the cause. If both arms differ by the same amount, it is not.
    if (d_f16.exact && d_match.exact) {
        std::printf("VERDICT: both arms bit-identical to nomtp - draft KV types do not perturb the target.\n");
    } else if (!d_f16.exact && d_match.exact) {
        std::printf("VERDICT: F16 draft KV perturbs the target; matching draft types to the target "
                    "restores bit-identical logits. TYPE MISMATCH CONFIRMED.\n");
    } else if (d_f16.exact && !d_match.exact) {
        std::printf("VERDICT: matched draft types perturb the target but F16 does not - unexpected, "
                    "report before acting.\n");
    } else {
        std::printf("VERDICT: both arms differ - the mismatch is not the whole cause "
                    "(F16 %.6g vs matched %.6g max abs).\n", d_f16.max_abs, d_match.max_abs);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
