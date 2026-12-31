// MTP draft accuracy on a fixed text: the same positions and the same tokens for every build and setting.
// usage: forced <common args> -f TEXT ; env PREFIX (prompt tokens), SKIP (tokens to drop after the first KEEP), STEPS (drafts), OUT (one line per draft) ; or TOKENS (see below) and OUT
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    const auto lim = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max         = lim.total;
    params.n_outputs_max_per_seq = lim.per_seq;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * tgt = init->context();
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(init->model()));

    common_params params_dft = common_base_params_to_speculative(params);
    auto spec_init = common_speculative_init_from_params(params_dft, init->model(), tgt);
    llama_context * dft = spec_init->context();
    params.speculative.draft.ctx_tgt = tgt;
    params.speculative.draft.ctx_dft = dft;
    common_speculative * spec = common_speculative_init(params.speculative, 1);
    GGML_ASSERT(spec != nullptr && dft != nullptr);

    // TOKENS: file with one "token flag" line per token, the drafts start at the first flag 1 and run to the end
    llama_tokens text;
    int prefix = 0;
    int steps  = 0;
    if (const char * path = getenv("TOKENS")) {
        FILE * ft = fopen(path, "r");
        GGML_ASSERT(ft);
        int id;
        int flag;
        while (fscanf(ft, "%d %d", &id, &flag) == 2) {
            if (flag == 1 && prefix == 0) {
                prefix = (int) text.size() - 1;
            }
            text.push_back(id);
        }
        fclose(ft);
        steps = ((int) text.size() - prefix - 8)/2;
    } else {
        prefix = atoi(getenv("PREFIX"));
        steps  = atoi(getenv("STEPS"));
        text   = common_tokenize(tgt, params.prompt, true, true);
        if (getenv("SKIP")) {
            // same text positions with a shorter context
            const int keep = getenv("KEEP") ? atoi(getenv("KEEP")) : 0;
            text.erase(text.begin() + keep, text.begin() + keep + atoi(getenv("SKIP")));
        }
    }
    GGML_ASSERT(prefix > 0 && (int) text.size() >= prefix + 2*steps + 8);

    auto feed = [&](int p0, int n, bool out) {
        common_batch batch(tgt);
        for (int i = 0; i < n; ++i) {
            batch.add(text[p0 + i], p0 + i, 0, out);
        }
        GGML_ASSERT(llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec, batch));
    };

    for (int p = 0; p < prefix; p += params.n_batch) {
        feed(p, std::min(params.n_batch, prefix - p), false);
    }
    llama_tokens past(text.begin(), text.begin() + prefix);
    common_speculative_begin(spec, 0, past);

    FILE * f = fopen(getenv("OUT"), "w");
    int p = prefix; // position of the last known token, not decoded yet
    for (int i = 0; i < steps; ++i) {
        llama_tokens draft;
        auto & dp = common_speculative_get_draft_params(spec, 0);
        dp = {};
        dp.drafting = true;
        dp.n_max    = 2;
        dp.pos0     = p;
        dp.id_last  = text[p];
        dp.prompt   = &past;
        dp.result   = &draft;
        common_speculative_draft(spec);
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(dft), 0, p, -1));

        // known tokens in a fixed pattern of batch sizes instead of the drafts
        const int n = 1 + i % 3;
        feed(p, n, true);
        const float * logits = llama_get_logits_ith(tgt, 0);
        const int best = std::max_element(logits, logits + n_vocab) - logits;
        common_speculative_accept(spec, 0, n - 1);
        fprintf(f, "%d %d %d %d %d %d\n", p, draft.size() > 0 ? draft[0] : -1, draft.size() > 1 ? draft[1] : -1, best, text[p + 1], text[p + 2]);
        past.insert(past.end(), text.begin() + p, text.begin() + p + n);
        p += n;
    }
    fclose(f);
    common_speculative_free(spec);
    printf("FORCED_DONE\n");
    return 0;
}
