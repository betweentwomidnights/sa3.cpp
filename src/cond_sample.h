// cond_sample.h -- text conditioning sampled from a pool of prompts instead of encoded from one.
// The DiT reads its text tokens as an unordered bag (no positions), so any set of token vectors is a
// valid input. After the `cross` and `bag` samplers of github.com/aiXander/AI_Audio.
#pragma once

#include "rng.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace sa3 {

inline constexpr size_t kMaxPoolPrompts = 512;

struct CondSample {
    std::string sampler = "cross";       // "cross": real tokens of a few prompts; "bag": new tokens like the pool's
    std::vector<std::string> prompts;    // the pool
    uint64_t seed = 0;
    int   tokens = 0;                    // how many to make; 0 = the length of a random prompt in the pool
    int   sources = 0;                   // cross: prompts to draw from; 0 = 3, or fewer if the pool or `tokens` is smaller
    float temperature = 1.0f;            // bag: distance from the pool's mean token; 1 = the pool's own spread
};

inline std::string cond_sample_error(const CondSample& s, int max_tokens) {
    if (s.sampler != "cross" && s.sampler != "bag") return "sampler must be cross or bag";
    if (s.prompts.empty()) return "the prompt pool is empty";
    if (s.prompts.size() > kMaxPoolPrompts) return "the prompt pool holds more than " + std::to_string(kMaxPoolPrompts) + " prompts";
    if (s.tokens < 0 || s.tokens > max_tokens) return "tokens must be 1 to " + std::to_string(max_tokens);
    if (s.sources < 0 || (size_t)s.sources > s.prompts.size()) return "sources must be 1 to the number of prompts in the pool";
    if (s.tokens && s.sources > s.tokens) return "tokens must be at least sources";
    if (s.sampler == "bag" && s.sources) return "sources is for the cross sampler";
    if (!(s.temperature >= 0.0f && s.temperature <= 10.0f)) return "temperature must be 0 to 10";
    if (s.sampler == "cross" && s.temperature != 1.0f) return "temperature is for the bag sampler";
    return "";
}

// The random choices of a sample that need only the pool's prompt lengths, so `cross` encodes just its sources.
struct CondPlan {
    int tokens = 0;
    std::vector<int> sources;            // pool indices the sample is made from
    Rng rng{0};                          // continues into the sampler
};

// `lengths`: tokens per pool prompt, each > 0. The length is drawn even when given, so setting it keeps the rest.
inline CondPlan plan_cond_sample(const CondSample& s, const std::vector<int>& lengths) {
    CondPlan plan;
    plan.rng = Rng(s.seed);
    const int n = (int)lengths.size();
    const int drawn = lengths[plan.rng.g() % (uint32_t)n];
    plan.tokens = s.tokens > 0 ? s.tokens : drawn;
    plan.sources.resize((size_t)n);
    std::iota(plan.sources.begin(), plan.sources.end(), 0);
    if (s.sampler == "cross") {
        const int k = s.sources > 0 ? s.sources : std::min({3, n, s.tokens > 0 ? s.tokens : 3});
        plan.tokens = std::max(plan.tokens, k);      // every source gives at least one
        for (int i = 0; i < k; ++i) std::swap(plan.sources[i], plan.sources[i + plan.rng.g() % (uint32_t)(n - i)]);
        plan.sources.resize((size_t)k);
    }
    return plan;
}

// Deals the tokens of `rows` (one [n][dim] table per source) round-robin, each source in shuffled order and
// starting over when it runs out.
inline std::vector<float> sample_cross(const std::vector<const std::vector<float>*>& rows, int dim, int tokens, Rng& rng) {
    std::vector<std::vector<int>> decks;
    for (const auto* r : rows) {
        std::vector<int> deck(r->size() / (size_t)dim);
        std::iota(deck.begin(), deck.end(), 0);
        for (size_t i = deck.size(); i > 1; --i) std::swap(deck[i - 1], deck[rng.g() % (uint32_t)i]);
        decks.push_back(std::move(deck));
    }
    std::vector<float> out;
    out.reserve((size_t)tokens * dim);
    for (size_t i = 0; i < (size_t)tokens; ++i) {
        const size_t k = i % rows.size();
        const float* row = rows[k]->data() + (size_t)decks[k][(i / rows.size()) % decks[k].size()] * dim;
        out.insert(out.end(), row, row + dim);
    }
    return out;
}

// Gaussian with the mean and covariance of every token in `rows`. A random weighting of the centred tokens
// has exactly that covariance, so no matrix has to be factored.
inline std::vector<float> sample_bag(const std::vector<const std::vector<float>*>& rows, int dim, int tokens,
                                     float temperature, Rng& rng) {
    size_t n = 0;
    std::vector<double> sum((size_t)dim);
    for (const auto* r : rows) {
        n += r->size() / (size_t)dim;
        for (size_t i = 0; i < r->size(); ++i) sum[i % (size_t)dim] += (*r)[i];
    }
    std::vector<float> mean((size_t)dim);
    for (int d = 0; d < dim; ++d) mean[d] = (float)(sum[d] / (double)n);
    const float scale = n > 1 ? temperature / std::sqrt((float)(n - 1)) : 0.0f;

    std::vector<float> out((size_t)tokens * dim);
    for (int t = 0; t < tokens; ++t) {
        float* y = out.data() + (size_t)t * dim;
        std::copy(mean.begin(), mean.end(), y);
        for (const auto* r : rows)
            for (size_t at = 0; at < r->size(); at += (size_t)dim) {
                const float w = scale * rng.normal(), *x = r->data() + at;
                for (int d = 0; d < dim; ++d) y[d] += w * (x[d] - mean[d]);
            }
    }
    return out;
}

}  // namespace sa3
