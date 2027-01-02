// cond_sample_test.cpp -- conditioning sampled from a pool of prompts (src/cond_sample.h), and the files a pool
// is read from (src/prompt_pool.h).
#include "../src/cond_sample.h"
#include "../src/prompt_pool.h"

#include <cstdio>
#include <set>
#include <tuple>

// Not assert(): Release builds define NDEBUG and would compile the checks away.
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

static sa3::CondSample sample(const char* sampler, size_t prompts) {
    sa3::CondSample s;
    s.sampler = sampler;
    for (size_t i = 0; i < prompts; ++i) s.prompts.push_back("prompt " + std::to_string(i));
    return s;
}

int main() {
    // what is refused
    CHECK(sa3::cond_sample_error(sample("cross", 1), 256).empty() && sa3::cond_sample_error(sample("bag", 1), 256).empty());
    CHECK(!sa3::cond_sample_error(sample("pca", 2), 256).empty());
    CHECK(!sa3::cond_sample_error(sample("cross", 0), 256).empty());
    CHECK(!sa3::cond_sample_error(sample("cross", sa3::kMaxPoolPrompts + 1), 256).empty());
    for (auto [tokens, sources, temperature] : {std::tuple(257, 0, 1.0f), std::tuple(-1, 0, 1.0f), std::tuple(0, 3, 1.0f),
                                                std::tuple(0, 0, 2.0f), std::tuple(1, 2, 1.0f)}) {
        sa3::CondSample s = sample("cross", 2);
        s.tokens = tokens; s.sources = sources; s.temperature = temperature;
        CHECK(!sa3::cond_sample_error(s, 256).empty());
    }
    sa3::CondSample hot = sample("bag", 2);
    hot.temperature = NAN;
    CHECK(!sa3::cond_sample_error(hot, 256).empty());

    // the plan: repeatable, distinct sources, and a set length changes nothing else
    sa3::CondSample s = sample("cross", 6);
    const std::vector<int> lengths = {4, 9, 2, 7, 5, 3};
    std::set<std::vector<int>> draws;
    for (uint64_t seed = 0; seed < 50; ++seed) {
        s.seed = seed; s.tokens = 0;
        const sa3::CondPlan a = sa3::plan_cond_sample(s, lengths);
        CHECK(a.sources == sa3::plan_cond_sample(s, lengths).sources && a.sources.size() == 3);
        CHECK(std::set<int>(a.sources.begin(), a.sources.end()).size() == 3);
        CHECK(a.tokens == 3 || std::count(lengths.begin(), lengths.end(), a.tokens));
        s.tokens = 40;
        const sa3::CondPlan b = sa3::plan_cond_sample(s, lengths);
        CHECK(b.tokens == 40 && b.sources == a.sources);
        draws.insert(a.sources);
    }
    CHECK(draws.size() > 20);
    CHECK(sa3::plan_cond_sample(sample("cross", 2), {1, 1}).sources.size() == 2);      // 3 of a pool of 2
    CHECK(sa3::plan_cond_sample(sample("bag", 6), lengths).sources.size() == 6);       // bag uses the whole pool
    CHECK(sa3::plan_cond_sample(sample("cross", 6), {1, 1, 1, 1, 1, 1}).tokens == 3);   // room for every source
    s.tokens = 2;
    CHECK(sa3::plan_cond_sample(s, lengths).sources.size() == 2);

    // cross: prompt p, token t is the row {p, t}
    const std::vector<float> p0 = {0, 0,  0, 1,  0, 2}, p1 = {1, 0,  1, 1};
    sa3::Rng rng(5), again(5);
    const std::vector<float> x = sa3::sample_cross({&p0, &p1}, 2, 10, rng);
    CHECK(x == sa3::sample_cross({&p0, &p1}, 2, 10, again) && x.size() == 20);
    for (int i = 0; i < 10; ++i) CHECK(x[i * 2] == (float)(i % 2));                     // dealt in turn
    CHECK((std::set<float>{x[1], x[5], x[9]} == std::set<float>{0, 1, 2}));             // none twice before all once
    CHECK((std::set<float>{x[3], x[7]} == std::set<float>{0, 1}) && x[11] == x[3]);     // then over again

    // bag: the mean and covariance of the pool's tokens, scaled by the temperature
    const std::vector<float> a = {1, 0,  3, 4,  5, 2}, b = {3, 2};                     // mean {3, 2}, covariance {8, 4; 4, 8}/3
    for (float temperature : {0.0f, 1.0f, 2.0f}) {
        const int n = 40000;
        const std::vector<float> y = sa3::sample_bag({&a, &b}, 2, n, temperature, rng);
        double m0 = 0, m1 = 0, c00 = 0, c01 = 0, c11 = 0;
        for (int i = 0; i < n; ++i) { m0 += y[i * 2] / (double)n; m1 += y[i * 2 + 1] / (double)n; }
        for (int i = 0; i < n; ++i) {
            const double u = y[i * 2] - m0, v = y[i * 2 + 1] - m1;
            c00 += u * u / n; c01 += u * v / n; c11 += v * v / n;
        }
        const double t2 = (double)temperature * temperature;
        CHECK(std::fabs(m0 - 3) < 0.06 && std::fabs(m1 - 2) < 0.06);
        CHECK(std::fabs(c00 - 8 * t2 / 3) < 0.15 * t2 + 1e-9 && std::fabs(c11 - 8 * t2 / 3) < 0.15 * t2 + 1e-9);
        CHECK(std::fabs(c01 - 4 * t2 / 3) < 0.15 * t2 + 1e-9);
    }
    const std::vector<float> one = {7, 8};
    CHECK(sa3::sample_bag({&one}, 2, 1, 1.0f, rng) == one);                             // a single token has no spread

    // pool files
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "sa3-cond-sample-test";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "pool.json") << R"({"dice": {"drums": ["Break, 174 BPM", "fill"], "instrumental": ["fill", "pads"]}})";
    std::ofstream(dir / "pool.txt") << "FILL\r\n\n  \nkeys, 90 bpm \n";
    std::ofstream(dir / "other.json") << "[]";
    std::vector<std::string> pool;
    CHECK(sa3::load_prompt_file(dir / "pool.json", pool) && (pool == std::vector<std::string>{"Break", "fill", "pads"}));
    CHECK(sa3::load_prompt_file(dir / "pool.txt", pool) && pool.size() == 4 && pool[3] == "keys, 90 bpm");
    CHECK(!sa3::load_prompt_file(dir / "other.json", pool) && !sa3::load_prompt_file(dir / "none.txt", pool));
    std::filesystem::remove_all(dir);

    printf("cond_sample_test: ok\n");
    return 0;
}
