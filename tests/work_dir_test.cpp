// work_dir_test.cpp -- request file names stay inside the server's work folder (src/work_dir.h).
#include "../src/work_dir.h"

#include <cstdio>
#include <string>

// Not assert(): Release builds define NDEBUG and would compile the checks away.
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

int main() {
    const std::string dir = "/tmp/forge work";
    std::filesystem::path out;
    std::string error;

    for (const char* ok : {"a.npy", "gen_0001.z0.npy", "A-b_c.9"}) {
        CHECK(sa3::work_file(dir, ok, out, error));
        CHECK(out == std::filesystem::u8path(dir) / ok);
    }

    for (const char* bad : {"", ".", "..", ".hidden", "a.npy.", "a/b", "a\\b", "/etc/x", "C:x", "a b", "../a", "a\n"}) {
        error.clear();
        CHECK(!sa3::work_file(dir, bad, out, error));
        CHECK(!error.empty());
    }
    CHECK(!sa3::work_file(dir, std::string(129, 'a'), out, error));
    CHECK(sa3::work_file(dir, std::string(128, 'a'), out, error));
    CHECK(!sa3::work_file(dir, std::string("a\0b", 3), out, error));

    CHECK(sa3::same_work_file("a.npy", "A.NPY"));
    CHECK(!sa3::same_work_file("a.npy", "b.npy"));
    CHECK(!sa3::same_work_file("a.npy", ""));

    // no work folder configured: every name is refused
    error.clear();
    CHECK(!sa3::work_file("", "a.npy", out, error));
    CHECK(error.find("--work-dir") != std::string::npos);

    fprintf(stdout, "work_dir_test: ok\n");
    return 0;
}
