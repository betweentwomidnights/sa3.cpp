// npy_test.cpp -- latent and audio .npy files (src/npy.h).
#include "../src/npy.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

// Not assert(): Release builds define NDEBUG and would compile the checks away.
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)
#define CHECK_THROWS(expr) do { bool threw = false; try { (void)(expr); } catch (const std::exception&) { threw = true; } CHECK(threw); } while (0)

namespace fs = std::filesystem;

// Writes a .npy by hand, so reading is tested against the format and not against our own writer.
static void write_raw(const fs::path& p, const std::string& descr, bool fortran, const std::string& shape,
                      const void* data, size_t bytes) {
    std::string h = "{'descr': '" + descr + "', 'fortran_order': " + (fortran ? "True" : "False") +
                    ", 'shape': " + shape + ", }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::ofstream f(p, std::ios::binary);
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    f.write((const char*)magic, 8);
    const uint16_t len = (uint16_t)h.size();
    const unsigned char le[2] = {(unsigned char)(len & 0xff), (unsigned char)(len >> 8)};
    f.write((const char*)le, 2);
    f.write(h.data(), (std::streamsize)h.size());
    f.write((const char*)data, (std::streamsize)bytes);
}

int main() {
    // A directory name with a space and a non-ASCII letter, as a Windows home folder can have.
    const fs::path dir = fs::temp_directory_path() / fs::u8path("sa3 npy \xc3\xa5");
    fs::remove_all(dir);
    fs::create_directories(dir);

    // latent round trip: 4 frames of 3 channels, time-major in memory
    std::vector<float> z(12);
    for (int i = 0; i < 12; i++) z[(size_t)i] = 0.25f * (float)i - 1.0f;
    sa3::npy::write_latent(dir / "z.npy", z.data(), 4, 3);
    int T = 0;
    std::vector<float> back = sa3::npy::read_latent(dir / "z.npy", 3, T);
    CHECK(T == 4);
    CHECK(back == z);

    // a C-order (channels, frames) file, as numpy writes by default, comes back time-major
    const float c_order[12] = {0, 1, 2, 3,  10, 11, 12, 13,  20, 21, 22, 23};
    write_raw(dir / "c.npy", "<f4", false, "(3, 4)", c_order, sizeof c_order);
    back = sa3::npy::read_latent(dir / "c.npy", 3, T);
    CHECK(T == 4);
    const std::vector<float> want = {0, 10, 20,  1, 11, 21,  2, 12, 22,  3, 13, 23};
    CHECK(back == want);

    // float16, the precision the Python side stores z0 in
    const uint16_t half[2] = {0x3800, 0xC000};   // 0.5, -2.0
    write_raw(dir / "h.npy", "<f2", false, "(1, 2)", half, sizeof half);
    back = sa3::npy::read_latent(dir / "h.npy", 1, T);
    CHECK(T == 2 && back[0] == 0.5f && back[1] == -2.0f);

    // bad files are errors, never garbage
    CHECK_THROWS(sa3::npy::read_latent(dir / "c.npy", 256, T));            // wrong channel count
    write_raw(dir / "d1.npy", "<f4", false, "(12,)", c_order, sizeof c_order);
    CHECK_THROWS(sa3::npy::read_latent(dir / "d1.npy", 3, T));             // not 2-D
    write_raw(dir / "short.npy", "<f4", false, "(3, 4)", c_order, 20);
    CHECK_THROWS(sa3::npy::read_latent(dir / "short.npy", 3, T));          // truncated
    write_raw(dir / "huge.npy", "<f4", false, "(3, 4000000000)", c_order, sizeof c_order);
    CHECK_THROWS(sa3::npy::read_latent(dir / "huge.npy", 3, T));           // absurd shape, no giant allocation
    write_raw(dir / "i.npy", "<i4", false, "(3, 4)", c_order, sizeof c_order);
    CHECK_THROWS(sa3::npy::read_latent(dir / "i.npy", 3, T));              // not a float type
    CHECK_THROWS(sa3::npy::read_latent(dir / "missing.npy", 3, T));

    // a NaN or Inf is refused and leaves no file behind
    std::vector<float> bad = z;
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS((sa3::npy::write_latent(dir / "nan.npy", bad.data(), 4, 3), 0));
    bad[5] = std::numeric_limits<float>::infinity();
    CHECK_THROWS((sa3::npy::write_latent(dir / "nan.npy", bad.data(), 4, 3), 0));
    CHECK(!fs::exists(dir / "nan.npy"));
    CHECK(!fs::exists(dir / "nan.npy.part"));

    // conditioning: (tokens, dim), row by row whatever the order in the file
    const std::vector<float> cond = {1, 2, 3,  4, 5, 6};
    sa3::npy::write_cond(dir / "cond.npy", cond.data(), 2, 3);
    CHECK(sa3::npy::read_cond(dir / "cond.npy", 2, 3) == cond);
    const float by_column[6] = {1, 4,  2, 5,  3, 6};
    write_raw(dir / "condf.npy", "<f4", true, "(2, 3)", by_column, sizeof by_column);
    CHECK(sa3::npy::read_cond(dir / "condf.npy", 2, 3) == cond);
    CHECK_THROWS(sa3::npy::read_cond(dir / "cond.npy", 3, 2));             // transposed
    const float inf_cond[2] = {1, std::numeric_limits<float>::infinity()};
    write_raw(dir / "condi.npy", "<f4", false, "(1, 2)", inf_cond, sizeof inf_cond);
    CHECK_THROWS(sa3::npy::read_cond(dir / "condi.npy", 1, 2));

    // planar audio round trip
    const std::vector<float> a = {0.1f, 0.2f, 0.3f,  -0.1f, -0.2f, -0.3f};
    sa3::npy::write_planar(dir / "a.npy", a.data(), 2, 3);
    int ch = 0, n = 0;
    CHECK(sa3::npy::read_planar(dir / "a.npy", ch, n) == a);
    CHECK(ch == 2 && n == 3);

    // left for the Python cross-check, then removed by it
    fprintf(stdout, "npy_test: ok %s\n", (dir / "z.npy").u8string().c_str());
    return 0;
}
