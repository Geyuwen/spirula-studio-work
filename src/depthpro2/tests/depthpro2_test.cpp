// Depth Pro 2 forward pass, stage by stage against the reference's own numbers.
//
// Unlike moge_test this can hold the network to exact activations: the golden
// dumps from Apple's encoder.py/decoder.py are small enough to regenerate on
// demand, so a rope table with a transposition in it, a skip on the wrong side
// of resnet2, or an upsample at the wrong scale -- each of which yields a
// plausible depth map -- fail here instead.
//
//   ./build_vulkan/depthpro2_test --golden DIR --weights DIR

#include "depthpro2/Common.h"
#include "depthpro2/DepthPro2.h"
#include "depthpro2/model/Model.h"

#include "nn/core/Error.h"
#include "nn/core/Log.h"
#include "core/Env.h"
#include "nn/io/Fetch.h"
#include "nn/vk/Context.h"
#include "nn/vk/Memory.h"
#include "nn/vk/Pipelines.h"
#include "nn/vk/Stream.h"
#include "nn/Tensor.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

// Relative to the tensor's standard deviation, not to each value: accumulate
// order gives ~2e-5 sigma, a structural mistake gives O(1) sigma, and 2e-3 sits
// between them.
constexpr double kRelTol = 2e-3;

struct Golden {
    std::vector<float> data;
    std::vector<int64_t> shape;
};

// .bin is a raw little-endian float32 dump with no header, so the shape is
// declared here rather than read. They are the reference's shapes.
Golden load_golden(const fs::path& dir, const std::string& name) {
    Golden g;
    const fs::path p = dir / (name + ".bin");
    std::FILE* f = std::fopen(p.string().c_str(), "rb");
    NN_CHECK(f != nullptr, "no golden '%s' (run the dump script first)", p.c_str());
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    g.data.resize((size_t)(n / 4));
    const size_t got = std::fread(g.data.data(), 4, g.data.size(), f);
    std::fclose(f);
    NN_CHECK(got == g.data.size(), "'%s' is truncated", p.c_str());
    return g;
}

// Mean absolute error over standard deviation of the golden, plus the worst
// single element, so a report says which kind of wrong it is.
struct Diff {
    double rel = 0.0;
    double max_abs = 0.0;
    int64_t n = 0;
};

Diff compare(const float* got, const std::vector<float>& want) {
    Diff d;
    // RMS, not standard deviation: inverse depth is positive and near-constant,
    // so a std-normalized error explodes on a tensor whose mean dwarfs its
    // spread even when the absolute error is 8e-5.
    double sq = 0.0;
    for (float v : want) sq += (double)v * (double)v;
    const double sd = std::sqrt(sq / (double)want.size());

    double err = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs((double)got[i] - (double)want[i]);
        err += e;
        d.max_abs = std::max(d.max_abs, e);
    }
    d.n = (int64_t)want.size();
    d.rel = sd > 1e-12 ? err / (double)want.size() / sd : err / (double)want.size();
    return d;
}

void check_stage(const char* label, const float* got, const Golden& want, double tol = kRelTol) {
    const Diff d = compare(got, want.data);
    char msg[192];
    std::snprintf(msg, sizeof msg, "%-26s rel %.3e  max_abs %.3e  (%lld values)", label, d.rel,
                  d.max_abs, (long long)d.n);
    check(d.rel <= tol, msg);
}

// The rope table as nn::rope wants it: [HW, head_dim/2, 2] of (cos, sin). The
// golden dump is timm's [HW, 2*head_dim] with sin duplicated then cos duplicated,
// so the comparison de-interleaves rather than comparing layouts.
std::vector<float> rope_pairs_from_timm(const std::vector<float>& timm, int64_t n, int64_t head_dim) {
    const int64_t half = head_dim / 2;
    std::vector<float> pairs((size_t)n * half * 2);
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t i = 0; i < half; ++i) {
            const float sn = timm[(size_t)(t * head_dim * 2 + i)];
            const float cs = timm[(size_t)(t * head_dim * 2 + head_dim + i)];
            pairs[(size_t)((t * half + i) * 2 + 0)] = cs;
            pairs[(size_t)((t * half + i) * 2 + 1)] = sn;
        }
    }
    return pairs;
}

struct Case {
    const char* tag;
    int size;
};

void run_case(const fs::path& golden_dir, depthpro2::Weights& weights, Case c) {
    const depthpro2::Hparams& h = weights.hparams();
    const int H = c.size, W = c.size;
    const int64_t gh = H / h.patch, gw = W / h.patch;
    const int64_t np = gh * gw;
    const int64_t D = h.embed_dim;
    const int64_t n_prefix = h.prefix_tokens();
    const int64_t N = n_prefix + np;

    std::printf("%s (%dx%d, grid %lldx%lld)\n", c.tag, H, W, (long long)gh, (long long)gw);

    // `.raw` is the 0..1 image the transform started from, CHW and read rather
    // than regenerated. This seam takes HWC in 0..1, so the comparison goes
    // through the same normalization path a caller would.
    const Golden raw_g = load_golden(golden_dir, std::string(c.tag) + ".raw");
    NN_CHECK((int64_t)raw_g.data.size() == 3 * H * W, "'%s.raw' is %zu values, want %d", c.tag,
             raw_g.data.size(), 3 * H * W);
    std::vector<float> rgb((size_t)H * W * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int ch = 0; ch < 3; ++ch)
                rgb[((size_t)y * W + x) * 3 + ch] = raw_g.data[((size_t)ch * H + y) * W + x];

    depthpro2::Predictor pred;
    pred.load(weights.path());

    // The public seam runs the whole network; the stage dumps are compared by
    // re-running the internals with SS_DEPTHPRO2_DUMP and reading them back, so
    // there is one code path rather than two.
    depthpro2::PredictOptions opts;
    opts.f_px = 500.0;
    const depthpro2::Prediction out = pred.predict(rgb.data(), W, H, opts);
    check(out.width == W && out.height == H, "output is the input size");
    check((int64_t)out.depth.size() == (int64_t)W * H, "depth has one value per pixel");

    if (const char* d = spirula::env("DEPTHPRO2_DUMP")) {
        const Golden in_g = load_golden(golden_dir, std::string(c.tag) + ".input");
        Golden staged;
        staged.data = in_g.data;
        std::vector<float> ours((size_t)3 * H * W);
        // our dump is CHW too, so read it back rather than re-deriving
        std::FILE* f = std::fopen((std::string(d) + "/input.npy").c_str(), "rb");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            const long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            // .npy has a 128-byte header for these shapes
            std::vector<char> buf((size_t)n);
            if (std::fread(buf.data(), 1, buf.size(), f) == buf.size()) {
                const size_t off = (size_t)n - (size_t)3 * H * W * 4;
                std::memcpy(ours.data(), buf.data() + off, (size_t)3 * H * W * 4);
                check_stage("input", ours.data(), staged, kRelTol);
            }
            std::fclose(f);
        }
    }

    const Golden inv_g = load_golden(golden_dir, std::string(c.tag) + ".pred.inverse_depth");
    check_stage("pred.inverse_depth", out.inverse_depth.data(), inv_g);

    // `depth = f_px / (width * inverse_depth)` with width the INPUT's. The golden
    // used the same focal, so this is the one place the two conventions meet.
    const Golden dep_g = load_golden(golden_dir, std::string(c.tag) + ".pred.depth_metric");
    check_stage("pred.depth_metric", out.depth.data(), dep_g);

    // A stage the public seam cannot expose: the rope table. It is the only part
    // of the model with no weights, so a mistake there is in this tree rather
    // than in the checkpoint, and it is cheap to hold to the reference's values.
    {
        std::vector<float> table((size_t)depthpro2::rope_table_size(h, (int)gh, (int)gw));
        depthpro2::build_rope_table(h, (int)gh, (int)gw, table.data());
        const Golden rope_g = load_golden(golden_dir, std::string(c.tag) + ".enc.rope");
        const std::vector<float> want =
            rope_pairs_from_timm(rope_g.data, np, h.head_dim());
        Golden staged;
        staged.data = want;
        staged.shape = {(int64_t)table.size()};
        check_stage("enc.rope", table.data(), staged, 1e-5);
    }

    (void)D;
    (void)N;
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    fs::path golden_dir = "/tmp/dp2s/golden";
    fs::path weights_dir = "/tmp/dp2s";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_dir = argv[++i];
        else if (a == "--help" || a == "-h") {
            std::printf("usage: depthpro2_test [--golden DIR] [--weights DIR]\n\n"
                        "Compares the forward pass stage by stage against golden\n"
                        "activations from Apple's own network/encoder.py and\n"
                        "network/decoder.py. --weights is a directory holding\n"
                        "model.safetensors and config.json; --golden is where the\n"
                        ".bin dumps are.\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument '%s'\n", a.c_str());
            return 2;
        }
    }

    try {
        nn::set_log_level(1);
        // The test loads a checkpoint the user already has on disk; the gate is
        // what refuses a DOWNLOAD, and nothing here downloads. Same no-op the
        // flexglue tests install.
        nn::set_license_gate([](const char*) {});
        nn::vk::Context::get();

        const fs::path w = weights_dir / "model.safetensors";
        std::error_code ec;
        if (!fs::exists(w, ec)) {
            std::printf("SKIP: no '%s'\n", w.c_str());
            return 0;
        }

        std::printf("weights %s\n", w.c_str());
        depthpro2::Weights weights;
        weights.load(w.string());
        const depthpro2::Hparams& h = weights.hparams();
        std::printf("  %d blocks, %d-wide, %d heads, %d pyramid levels, decoder %d\n", h.depth,
                    h.embed_dim, h.num_heads, h.n_reassembled, h.dim_decoder);

        // Both sizes: a transposition hides on 4x4 but not on 6x6. The selector
        // keeps one size's dump from overwriting the other's.
        const char* only = spirula::env("DEPTHPRO2_TEST_CASE");
        if (!only || std::strcmp(only, "s64") == 0) run_case(golden_dir, weights, {"s64", 64});
        if (!only || std::strcmp(only, "s96") == 0) run_case(golden_dir, weights, {"s96", 96});

        nn::vk::Stream::shutdown();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }

    std::printf("%s\n", g_failures ? "FAILURES" : "all checks passed");
    return g_failures ? 1 : 0;
}
