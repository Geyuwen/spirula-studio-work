// The public surface: a checkpoint, an arena, and one image at a time.
//
// The three silent failures this file exists to avoid, all in the reference's
// pre- and post-processing rather than its network: ImageNet mean/std (not 0.5),
// replication padding (not zeros -- a black border reads as "very far away" and
// the patch embedding has already seen it), and `depth = f_px/(width*inv)` with
// `width` the INPUT's, not the padded tensor's. README.md has the reasoning.

#include "depthpro2/DepthPro2.h"

#include "depthpro2/Common.h"
#include "depthpro2/model/Fetch.h"
#include "depthpro2/model/Model.h"
#include "nn/Ops.h"
#include "nn/vk/Stream.h"

#include "core/Env.h"
#include "external/npy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace depthpro2 {
namespace {

using nn::DType;
using nn::Tensor;

// Resolved and created once: every dump after the first would otherwise race to
// make the same directory, and npy::write_npy throws rather than creating one
// for itself.
const char* dump_dir() {
    static const char* dir = [] {
        const char* d = spirula::env("DEPTHPRO2_DUMP");
        if (d) {
            std::error_code ec;
            std::filesystem::create_directories(d, ec);
        }
        return d;
    }();
    return dir;
}

void write_npy(const char* name, const float* data, const std::vector<int64_t>& shape) {
    npy::shape_t s;
    for (int64_t d : shape) s.push_back((unsigned long)d);
    npy::npy_data_ptr<float> d{data, s, false};
    npy::write_npy(std::string(dump_dir()) + "/" + name + ".npy", d);
}

// The one-pixel source of a replicate pad: the nearest real column or row, which
// is what torch's mode="replicate" means and what a clamp expresses here.
int clamp_index(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

}  // namespace

bool dump_enabled() { return dump_dir() != nullptr; }

void dump_tensor(const char* name, const Tensor& t, const std::vector<int64_t>& shape) {
    if (!dump_dir()) return;
    std::vector<float> host((size_t)t.numel());
    nn::tensor_to_host(t, host.data(), t.numel());
    write_npy(name, host.data(), shape);
}

Model::~Model() = default;

struct Predictor::Impl {
    Model model;
};

Predictor::Predictor() : impl_(new Impl) {}
Predictor::~Predictor() { delete impl_; }

int Predictor::patchSize() { return 16; }
int Predictor::sizeGranularity() { return 32; }

// Unlike sam/, aliked/ and metric3d/ this library carries no SPIR-V of its own
// -- every kernel it runs is a general op -- so there is no module set to
// register here (nn/vk/Pipelines.cpp registers the inference layer's).
void Predictor::load(const std::string& model) {
    const ResolvedModel r = resolve_model(model);
    impl_->model.weights.loadWithConfig(r.weights, [&] {
        std::FILE* f = std::fopen(r.config.c_str(), "rb");
        NN_CHECK(f != nullptr, "'%s' has no config.json beside it", r.weights.c_str());
        std::string text;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        std::fclose(f);
        return text;
    }());
}

bool Predictor::loaded() const { return impl_->model.weights.loaded(); }

uint64_t Predictor::deviceBytes() const { return impl_->model.weights.deviceBytes(); }

Prediction Predictor::predict(const float* rgb, int width, int height,
                              const PredictOptions& opts) {
    Model& m = impl_->model;
    const Hparams& h = m.weights.hparams();
    NN_CHECK(m.weights.loaded(), "depthpro2::Predictor::predict before load()");
    NN_CHECK(rgb != nullptr && width > 0 && height > 0,
             "depthpro2::Predictor::predict: empty image");
    NN_CHECK(width >= h.patch && height >= h.patch,
             "%dx%d is smaller than one %dx%d patch", width, height, h.patch, h.patch);

    // Pad up to the granularity by replication, remember what to crop off.
    const int64_t pad_w = (h.kInputMultiple - width % h.kInputMultiple) % h.kInputMultiple;
    const int64_t pad_h = (h.kInputMultiple - height % h.kInputMultiple) % h.kInputMultiple;
    const int64_t W = width + pad_w, H = height + pad_h;
    const int64_t gh = H / h.patch, gw = W / h.patch;

    m.arena.reserve(planArenaBytes(h, gh, gw, H, W));
    const uint64_t reserved = m.arena.capacity();
    vk::ArenaScope root(m.arena);

    // ---- the input ---------------------------------------------------------
    // (x - mean) / std with the replicated border written in the same pass, so
    // the upload stays one copy of the padded size.
    Tensor image = nn::arena_tensor(m.arena, DType::F32, H, W, 3);
    {
        std::vector<float> host((size_t)H * W * 3);
        const float sc[3] = {1.0f / h.image_std[0], 1.0f / h.image_std[1],
                             1.0f / h.image_std[2]};
        const float off[3] = {-h.image_mean[0] / h.image_std[0],
                              -h.image_mean[1] / h.image_std[1],
                              -h.image_mean[2] / h.image_std[2]};
        nn::parallel_for(H, [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                const int sy = clamp_index((int)y, height);
                const float* in = rgb + (size_t)sy * width * 3;
                float* dst = host.data() + (size_t)y * W * 3;
                for (int64_t x = 0; x < W; ++x) {
                    const int sx = clamp_index((int)x, width);
                    for (int c = 0; c < 3; ++c)
                        dst[x * 3 + c] = in[sx * 3 + c] * sc[c] + off[c];
                }
            }
        });
        nn::tensor_from_host(image, host.data(), (int64_t)host.size());
        if (dump_enabled()) {
            // Normalized and padded, so this is the tensor the encoder sees and
            // the one the reference's `.input` holds.
            std::vector<float> chw((size_t)H * W * 3);
            for (int64_t y = 0; y < H; ++y)
                for (int64_t x = 0; x < W; ++x)
                    for (int c = 0; c < 3; ++c)
                        chw[((size_t)c * H + y) * W + x] = host[((size_t)y * W + x) * 3 + c];
            write_npy("input", chw.data(), {1, 3, H, W});
        }
    }

    // ---- the network -------------------------------------------------------
    const Pyramid pyramid = encode(m.weights, m.arena, image, (int)H, (int)W);

    // The head writes H x W; the crop below takes it to the caller's size.
    // ndim 3 explicitly: arena_tensor infers 2 from a trailing 1.
    Tensor full = nn::arena_tensor(m.arena, DType::F32, H, W, 1, 1, 3);
    decode(m.weights, m.arena, pyramid, (int)H, (int)W, full);

    // Growing the arena rebases it, so an under-reserve is silent corruption
    // rather than a fault. Check rather than trust planArenaBytes().
    NN_CHECK(m.arena.capacity() == reserved,
             "the arena grew from %.0f to %.0f MB mid-pass; planArenaBytes is wrong",
             (double)reserved / 1e6, (double)m.arena.capacity() / 1e6);

    std::vector<float> inv((size_t)H * W);
    nn::tensor_to_host(full, inv.data(), full.numel());

    // ---- the crop, and the focal -------------------------------------------
    Prediction out;
    out.width = width;
    out.height = height;
    out.inverse_depth.resize((size_t)width * height);
    nn::parallel_for((int64_t)height, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y)
            std::copy_n(&inv[(size_t)y * W], width, &out.inverse_depth[(size_t)y * width]);
    });

    // `depth = f_px / (width * inverse_depth)`, and 0 where that is not finite
    // or not positive: the trainer's two sentinels are 0 and black.
    const double scale = opts.f_px > 0.0 ? opts.f_px / (double)width : 1.0 / (double)width;
    out.depth.resize(out.inverse_depth.size());
    nn::parallel_for((int64_t)out.inverse_depth.size(), [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const double d = inv[i] > 0.0f ? scale / (double)inv[i] : 0.0;
            out.depth[(size_t)i] = std::isfinite(d) && d > 0.0 ? (float)d : 0.0f;
        }
    });

    if (dump_enabled()) {
        write_npy("inverse_depth", out.inverse_depth.data(), {height, width});
        write_npy("depth", out.depth.data(), {height, width});
    }
    NN_LOG_DEBUG("[depthpro2] %dx%d -> %lldx%lld grid, f_px %.1f, arena %.0f MB\n", width,
                 height, (long long)gh, (long long)gw, opts.f_px,
                 (double)m.arena.highWater() / 1e6);
    return out;
}

}  // namespace depthpro2
