// The DPT decoder and the inverse-depth head, against network/decoder.py.
//
// Three details decide whether this matches: the coarsest fusion takes NO skip
// (the reference never builds its resnet1, so asking for the tensor is an error
// rather than a zero); the skip is added BEFORE resnet2 as resnet1(skip); and
// the head doubles once, because the decoder already lands at half the input.
// README.md has the scale table.

#include "depthpro2/model/Model.h"

#include "depthpro2/Common.h"
#include "nn/Ops.h"
#include "nn/vk/Stream.h"

#include <cstdio>

namespace depthpro2 {
namespace {

using nn::Act;
using nn::ConvOpts;
using nn::DType;
using nn::Tensor;

// ResidualBlock(Sequential(ReLU, Conv2d(3, padding=1), ReLU, Conv2d(3, padding=1)))
// over `x`, written into `out`. The reference's block adds its own input, so the
// add is part of it and there is no caller-side option to skip it.
void resnet_block(Weights& w, vk::Arena& arena, const std::string& prefix, const Tensor& out,
                  const Tensor& x) {
    const int64_t H = x.shape[0], W = x.shape[1], C = x.shape[2];
    NN_CHECK(out.shape[0] == H && out.shape[1] == W && out.shape[2] == C,
             "%s: residual block cannot write [%lld, %lld, %lld] into [%lld, %lld, %lld]",
             prefix.c_str(), (long long)H, (long long)W, (long long)C,
             (long long)out.shape[0], (long long)out.shape[1], (long long)out.shape[2]);

    vk::ArenaScope scope(arena);
    Tensor t = nn::arena_tensor(arena, DType::F32, H, W, C);

    // Sequential(ReLU, Conv2d, ReLU, Conv2d): the first ReLU is on the INPUT.
    Tensor pre = nn::arena_tensor(arena, DType::F32, H, W, C);
    nn::unary(pre, x, Act::Relu);

    ConvOpts c1;
    c1.pad_y = c1.pad_x = 1;
    c1.bias = w.get(prefix + ".residual.1.bias");
    nn::conv2d(arena, t, pre, w.get(prefix + ".residual.1.weight"), 3, 3, c1);
    nn::unary(t, t, Act::Relu);

    ConvOpts c2;
    c2.pad_y = c2.pad_x = 1;
    // No activation here: the block is x + conv2(relu(conv1(relu(x)))), so a
    // ReLU on the epilogue would clip the sum instead of the convolution.
    c2.act = Act::None;
    c2.bias = w.get(prefix + ".residual.3.bias");
    // The residual add is folded into the second convolution's epilogue, which
    // is why `residual` exists on ConvOpts.
    c2.residual = x;
    nn::conv2d(arena, out, t, w.get(prefix + ".residual.3.weight"), 3, 3, c2);
}

// One FeatureFusionBlock2d. `skip` may be empty, and only the coarsest block in
// the model has none.
void fusion_block(Weights& w, vk::Arena& arena, int level, const Tensor& out, const Tensor& x,
                  const Tensor& skip) {
    const std::string p = "decoder.fusions." + std::to_string(level);
    const int64_t H = x.shape[0], W = x.shape[1], C = x.shape[2];

    // No scope: `out` belongs to the caller and must survive this call.
    Tensor cur = nn::arena_tensor(arena, DType::F32, H, W, C);
    // FeatureFusionBlock2d's forward mutates x, so start from a copy of the
    // caller's tensor rather than aliasing it: `x` is the previous block's
    // output and stays live.
    nn::copy(cur, x);

    if (skip.valid()) {
        NN_CHECK(skip.shape[0] == H && skip.shape[1] == W && skip.shape[2] == C,
                 "%s: skip is [%lld, %lld, %lld], the running features are [%lld, %lld, %lld]",
                 p.c_str(), (long long)skip.shape[0], (long long)skip.shape[1],
                 (long long)skip.shape[2], (long long)H, (long long)W, (long long)C);
        Tensor refined = nn::arena_tensor(arena, DType::F32, H, W, C);
        resnet_block(w, arena, p + ".resnet1", refined, skip);
        nn::add(cur, cur, refined);
    }

    Tensor refined = nn::arena_tensor(arena, DType::F32, H, W, C);
    resnet_block(w, arena, p + ".resnet2", refined, cur);

    // ConvTranspose2d(dim, dim, 2, stride=2, bias=False), so the upsampler adds
    // no bias and its four taps are the packed rows of the weight.
    const int64_t OH = H * 2, OW = W * 2;
    Tensor up = nn::arena_tensor(arena, DType::F32, OH, OW, C);
    nn::conv_transpose2x2(arena, up, refined, w.fusionDeconvW(level), Tensor(), Act::None);

    ConvOpts oc;
    oc.bias = w.get(p + ".out_conv.bias");
    nn::conv2d(arena, out, up, w.get(p + ".out_conv.weight"), 1, 1, oc);
}

}  // namespace

void decode(Weights& weights, vk::Arena& arena, const Pyramid& pyramid, int height, int width,
            const nn::Tensor& out) {
    const Hparams& h = weights.hparams();
    const int n = pyramid.levels;
    NN_CHECK(n == h.n_reassembled && n >= 3,
             "decode() got %d pyramid levels; the checkpoint has %d", n, h.n_reassembled);

    // The decoder lands at height/2 and the head doubles it, so an odd patch
    // grid is wrong before this runs -- and would otherwise show up as a
    // wrong-size write.
    NN_CHECK(pyramid.gh % 2 == 0 && pyramid.gw % 2 == 0,
             "decode() got a %dx%d patch grid; the coarsest level halves it", pyramid.gh,
             pyramid.gw);
    NN_CHECK(pyramid.level[n - 1].shape[0] == pyramid.gh / 2 &&
                 pyramid.level[n - 1].shape[1] == pyramid.gw / 2,
             "decode() got a coarsest level of %lldx%lld for a %dx%d patch grid",
             (long long)pyramid.level[n - 1].shape[0],
             (long long)pyramid.level[n - 1].shape[1], pyramid.gh, pyramid.gw);
    NN_CHECK(height == pyramid.gh * h.patch && width == pyramid.gw * h.patch,
             "decode() was asked for %dx%d but the patch grid is %dx%d of %d-pixel patches",
             width, height, pyramid.gw, pyramid.gh, h.patch);

    vk::ArenaScope scope(arena);

    // convs[i]: a 3x3 that cuts level i to the decoder's width, keeping its
    // spatial extent.
    Tensor cut[Hparams::kMaxPyramid];
    for (int i = 0; i < n; ++i) {
        const Tensor& lv = pyramid.level[i];
        cut[i] = nn::arena_tensor(arena, DType::F32, lv.shape[0], lv.shape[1], h.dim_decoder);
        ConvOpts co;
        co.pad_y = co.pad_x = 1;
        // bias=False in the reference: decoder.convs.*.weight has no partner.
        nn::conv2d(arena, cut[i], lv, weights.getf("decoder.convs.%d.weight", i), 3, 3, co);
    }

    if (dump_enabled())
        for (int i = 0; i < n; ++i) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "dec.cut%d", i);
            dump_tensor(nm, cut[i], {1, cut[i].shape[0], cut[i].shape[1], h.dim_decoder});
        }

    // features = fusions[n-1](convs[n-1](encodings[n-1])), then walk down to 0.
    int64_t fh = cut[n - 1].shape[0], fw = cut[n - 1].shape[1];
    Tensor features = nn::arena_tensor(arena, DType::F32, fh * 2, fw * 2, h.dim_decoder);
    fusion_block(weights, arena, n - 1, features, cut[n - 1], Tensor());
    fh *= 2;
    fw *= 2;
    if (dump_enabled()) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "dec.fuse%dx%d", (int)fh, (int)fw);
        dump_tensor(nm, features, {1, fh, fw, h.dim_decoder});
    }

    for (int i = n - 2; i >= 0; --i) {
        Tensor next = nn::arena_tensor(arena, DType::F32, fh * 2, fw * 2, h.dim_decoder);
        fusion_block(weights, arena, i, next, features, cut[i]);
        features = next;
        fh *= 2;
        fw *= 2;
        if (dump_enabled()) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "dec.fuse%d_%dx%d", i, (int)fh, (int)fw);
            dump_tensor(nm, features, {1, fh, fw, h.dim_decoder});
        }
    }

    if (dump_enabled()) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "dec.fusion%dx%d", (int)fh, (int)fw);
        dump_tensor(nm, features, {1, fh, fw, h.dim_decoder});
        dump_tensor("decoder.out", features, {1, fh, fw, h.dim_decoder});
    }

    // The head: 3x3 in, 2x transpose, 3x3, ReLU, 1x1, ReLU. The two ReLUs are
    // why inverse depth cannot come out negative, and skipping the first one
    // changes the output everywhere it would have been clipped.
    const int64_t half_c = h.dim_decoder / 2;
    NN_CHECK(fh * 2 == height && fw * 2 == width,
             "the decoder reached %lldx%lld, so the head would produce %lldx%lld, not %dx%d",
             (long long)fh, (long long)fw, (long long)(fh * 2), (long long)(fw * 2), width,
             height);

    Tensor mid = nn::arena_tensor(arena, DType::F32, fh, fw, half_c);
    {
        ConvOpts c;
        c.pad_y = c.pad_x = 1;
        c.bias = weights.get("head.0.bias");
        nn::conv2d(arena, mid, features, weights.get("head.0.weight"), 3, 3, c);
    }

    Tensor up = nn::arena_tensor(arena, DType::F32, fh * 2, fw * 2, half_c);
    nn::conv_transpose2x2(arena, up, mid, weights.headUpsampleW(), weights.get("head.1.bias"),
                          Act::None);

    Tensor post = nn::arena_tensor(arena, DType::F32, fh * 2, fw * 2, h.kHeadMid);
    {
        ConvOpts c;
        c.pad_y = c.pad_x = 1;
        c.act = Act::Relu;
        c.bias = weights.get("head.2.bias");
        nn::conv2d(arena, post, up, weights.get("head.2.weight"), 3, 3, c);
    }

    {
        ConvOpts c;
        // The final ReLU is the head's, not the convolution's output clamp: the
        // reference applies nn.ReLU() after the 1x1.
        c.act = Act::Relu;
        c.bias = weights.get("head.4.bias");
        nn::conv2d(arena, out, post, weights.get("head.4.weight"), 1, 1, c);
    }
}

}  // namespace depthpro2
