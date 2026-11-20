// The DINOv3 multi-view encoder, against the reference implementation.
//
// Four places to get it wrong: LayerScale is a separate multiply (folding it
// into the projection underflows, since a trained gamma reaches 1e-4); RoPE
// applies to the patch tokens only, never the prefix; one rotation table serves
// every head; and a cross-frame block with one frame is bit-for-bit a plain
// block, which is what lets the per-image seam work. The taps are kept during
// the loop rather than re-derived. README.md has the formulas.

#include "depthpro2/model/Model.h"

#include "depthpro2/Common.h"
#include "nn/Ops.h"
#include "nn/vk/Stream.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace depthpro2 {
namespace {

using nn::Act;
using nn::AttnOpts;
using nn::ConvOpts;
using nn::DType;
using nn::LinearOpts;
using nn::Tensor;

}  // namespace

int64_t rope_table_size(const Hparams& hp, int gh, int gw) {
    return (int64_t)gh * gw * (hp.head_dim() / 2) * 2;
}

void build_rope_table(const Hparams& hp, int gh, int gw, float* out) {
    // `denom` is max(gh, gw) for BOTH axes, not each side's extent: 'max'
    // normalization, wrong silently. Output is [HW, dim/2, 2] of (cos, sin), so
    // timm's rotate_half duplication is dropped. README.md has the formulas.
    const int dim = hp.head_dim();
    const int n_freq = dim / 4;          // periods per axis
    const int half = dim / 2;            // pairs per token
    const int denom = gh > gw ? gh : gw; // normalize_coords = 'max'

    std::vector<float> periods((size_t)n_freq);
    for (int i = 0; i < n_freq; ++i) {
        const float exponent = 2.0f * (float)i / (float)half;
        periods[(size_t)i] = std::pow(hp.rope_temperature, exponent);
    }

    const float two_pi = 6.28318530717958647692528676656f;
    for (int y = 0; y < gh; ++y) {
        const float cy = 2.0f * ((0.5f + (float)y) / (float)denom) - 1.0f;
        for (int x = 0; x < gw; ++x) {
            const float cx = 2.0f * ((0.5f + (float)x) / (float)denom) - 1.0f;
            float* row = out + ((size_t)y * gw + x) * (size_t)half * 2;
            // angles.flatten(1) over (2 axes, n_freq periods): the y axis'
            // frequencies come first, then the x axis'.
            for (int i = 0; i < n_freq; ++i) {
                const float ay = two_pi * cy / periods[(size_t)i];
                row[(size_t)i * 2 + 0] = std::cos(ay);
                row[(size_t)i * 2 + 1] = std::sin(ay);
            }
            for (int i = 0; i < n_freq; ++i) {
                const float ax = two_pi * cx / periods[(size_t)i];
                row[(size_t)(n_freq + i) * 2 + 0] = std::cos(ax);
                row[(size_t)(n_freq + i) * 2 + 1] = std::sin(ax);
            }
        }
    }
}

Pyramid encode(Weights& weights, vk::Arena& arena, const nn::Tensor& image, int height,
               int width) {
    const Hparams& h = weights.hparams();
    const int P = h.patch;
    NN_CHECK(height % P == 0 && width % P == 0,
             "encode() got %dx%d, not a multiple of the %d-pixel patch", width, height, P);
    const int gh = height / P, gw = width / P;
    NN_CHECK(gh % 2 == 0 && gw % 2 == 0,
             "encode() got a %dx%d patch grid; the pyramid's last level halves it and needs "
             "an even one", gh, gw);
    const int D = h.embed_dim;
    const int64_t np = (int64_t)gh * gw;
    const int n_prefix = (int)h.prefix_tokens();
    const int64_t N = n_prefix + np;
    const int half = h.head_dim() / 2;

    Pyramid out;
    out.gh = gh;
    out.gw = gw;
    out.levels = h.n_reassembled;

    // The tap feature maps outlive the block loop, so they take an arena scope
    // of their own at the caller's level.
    Tensor taps[Hparams::kMaxPyramid];
    for (int i = 0; i < out.levels; ++i) {
        taps[i] = nn::arena_tensor(arena, DType::F32, gh, gw, D);
        out.c[i] = h.dims_reassemble[i];
    }

    // No scope here: the taps and the pyramid levels are the return value and
    // must outlive this function. Only per-block scratch is rewound.

    // ---- patch embedding --------------------------------------------------
    // A stride-patch convolution's [gh, gw, D] output IS the patch token
    // sequence in memory (channel-last), so patchify + transpose is not needed.
    Tensor tokens = nn::arena_tensor(arena, DType::F32, N, D);
    {
        vk::ArenaScope inner(arena);
        Tensor patches = nn::arena_tensor(arena, DType::F32, gh, gw, D);
        ConvOpts co;
        co.stride_y = co.stride_x = P;
        co.bias = weights.get("encoder.patch_embed.proj.bias");
        nn::conv2d(arena, patches, image, weights.get("encoder.patch_embed.proj.weight"), P, P,
                   co);

        // Prefix first: the reference concatenates [cls, reg, patches].
        nn::copy(Tensor(tokens.ptr, DType::F32, 1, D), weights.get("encoder.cls_token").view(1, D));
        if (h.num_register_tokens > 0)
            nn::copy(Tensor(tokens.ptr + (uint64_t)D * 4, DType::F32, h.num_register_tokens, D),
                     weights.get("encoder.reg_token").view(h.num_register_tokens, D));
        nn::copy(Tensor(tokens.ptr + (uint64_t)n_prefix * D * 4, DType::F32, np, D),
                 patches.view(np, D));
    }

    if (dump_enabled()) dump_tensor("enc.embed", tokens.view(N, D), {1, N, D});

    // ---- RoPE table -------------------------------------------------------
    Tensor rope;
    {
        const int64_t n = rope_table_size(h, gh, gw);
        std::vector<float> table((size_t)n);
        build_rope_table(h, gh, gw, table.data());
        rope = nn::arena_tensor(arena, DType::F32, np, half, 2);
        nn::tensor_from_host(rope, table.data(), n);
    }

    if (dump_enabled()) dump_tensor("enc.rope", rope, {np, half, 2});

    // ---- blocks -----------------------------------------------------------
    // Two strides; confusing them reads past `tokens`. qkv is a fused
    // [N, 3*D] matrix, the residual stream a plain [N, D].
    const uint64_t qkv_patch_off = (uint64_t)n_prefix * 3 * D * 4;
    const uint64_t token_patch_off = (uint64_t)n_prefix * D * 4;
    int tap = 0;

    for (int b = 0; b < h.depth; ++b) {
        vk::ArenaScope inner(arena);
        Tensor t = nn::arena_tensor(arena, DType::F32, N, D);
        const bool cross = h.is_cross_frame(b);
        // A cross-frame block returns cat([prefix, out[patches]]): the prefix is
        // pooled for attention then handed back UNCHANGED, so those rows never
        // advance. One frame makes the pooling the identity.
        Tensor prefix_in;
        if (cross) {
            prefix_in = nn::arena_tensor(arena, DType::F32, n_prefix, D);
            nn::copy(prefix_in, Tensor(tokens.ptr, DType::F32, n_prefix, D));
        }

        // x = x + gamma_1 * proj(attn(rope(norm1(x))))
        nn::layer_norm(t, tokens, weights.getf("encoder.blocks.%d.norm1.weight", b),
                       weights.getf("encoder.blocks.%d.norm1.bias", b), h.norm_eps);
        {
            vk::ArenaScope innermost(arena);
            Tensor qkv = nn::arena_tensor(arena, DType::F32, N, 3 * D);
            // qkv_bias=False in DINOv3, so there is no bias tensor to fetch --
            // asking for one is an error, not a zero, which is what caught this.
            nn::linear(qkv, t, weights.getf("encoder.blocks.%d.attn.qkv.weight", b));

            // rope on the patch tokens of q and k, in place, past the prefix.
            // The row stride is 3*D: q, k and v share one fused projection, and
            // a non-default stride is what lets rope address q's rows in place.
            const int64_t stride = 3 * D;
            if (h.rope_rotate_half) {
                Tensor qp(qkv.ptr + qkv_patch_off, DType::F32, np, D);
                Tensor kp(qkv.ptr + qkv_patch_off + (uint64_t)D * 4, DType::F32, np, D);
                nn::rope(qp, rope, h.num_heads, h.head_dim(), np, 1, stride, true);
                nn::rope(kp, rope, h.num_heads, h.head_dim(), np, 1, stride, true);
            }

            Tensor attn = nn::arena_tensor(arena, DType::F32, N, D);
            AttnOpts ao;
            ao.n_heads = h.num_heads;
            ao.head_dim = h.head_dim();
            ao.arena = &arena;
            ao.q_stride = ao.k_stride = ao.v_stride = stride;
            nn::attention(attn, Tensor(qkv.ptr, DType::F32, N, D),
                          Tensor(qkv.ptr + (uint64_t)D * 4, DType::F32, N, D),
                          Tensor(qkv.ptr + (uint64_t)2 * D * 4, DType::F32, N, D), N, N, ao);

            LinearOpts po;
            po.bias = weights.getf("encoder.blocks.%d.attn.proj.bias", b);
            nn::linear(t, attn, weights.getf("encoder.blocks.%d.attn.proj.weight", b), po);
        }
        nn::mul(t, t, weights.getf("encoder.blocks.%d.gamma_1", b));
        nn::add(tokens, tokens, t);

        // x = x + gamma_2 * mlp(norm2(x))
        nn::layer_norm(t, tokens, weights.getf("encoder.blocks.%d.norm2.weight", b),
                       weights.getf("encoder.blocks.%d.norm2.bias", b), h.norm_eps);
        {
            vk::ArenaScope innermost(arena);
            Tensor hid = nn::arena_tensor(arena, DType::F32, N, h.mlp_hidden);
            LinearOpts lo;
            lo.bias = weights.getf("encoder.blocks.%d.mlp.fc1.bias", b);
            // timm's default act_layer for DINOv3's Mlp is nn.GELU, the exact erf
            // form, not the tanh approximation.
            lo.act = Act::GeluErf;
            nn::linear(hid, t, weights.getf("encoder.blocks.%d.mlp.fc1.weight", b), lo);

            LinearOpts o2;
            o2.bias = weights.getf("encoder.blocks.%d.mlp.fc2.bias", b);
            nn::linear(t, hid, weights.getf("encoder.blocks.%d.mlp.fc2.weight", b), o2);
        }
        nn::mul(t, t, weights.getf("encoder.blocks.%d.gamma_2", b));
        nn::add(tokens, tokens, t);
        if (cross) nn::copy(Tensor(tokens.ptr, DType::F32, n_prefix, D), prefix_in);

        if (dump_enabled()) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "enc.block%02d", b);
            dump_tensor(nm, tokens.view(N, D), {1, N, D});
        }

        // Tap here, straight out of the residual stream: the reference appends
        // the block's output with no final norm, which is what the reassemble
        // modules' 1x1 convs expect.
        if (tap < out.levels && b == h.reassembled_blocks[tap]) {
            nn::copy(taps[tap],
                     Tensor(tokens.ptr + token_patch_off, DType::F32, np, D).view(gh, gw, D));
            ++tap;
        }
    }
    NN_CHECK(tap == out.levels, "the encoder tapped %d of %d pyramid levels", tap, out.levels);
    if (dump_enabled())
        for (int i = 0; i < out.levels; ++i) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "enc.tap%d", i);
            dump_tensor(nm, taps[i], {1, np, D});
        }

    // ---- reassemble -------------------------------------------------------
    // A level's output outlives its iteration, so it is allocated before the
    // mark that frees the scratch; inside it the next projection overwrites it.
    for (int i = 0; i < out.levels; ++i) {
        const int ci = h.dims_reassemble[i];
        const int patch = weights.transposePatch(i);
        const bool halves = patch == 0 &&
            weights.has("encoder.reassemble." + std::to_string(i) + ".1.weight");
        const int oh = patch == 4 ? gh * 4 : patch == 2 ? gh * 2 : halves ? (gh - 1) / 2 + 1 : gh;
        const int ow = patch == 4 ? gw * 4 : patch == 2 ? gw * 2 : halves ? (gw - 1) / 2 + 1 : gw;

        out.level[i] = nn::arena_tensor(arena, DType::F32, oh, ow, ci);
        out.h[i] = oh;
        out.w[i] = ow;

        vk::Arena::Mark mark = arena.mark();
        Tensor projected = nn::arena_tensor(arena, DType::F32, gh, gw, ci);
        {
            ConvOpts co;
            co.bias = weights.getf("encoder.reassemble.%d.0.bias", i);
            nn::conv2d(arena, projected, taps[i], weights.getf("encoder.reassemble.%d.0.weight", i),
                       1, 1, co);
        }

        if (patch == 4) {
            nn::conv_transpose_patch(arena, out.level[i], projected, weights.transposeW(i),
                                     weights.getf("encoder.reassemble.%d.1.bias", i), 4);
        } else if (patch == 2) {
            nn::conv_transpose2x2(arena, out.level[i], projected, weights.transposeW(i),
                                  weights.getf("encoder.reassemble.%d.1.bias", i));
        } else if (halves) {
            // The last level halves with a straddling stride-2 3x3 conv.
            ConvOpts co;
            co.stride_y = co.stride_x = 2;
            co.pad_y = co.pad_x = 1;
            co.bias = weights.getf("encoder.reassemble.%d.1.bias", i);
            nn::conv2d(arena, out.level[i], projected,
                       weights.getf("encoder.reassemble.%d.1.weight", i), 3, 3, co);
        } else {
            nn::copy(out.level[i], projected);
        }
        arena.rewind(mark);
    }

    if (dump_enabled())
        for (int i = 0; i < out.levels; ++i) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "reassemble%d", i);
            dump_tensor(nm, out.level[i], {1, out.h[i], out.w[i], out.c[i]});
        }
    return out;
}

}  // namespace depthpro2
