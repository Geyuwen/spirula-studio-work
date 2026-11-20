#include "depthpro2/model/Model.h"

#include "depthpro2/Common.h"

#include <algorithm>

namespace depthpro2 {
namespace {

// Every term below is a tensor encode() or decode() allocates. The arena's
// growth rebases everything already handed out, so a short estimate corrupts
// silently: this errs high, and predict() verifies it.
uint64_t plan_arena(const Hparams& h, int64_t gh, int64_t gw, int64_t H, int64_t W) {
    const int64_t D = h.embed_dim;
    const int64_t np = gh * gw;
    const int64_t n = np + h.prefix_tokens();

    // The running sequence and the four taps outlive the block loop.
    const int64_t persistent = n * D + 4 * np * D + np * h.head_dim();

    // One block's widest moment: attention's four tensors, or the MLP's pair --
    // the second is wider on the larger presets and never overlaps the first.
    const int64_t block_attn = n * D * 2 + 3 * n * D + n * D;
    const int64_t block_mlp = n * D * 2 + n * h.mlp_hidden;
    const int64_t block = std::max(block_attn, block_mlp);

    // The pyramid, level by level: a 1x1's output at the patch grid plus the
    // level itself.
    int64_t pyramid = 0;
    for (int i = 0; i < h.n_reassembled; ++i) {
        // 4x, 2x, 1x and then a stride-2 conv that halves: the four levels are
        // the reference's reassemble modules, and this is their spatial extent.
        const int64_t oh = (i == 0)   ? gh * 4
                           : (i == 1) ? gh * 2
                           : (i == 2) ? gh
                                      : std::max<int64_t>(1, gh / 2);
        const int64_t ow = (i == 0)   ? gw * 4
                           : (i == 1) ? gw * 2
                           : (i == 2) ? gw
                                      : std::max<int64_t>(1, gw / 2);
        pyramid += oh * ow * h.dims_reassemble[i] + np * h.dims_reassemble[i];
    }

    // The decoder: the four cut maps plus one fusion block's live set -- the
    // running features, a copy, two residual temporaries, and the doubled
    // output.
    const int64_t cut = 2 * pyramid;
    const int64_t finest = (int64_t)gh * 8 * gw * 8 * h.dim_decoder;
    const int64_t fusion = finest + 4 * (int64_t)gh * 4 * gw * 4 * h.dim_decoder;

    // The head: 3x3 at half width, the 2x transpose at full resolution, the 3x3
    // to 32 channels at full resolution, and the final map.
    const int64_t head = (int64_t)H * W * (h.dim_decoder / 2) * 2 + (int64_t)H * W * h.kHeadMid +
                         (int64_t)H * W + (int64_t)H * W * h.dim_decoder;

    const int64_t peak = persistent + block + cut + std::max(fusion, head);
    // nn::conv2d chunks its column workspace to ~32 MiB and flash-decoding takes
    // its partials from the same arena.
    return (uint64_t)peak * 4 + (192ull << 20);
}

}  // namespace

uint64_t planArenaBytes(const Hparams& hp, int64_t gh, int64_t gw, int64_t H, int64_t W) {
    return plan_arena(hp, gh, gw, H, W);
}

}  // namespace depthpro2
