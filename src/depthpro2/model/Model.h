#pragma once
// The forward pass, split where the reference splits it: encode() is
// network/encoder.py, decode() is network/decoder.py plus the head.
//
// There is no computation graph -- an op runs when it is called and writes into
// an arena tensor -- so planArenaBytes() has to bound the whole pass up front.

#include "depthpro2/model/Weights.h"
#include "nn/Tensor.h"
#include "nn/vk/Memory.h"

#include <cstdint>
#include <vector>

namespace depthpro2 {

// The four reassembled pyramid levels, at 4x, 2x, 1x and 1/2x the patch grid.
// Level 0 is the finest, which is the order the encoder taps them in and the
// reverse of the order the decoder walks them.
struct Pyramid {
    static constexpr int kLevels = Hparams::kMaxPyramid;
    nn::Tensor level[kLevels];
    int h[kLevels] = {0, 0, 0, 0};
    int w[kLevels] = {0, 0, 0, 0};
    int c[kLevels] = {0, 0, 0, 0};
    int levels = 0;
    int gh = 0, gw = 0;   // the patch grid the encoder worked on
};

// The loaded model: the checkpoint and the arena every op writes into.
struct Model {
    Weights       weights;
    nn::vk::Arena arena{"depthpro2"};

    ~Model();

    const Hparams& hp() const { return weights.hparams(); }
};

// Runs the ViT and the four reassemble modules. `image` is [H, W, 3]
// channel-last and already normalized. Returned tensors are arena allocations.
Pyramid encode(Weights& weights, nn::vk::Arena& arena, const nn::Tensor& image, int height,
               int width);

// Runs the decoder and the head, writing inverse depth into `out` at
// [height, width]. The decoder lands at half that and the head doubles it.
void decode(Weights& weights, nn::vk::Arena& arena, const Pyramid& pyramid, int height,
            int width, const nn::Tensor& out);

// The RoPE table for one patch grid: [gh*gw, head_dim/2, 2] of (cos, sin).
// Host-built, because this is the one part of the model with no weights -- and
// exposed for the tests, where a transposition or a wrong denominator hides.
void build_rope_table(const Hparams& hp, int gh, int gw, float* out);

// How many floats build_rope_table writes for a grid.
int64_t rope_table_size(const Hparams& hp, int gh, int gw);

// An upper bound on one predict()'s allocations. An under-estimate is silent
// corruption (growing the arena rebases it), so this errs high and predict()
// checks the arena did not grow.
uint64_t planArenaBytes(const Hparams& hp, int64_t gh, int64_t gw, int64_t H, int64_t W);

// SS_DEPTHPRO2_DUMP=<dir> writes one .npy per stage. Off unless it is set.
bool dump_enabled();
void dump_tensor(const char* name, const nn::Tensor& t, const std::vector<int64_t>& shape);

}  // namespace depthpro2
