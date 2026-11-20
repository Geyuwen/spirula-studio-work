#pragma once
// The shape of a Depth Pro 2 checkpoint, read off the file rather than keyed to
// the model id: the presets differ in encoder width and depth, and both are
// visible in the weight shapes.
//
// The two exceptions are `reassembled_blocks` and `cross_frame_blocks`, which
// live only in config.json -- a cross-frame block holds the same thirteen
// tensors as any other, so nothing distinguishes it. A missing config.json
// therefore fails the load rather than guessing.

#include <cstdint>

namespace depthpro2 {

struct Hparams {
    // ---- encoder (DINOv3 ViT with registers) ------------------------------
    int embed_dim = 0;         // 384 for S, 768 for B, 1024 for L
    int depth = 0;             // 12 / 12 / 24 / 32 transformer blocks
    int num_heads = 0;         // 6 / 12 / 16 / 20; head_dim is 64 at every width
    int patch = 16;            // patch_embed.proj.weight's last two dims
    int num_register_tokens = 0;   // reg_token's dim 1; cls_token is the other
    int mlp_hidden = 0;        // mlp.fc1's output width
    float norm_eps = 1e-6f;    // timm's LayerNorm default, applied pre-norm
    float layer_scale_init = 1e-6f;

    // ---- the two lists only config.json states ---------------------------
    static constexpr int kMaxPyramid = 4;
    int n_reassembled = 0;
    int reassembled_blocks[kMaxPyramid] = {-1, -1, -1, -1};
    // ViT-H names eleven blocks; the smaller presets name four.
    static constexpr int kMaxCrossFrame = 12;
    int n_cross_frame = 0;
    int cross_frame_blocks[kMaxCrossFrame] = {-1, -1, -1, -1, -1, -1,
                                              -1, -1, -1, -1, -1, -1};

    // ---- decoder (DPT) --------------------------------------------------
    // Channel counts of the four pyramid levels, highest resolution first.
    int dims_reassemble[kMaxPyramid] = {0, 0, 0, 0};
    int dim_decoder = 0;
    // The head cuts the decoder's width in half before its first conv, then to
    // 32; both are in the weights, these are the fallbacks.
    static constexpr int kHeadMid = 32;

    // ---- RoPE -----------------------------------------------------------
    // period_i = temperature ** (2i / (dim/2)). Follows timm, which regenerates
    // the buffer in f32 where the checkpoint stores bf16.
    float rope_temperature = 100.0f;
    // DINOv3 normalizes the 0.5-centered grid by max(H, W) in the patch grid,
    // not by each side separately. MultiViewEncoder sets exactly this.
    enum class RopeNorm { Separate, Min, Max };
    RopeNorm rope_norm = RopeNorm::Max;
    bool rope_rotate_half = true;

    // ---- input ----------------------------------------------------------
    // The network pads to a multiple of this (replicate) and crops back. 32 =
    // patch 16 times the decoder's 2x upsample.
    static constexpr int kInputMultiple = 32;

    // ImageNet statistics over 0..1 values. Depth Pro 2's transform divides by
    // 255 and then normalizes with these; there are no buffer tensors for them,
    // so they are constants of the reference's model and repeated here.
    float image_mean[3] = {0.485f, 0.456f, 0.406f};
    float image_std[3] = {0.229f, 0.224f, 0.225f};

    int head_dim() const { return num_heads ? embed_dim / num_heads : 0; }
    // Tokens the transformer sees before the patches: the class token and the
    // register tokens.
    int64_t prefix_tokens() const { return 1 + num_register_tokens; }

    bool is_cross_frame(int block) const {
        for (int i = 0; i < n_cross_frame; ++i)
            if (cross_frame_blocks[i] == block) return true;
        return false;
    }
    // -1 when `block` is not one of the tapped ones, else its pyramid index.
    int pyramid_index(int block) const {
        for (int i = 0; i < n_reassembled; ++i)
            if (reassembled_blocks[i] == block) return i;
        return -1;
    }
};

}  // namespace depthpro2
