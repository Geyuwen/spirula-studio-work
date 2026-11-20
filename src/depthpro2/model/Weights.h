#pragma once
// A Depth Pro 2 checkpoint: a .safetensors file plus the config.json beside it,
// in; named device tensors out.
//
// There is no graph to walk -- safetensors is a JSON table of names and offsets,
// its names are the module paths, its weights already arrive
// [out_features, in_features], and every published file is F32. So the reader is
// a header parse and an upload, with one exception: nn has no general transposed
// convolution, and every transpose here is non-overlapping, so those weights are
// repacked to the packed [Cout*k*k, Cin] form at load time. README.md lists the
// five names whose shape therefore differs from the file's.

#include "depthpro2/model/Hparams.h"
#include "nn/Tensor.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace depthpro2 {

class Weights {
public:
    Weights() = default;
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    // `path` is the .safetensors file; config.json is read from its directory.
    // Any missing or mis-shaped weight throws here rather than faulting later.
    void load(const std::string& path);

    // The same, with the config parsed from a string, for tests that build a
    // model without a directory around it.
    void loadWithConfig(const std::string& path, const std::string& config_json);

    bool loaded() const { return loaded_; }
    const Hparams& hparams() const { return hp_; }
    const std::string& path() const { return path_; }
    uint64_t deviceBytes() const { return device_bytes_; }

    // Throws when absent, listing near misses: a typo in a weight name is
    // otherwise a null tensor that faults somewhere else entirely.
    nn::Tensor get(const std::string& name) const;
    // printf-style, for the per-block names ("encoder.blocks.%d.norm1.weight").
    nn::Tensor getf(const char* fmt, ...) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }

    // A level's upsampler in the packed layout; levels 2 and 3 have none, so
    // transposePatch() is 0 there and transposeW() throws.
    int transposePatch(int level) const { return transpose_patch_[level]; }
    nn::Tensor transposeW(int level) const;

    // The depth head's 2x2 upsampler, packed the same way.
    nn::Tensor headUpsampleW() const { return head_up_w_; }

    // Fusion block `level`'s 2x2 upsampler. Every level has one, hence no has() guard.
    nn::Tensor fusionDeconvW(int level) const;

    // The kernel size of head.1's transposed convolution: 2.
    static constexpr int kHeadUpsamplePatch = 2;

private:
    struct Staged {
        std::string          name;
        std::vector<int64_t> shape;
        std::vector<float>   data;
    };

    // Reads the two lists config.json states, and the widths it may state.
    void parseConfig(const std::string& json, const std::string& where);
    // Derives the rest from the tensors, and holds config.json to them.
    void deriveFromTensors();
    // ConvTranspose2d [Cin, Cout, k, k] -> [Cout*k*k, Cin] for a non-overlapping
    // kernel (kernel == stride), which is what nn::conv_transpose_patch takes.
    static void repackTranspose(Staged& s, int patch);
    void upload(std::vector<Staged>& staged);

    std::unordered_map<std::string, nn::Tensor> tensors_;
    Hparams                    hp_;
    std::string                path_;
    std::vector<nn::DevicePtr> chunks_;
    uint64_t                   device_bytes_ = 0;
    nn::Tensor                 transpose_w_[Hparams::kMaxPyramid];
    int                        transpose_patch_[Hparams::kMaxPyramid] = {0, 0, 0, 0};
    nn::Tensor                 fusion_w_[Hparams::kMaxPyramid];
    nn::Tensor                 head_up_w_;
    bool                       loaded_ = false;
};

}  // namespace depthpro2
