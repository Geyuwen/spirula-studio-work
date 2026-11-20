#pragma once
// Depth Pro 2 monocular depth: one image in, a metric depth map out.
//
// The public surface of src/depthpro2/. Nothing here exposes Vulkan,
// nn::Tensor or the checkpoint's layout; README.md carries the long version.
//
// Three things bite:
//   * The input must be a PINHOLE image, as for metric3d/ and moge/.
//     app/GeometryWarp.h is how a distorted camera reaches this.
//   * `depth` is METRIC only when a focal was passed: it is
//     `f_px / (width * inverse_depth)`, so `f_px = 0` leaves the answer in
//     units of image widths.
//   * There is no normal and no mask; both vectors stay empty.

#include <cstdint>
#include <string>
#include <vector>

namespace depthpro2 {

struct PredictOptions {
    bool want_depth = true;

    // The camera's focal in the pixels of the image passed in: this is what
    // makes the answer metric. 0 runs anyway and leaves `depth` in image widths.
    double f_px = 0.0;
};

struct Prediction {
    int width = 0, height = 0;
    // [H*W] depth, 0 where it is not finite.
    std::vector<float> depth;
    // [H*W] what the head emitted, before a focal scaled it -- the comparable
    // number against another focal-free model.
    std::vector<float> inverse_depth;
};

// Owns a checkpoint and the working buffers for one image at a time. Not
// thread-safe: one Predictor per thread, and they share the process-wide
// inference device.
class Predictor {
public:
    Predictor();
    ~Predictor();
    Predictor(const Predictor&) = delete;
    Predictor& operator=(const Predictor&) = delete;

    // A known id ("depthpro2-s".. "-h", fetched and cached), or a path to a
    // .safetensors with its config.json beside it. Throws on a licence the user
    // has not accepted.
    void load(const std::string& model);
    bool loaded() const;

    // The ViT's patch stride (16).
    static int patchSize();

    // What both sides should land on: 32, the patch stride times the decoder's
    // halving. Any other size is padded by replication and cropped back, so
    // this is a preference rather than a requirement.
    static int sizeGranularity();

    // `rgb` is width*height*3 floats in 0..1, row-major, interleaved.
    Prediction predict(const float* rgb, int width, int height,
                       const PredictOptions& opts = {});

    // Bytes this Predictor is holding on the device.
    uint64_t deviceBytes() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace depthpro2
