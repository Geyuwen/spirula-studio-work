#pragma once
// The sky, from MoGe's validity head instead of from a text prompt.
//
// A phrase-driven sky is a gamble indoors: Grounding DINO answers "sky" with the
// flat white ceiling, and answers "tree" with the person standing under it
// (mask.iuo 0.988 against "person"). MoGe's head instead answers "is there
// geometry here at all", which is 0 on a ceiling and 0.14 on real sky.
// Measured against the Depth Anything 3 mask the v66 pipeline wrote: IoU 0.958
// outdoors, and both call an indoor frame sky-free (src/app/README.md).

#include "nn/io/Image.h"
#include "sam/Sam.h"

#include <memory>
#include <string>

namespace app {

// What `--sky-model` spells, and what a run uses unless told otherwise.
inline constexpr const char* kSkyModelId = "moge2-vitb";

struct SkyOptions {
    std::string model = kSkyModelId;   // a MoGe id or a local checkpoint
    // MoGe's own reject threshold: a pixel below it is one the network has no
    // answer for, which is what sky is. Lower takes more of the skyline.
    float threshold = 0.5f;
    int num_tokens = 1800;
};

// One checkpoint, kept for a run: loading it per frame would cost more than
// the inference. Not thread-safe; one per thread, as moge::Predictor.
class SkyModel {
public:
    SkyModel();
    ~SkyModel();
    SkyModel(const SkyModel&) = delete;
    SkyModel& operator=(const SkyModel&) = delete;

    bool load(const SkyOptions& options, std::string& error);
    bool loaded() const { return loaded_; }

    // `out` comes back at the image's size, 255 where the sky is.
    bool predict(const nn::Image& image, sam::Mask& out, std::string& error);

private:
    std::string model_;
    float threshold_ = 0.5f;
    int num_tokens_ = 1800;
    bool loaded_ = false;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The same answer for one image, loading and dropping the checkpoint. For
// tools and tests; a run uses SkyModel.
bool predict_sky(const nn::Image& image, sam::Mask& out, std::string& error,
                 const SkyOptions& options = {});

}  // namespace app
