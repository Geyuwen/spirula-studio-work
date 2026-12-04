#include "app/SkyMask.h"

#include "moge/Moge.h"
#include "nn/core/Error.h"

#include <algorithm>

namespace app {

struct SkyModel::Impl {
    moge::Predictor predictor;
};

SkyModel::SkyModel() : impl_(new Impl) {}
SkyModel::~SkyModel() = default;

bool SkyModel::load(const SkyOptions& options, std::string& error) {
    if (loaded_ && options.model == model_) return true;
    try {
        impl_->predictor.load(options.model);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    model_ = options.model;
    threshold_ = options.threshold;
    num_tokens_ = options.num_tokens;
    loaded_ = true;
    return true;
}

bool SkyModel::predict(const nn::Image& image, sam::Mask& out, std::string& error) {
    if (!loaded_) {
        error = "sky model is not loaded";
        return false;
    }
    if (image.empty()) {
        error = "sky model got an empty image";
        return false;
    }
    // MoGe takes floats in 0..1 and hands the answer back at the size it was
    // given, so no resize happens on either side of it.
    std::vector<float> rgb((size_t)image.width * image.height * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = image.data[i] * (1.0f / 255.0f);
    moge::PredictOptions po;
    po.want_depth = false;
    po.want_normal = false;
    po.want_mask = true;
    po.num_tokens = num_tokens_;
    moge::Prediction p;
    try {
        p = impl_->predictor.predict(rgb.data(), image.width, image.height, po);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    if (p.width <= 0 || p.height <= 0 || p.mask.size() != (size_t)p.width * p.height) {
        error = "sky model returned no validity mask";
        return false;
    }
    // Below the threshold is where the network has no geometry: the sky. 0
    // for it, because fold_segment() reads a feature mask the way
    // sam::Masker emits one, where 0 becomes the segment class.
    out.width = p.width;
    out.height = p.height;
    out.data.resize(p.mask.size());
    for (size_t i = 0; i < p.mask.size(); ++i)
        out.data[i] = p.mask[i] < threshold_ ? 0 : 255;
    return true;
}

bool predict_sky(const nn::Image& image, sam::Mask& out, std::string& error,
                 const SkyOptions& options) {
    SkyModel model;
    if (!model.load(options, error)) return false;
    return model.predict(image, out, error);
}

}  // namespace app
