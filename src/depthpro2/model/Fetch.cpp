#include "depthpro2/model/Fetch.h"

#include "core/LicenseFamilies.h"
#include "nn/core/Error.h"

#include <filesystem>

namespace fs = std::filesystem;

namespace depthpro2 {
namespace {

// Four widths of one architecture; the SHA-256 is Hugging Face's LFS object id,
// so a mismatch means the download broke. config.json rides along under a
// per-preset name. Nothing here is mirrored -- Apple's terms forbid it.
const ModelSource kSources[] = {
    {"depthpro2-s",
     {"depthpro2-s.safetensors",
      "https://huggingface.co/apple/DepthPro2-S/resolve/main/model.safetensors",
      "583c4d630779fd231f969c738733624963ad34bd3c29f9c64088257e3436f97c",
      97264508ull, nullptr, spirula::license::family::kDepthPro2},
     {"depthpro2-s.config.json",
      "https://huggingface.co/apple/DepthPro2-S/resolve/main/config.json",
      "42e0a8202b5260a1acbf4e8924745edf96feb0ebff75455c1e291e10505e8c04", 268ull, nullptr,
      spirula::license::family::kDepthPro2}},
    {"depthpro2-b",
     {"depthpro2-b.safetensors",
      "https://huggingface.co/apple/DepthPro2-B/resolve/main/model.safetensors",
      "244ff85e0d9bde6e0f985de1c61420abc4c2110265b495c974556225ac2b60ed",
      386076596ull, nullptr, spirula::license::family::kDepthPro2},
     {"depthpro2-b.config.json",
      "https://huggingface.co/apple/DepthPro2-B/resolve/main/config.json",
      "895c4cd7d2f1756f4adfdfe29c6e227784c463b33db194ab439c0e8f2a07337e", 269ull, nullptr,
      spirula::license::family::kDepthPro2}},
    {"depthpro2-l",
     {"depthpro2-l.safetensors",
      "https://huggingface.co/apple/DepthPro2-L/resolve/main/model.safetensors",
      "d799d8a91f2e8dc91715f9b33a405a1ff0727212041d206ebbb04e6c1424ff9f",
      1335873268ull, nullptr, spirula::license::family::kDepthPro2},
     {"depthpro2-l.config.json",
      "https://huggingface.co/apple/DepthPro2-L/resolve/main/config.json",
      "ac48ef9365a70b7886d57a3fcd97f180b2e62891b44a18a6fc09e350c3431da8", 318ull, nullptr,
      spirula::license::family::kDepthPro2}},
    {"depthpro2-h",
     {"depthpro2-h.safetensors",
      "https://huggingface.co/apple/DepthPro2-H/resolve/main/model.safetensors",
      "cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17",
      3488493012ull, nullptr, spirula::license::family::kDepthPro2},
     {"depthpro2-h.config.json",
      "https://huggingface.co/apple/DepthPro2-H/resolve/main/config.json",
      "8714dd43218f8f850e19334ca80494bef619d2abecead783c854e045f27cc8b6", 338ull, nullptr,
      spirula::license::family::kDepthPro2}},
};

ResolvedModel resolve_pair(const ModelSource& src) {
    ResolvedModel r;
    r.weights = nn::ensure_file(src.weights, "depthpro2");
    r.config = nn::ensure_file(src.config, "depthpro2");
    return r;
}

}  // namespace

const ModelSource* find_model_source(const std::string& id) {
    for (const ModelSource& s : kSources)
        if (id == s.id) return &s;
    return nullptr;
}

std::string model_id_list() {
    std::string s;
    for (const ModelSource& m : kSources) {
        if (!s.empty()) s += ", ";
        s += m.id;
    }
    return s;
}

ResolvedModel ensure_model(const ModelSource& src) { return resolve_pair(src); }

ResolvedModel resolve_model(const std::string& id_or_path) {
    if (const ModelSource* src = find_model_source(id_or_path)) return resolve_pair(*src);

    // A path the user named still opens weights under Apple's terms, so the
    // gate runs before the file is touched.
    nn::require_licenses(spirula::license::family::kDepthPro2);

    std::error_code ec;
    NN_CHECK(fs::exists(id_or_path, ec),
             "'%s' is neither a known model id (%s) nor a file that exists",
             id_or_path.c_str(), model_id_list().c_str());
    ResolvedModel r;
    r.weights = id_or_path;
    // A missing config fails in Weights::load with a sentence about the two
    // block lists, rather than here where nothing has been read yet.
    r.config = (fs::path(id_or_path).parent_path() / "config.json").string();
    return r;
}

bool is_weights_path(const std::string& path) {
    const fs::path p(path);
    return p.extension() == ".safetensors";
}

}  // namespace depthpro2
