#pragma once
// Which Depth Pro 2 checkpoints exist, and what has to be accepted first.
//
// Every published checkpoint carries Apple's research-only licence, which
// excludes commercial use outright and so is not compatible with this
// repository's GPLv3. The weights are therefore never bundled and never
// mirrored: they are fetched from Apple's CDN at runtime, after the user accepts
// the terms (core/LicenseConsent.h), exactly as the SAM checkpoints are. The
// code that reads them is a reimplementation, so the licence reaches the
// weights and not this tree.

#include "nn/io/Fetch.h"

#include <string>

namespace depthpro2 {

struct ModelSource {
    const char* id = nullptr;
    // One artifact in two files: the config carries the two block lists and
    // cannot be derived. Cached under two names -- upstream they are both
    // `config.json`.
    nn::FetchFile weights;
    nn::FetchFile config;
};

// Null when `id` is not a Depth Pro 2 depth preset.
const ModelSource* find_model_source(const std::string& id);

// The presets, comma-separated, for a usage message.
std::string model_id_list();

// What a resolved model is: the two files, on disk.
struct ResolvedModel {
    std::string weights;
    std::string config;
};

// Fetches (or confirms) both files and returns their local paths. Throws when
// the licence has not been accepted.
ResolvedModel ensure_model(const ModelSource& src);

// A known id resolved to its cached pair, or `id_or_path` beside the
// `config.json` in its own directory. Either way the licence gate runs first: a
// user-supplied path still opens weights under those terms.
ResolvedModel resolve_model(const std::string& id_or_path);

// True when `path` names weights rather than a preset id. The extension is the
// only signal available before a file is opened, and it is the one thing that
// separates this family from the ONNX exports beside it.
bool is_weights_path(const std::string& path);

}  // namespace depthpro2
