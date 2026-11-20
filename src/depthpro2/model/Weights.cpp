// Reading a Depth Pro 2 checkpoint off disk and onto the device.
//
// safetensors holds the module paths and the PyTorch layout already, so there is
// no graph and no transposition -- only the two lists config.json states, the
// derivation of each width from a shape, and the repack of five transposed
// convolutions. The names are the reference's exactly, because a translation
// step between this file and the checkpoint is where a silent mismatch lives.

#include "depthpro2/model/Weights.h"

#include "data/Json.h"
#include "depthpro2/Common.h"
#include "nn/vk/Memory.h"
#include "nn/vk/Stream.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace depthpro2 {
namespace {

constexpr uint64_t kAlign = 256;
// 512 MiB per device allocation. A single VkDeviceAddress range has a driver cap
// (4 GB on NVIDIA) and ViT-H is 3.5 GB of weights, so one allocation for the
// whole checkpoint does not fit everywhere.
constexpr uint64_t kChunkBytes = 512ull << 20;

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    NN_CHECK(in.good(), "cannot open '%s'", path.c_str());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

Weights::~Weights() {
    for (nn::DevicePtr p : chunks_) vk::device_free(p);
}

void Weights::load(const std::string& path) {
    std::string config;
    std::error_code ec;
    const std::filesystem::path cfg = std::filesystem::path(path).parent_path() / "config.json";
    if (std::filesystem::exists(cfg, ec)) config = read_text_file(cfg.string());
    loadWithConfig(path, config);
}

void Weights::parseConfig(const std::string& json, const std::string& where) {
    // The two block lists are the one thing the tensors cannot state -- a
    // cross-frame block holds the same thirteen tensors as any other -- so a
    // missing config is an error rather than a model that taps nothing.
    NN_CHECK(!json.empty(),
             "'%s' has no config.json beside it; Depth Pro 2 keeps the pyramid and "
             "cross-frame block lists there and they are not derivable from the weights",
             where.c_str());

    JsonValue root;
    try {
        root = json_parse(json);
    } catch (const std::exception& e) {
        NN_CHECK(false, "'%s': config.json is not JSON (%s)", where.c_str(), e.what());
        return;
    }
    NN_CHECK(root.is_object(), "'%s': config.json is not an object", where.c_str());

    if (const JsonValue* v = root.find("dims_reassemble")) {
        NN_CHECK(v->is_array() && v->arr.size() <= (size_t)Hparams::kMaxPyramid,
                 "'%s': dims_reassemble holds %zu levels; Depth Pro 2 has at most %d",
                 where.c_str(), v->arr.size(), Hparams::kMaxPyramid);
        for (size_t i = 0; i < v->arr.size(); ++i)
            hp_.dims_reassemble[i] = (int)v->arr[i].as_int(0);
    }
    if (const JsonValue* v = root.find("reassembled_blocks")) {
        NN_CHECK(v->is_array() && !v->arr.empty(),
                 "'%s': reassembled_blocks is empty", where.c_str());
        NN_CHECK(v->arr.size() <= (size_t)Hparams::kMaxPyramid,
                 "'%s': reassembled_blocks holds %zu; the decoder takes at most %d",
                 where.c_str(), v->arr.size(), Hparams::kMaxPyramid);
        hp_.n_reassembled = (int)v->arr.size();
        for (size_t i = 0; i < v->arr.size(); ++i)
            hp_.reassembled_blocks[i] = (int)v->arr[i].as_int(-1);
    }
    if (const JsonValue* v = root.find("cross_frame_blocks")) {
        NN_CHECK(v->is_array(), "'%s': cross_frame_blocks is not an array", where.c_str());
        NN_CHECK(v->arr.size() <= (size_t)Hparams::kMaxCrossFrame,
                 "'%s': cross_frame_blocks holds %zu; at most %d are supported",
                 where.c_str(), v->arr.size(), Hparams::kMaxCrossFrame);
        hp_.n_cross_frame = (int)v->arr.size();
        for (size_t i = 0; i < v->arr.size(); ++i)
            hp_.cross_frame_blocks[i] = (int)v->arr[i].as_int(-1);
    }
    if (const JsonValue* v = root.find("dim_decoder")) hp_.dim_decoder = (int)v->as_int(0);
}

void Weights::repackTranspose(Staged& s, int patch) {
    // [Cin, Cout, k, k] -> [Cout*k*k, Cin]: the kernel is non-overlapping, so
    // one input channel produces Cout*k*k projections in that order.
    const int64_t cin = s.shape[0], cout = s.shape[1];
    const int64_t taps = (int64_t)patch * patch;
    std::vector<float> dst((size_t)(cin * cout * taps));
    for (int64_t ci = 0; ci < cin; ++ci)
        for (int64_t co = 0; co < cout; ++co)
            for (int64_t i = 0; i < patch; ++i)
                for (int64_t j = 0; j < patch; ++j)
                    dst[(size_t)(((co * taps) + i * patch + j) * cin + ci)] =
                        s.data[(size_t)(((ci * cout + co) * patch + i) * patch + j)];
    s.data.swap(dst);
    s.shape = {cout * taps, cin};
}

void Weights::deriveFromTensors() {
    const nn::Tensor pe = get("encoder.patch_embed.proj.weight");
    NN_CHECK(pe.ndim == 4, "'%s': patch_embed.proj.weight has rank %d", path_.c_str(), pe.ndim);
    hp_.embed_dim = (int)pe.shape[0];
    hp_.patch = (int)pe.shape[2];
    NN_CHECK(pe.shape[2] == pe.shape[3], "'%s': patch_embed.proj.weight is not square",
             path_.c_str());

    // head_dim is 64 at every published width (384/6, 768/12, 1024/16, 1280/20)
    // and no tensor records the head count, so the width picks it.
    NN_CHECK(hp_.embed_dim % 64 == 0,
             "'%s': embed_dim %d is not a multiple of 64, so the head count is not derivable",
             path_.c_str(), hp_.embed_dim);
    hp_.num_heads = hp_.embed_dim / 64;

    hp_.mlp_hidden = (int)get("encoder.blocks.0.mlp.fc1.weight").shape[0];
    hp_.depth = 0;
    while (has("encoder.blocks." + std::to_string(hp_.depth) + ".norm1.weight")) ++hp_.depth;
    NN_CHECK(hp_.depth > 0, "'%s' has no encoder blocks", path_.c_str());

    const nn::Tensor reg = get("encoder.reg_token");
    hp_.num_register_tokens = (int)(reg.ndim == 3 ? reg.shape[1] : 1);

    // The two lists came from config.json. Hold them to the file: a block index
    // past the last one, or a pyramid level with no reassemble module, is a
    // config that does not describe these weights.
    NN_CHECK(hp_.n_reassembled > 0,
             "'%s': config.json has no reassembled_blocks", path_.c_str());
    for (int i = 0; i < hp_.n_reassembled; ++i) {
        const int b = hp_.reassembled_blocks[i];
        NN_CHECK(b >= 0 && b < hp_.depth,
                 "'%s': reassembled_blocks[%d] = %d, but the encoder has %d blocks",
                 path_.c_str(), i, b, hp_.depth);
        NN_CHECK(has("encoder.reassemble." + std::to_string(i) + ".0.weight"),
                 "'%s': reassembled_blocks names %d levels but there is no "
                 "encoder.reassemble.%d", path_.c_str(), hp_.n_reassembled, i);
    }
    for (int i = 0; i < hp_.n_cross_frame; ++i) {
        const int b = hp_.cross_frame_blocks[i];
        NN_CHECK(b >= 0 && b < hp_.depth,
                 "'%s': cross_frame_blocks[%d] = %d, but the encoder has %d blocks",
                 path_.c_str(), i, b, hp_.depth);
    }
    // Increasing, so the pyramid list is in encoder order and the decoder can
    // walk it with a reverse loop.
    for (int i = 1; i < hp_.n_reassembled; ++i)
        NN_CHECK(hp_.reassembled_blocks[i] > hp_.reassembled_blocks[i - 1],
                 "'%s': reassembled_blocks is not increasing (%d then %d)", path_.c_str(),
                 hp_.reassembled_blocks[i - 1], hp_.reassembled_blocks[i]);

    // The decoder's convs carry [dim_decoder, dims_reassemble[level], 3, 3]. Read
    // those back and hold config.json to them; take dim_decoder from the file
    // when config.json did not say.
    for (int i = 0; i < hp_.n_reassembled; ++i) {
        const nn::Tensor w = getf("decoder.convs.%d.weight", i);
        NN_CHECK(w.ndim == 4 && w.shape[2] == 3 && w.shape[3] == 3,
                 "'%s': decoder.convs.%d.weight is not 3x3", path_.c_str(), i);
        if (hp_.dims_reassemble[i] != 0)
            NN_CHECK(hp_.dims_reassemble[i] == (int)w.shape[1],
                     "'%s': config.json says level %d has %d channels, the weight has %d",
                     path_.c_str(), i, hp_.dims_reassemble[i], (int)w.shape[1]);
        // The reassemble module's 1x1 projects to this level's width, so this is
        // a real cross-check of the two, not a tautology.
        const nn::Tensor proj = getf("encoder.reassemble.%d.0.weight", i);
        NN_CHECK((int)proj.shape[0] == (int)w.shape[1],
                 "'%s': reassemble.%d projects to %d channels, decoder.convs.%d wants %d",
                 path_.c_str(), i, (int)proj.shape[0], i, (int)w.shape[1]);
        if (hp_.dims_reassemble[i] == 0) hp_.dims_reassemble[i] = (int)proj.shape[0];
        if (i == 0) {
            NN_CHECK(hp_.dim_decoder == 0 || hp_.dim_decoder == (int)w.shape[0],
                     "'%s': config.json says dim_decoder %d, the weight has %d",
                     path_.c_str(), hp_.dim_decoder, (int)w.shape[0]);
            if (hp_.dim_decoder == 0) hp_.dim_decoder = (int)w.shape[0];
        }
    }
    NN_CHECK(hp_.n_reassembled == 3 || hp_.n_reassembled == 4,
             "'%s': the decoder takes 3 or 4 pyramid levels, config.json says %d",
             path_.c_str(), hp_.n_reassembled);

    // The head halves the decoder's width before its first conv, and widens from
    // 32 to 1 at the end.
    const nn::Tensor h0 = get("head.0.weight");
    NN_CHECK((int)h0.shape[1] == hp_.dim_decoder,
             "'%s': head.0 takes %d channels, the decoder emits %d", path_.c_str(),
             (int)h0.shape[1], hp_.dim_decoder);
    NN_CHECK((int)h0.shape[0] == hp_.dim_decoder / 2,
             "'%s': head.0 emits %d channels, expected dim_decoder/2 = %d", path_.c_str(),
             (int)h0.shape[0], hp_.dim_decoder / 2);
    NN_CHECK((int)get("head.4.weight").shape[0] == 1,
             "'%s': head.4 does not emit one channel", path_.c_str());

    // Which pyramid levels upsample with a transposed convolution, and of what
    // kernel. Levels 0 and 1 do (4x4 and 2x2); level 3's second op is a stride-2
    // Conv2d, which is a plain conv2d with padding, not a transpose.
    for (int i = 0; i < hp_.n_reassembled; ++i) {
        const std::string up = "encoder.reassemble." + std::to_string(i) + ".1.weight";
        if (!has(up)) continue;
        const nn::Tensor w = get(up);
        NN_CHECK(w.ndim == 4 && w.shape[2] == w.shape[3] && w.shape[2] >= 1,
                 "'%s': %s has a non-square kernel", path_.c_str(), up.c_str());
        // A stride-2 3x3 conv is not a transpose: its kernel is 3, not 2, and it
        // overlaps. Only kernel == stride is the non-overlapping form this
        // repack implements, and only levels 0 and 1 use it.
        if (i == 0 || i == 1) {
            const int64_t k = w.shape[2];
            NN_CHECK(k == (i == 0 ? 4 : 2),
                     "'%s': %s has kernel %lld; level %d upsamples by %d", path_.c_str(),
                     up.c_str(), (long long)k, i, i == 0 ? 4 : 2);
            transpose_patch_[i] = (int)k;
        }
    }
    NN_CHECK(transpose_patch_[0] != 0 && transpose_patch_[1] != 0,
             "'%s': the pyramid's two upsamplers are missing", path_.c_str());

    // The head's transposed convolution is 2x2, stride 2.
    const nn::Tensor h1 = get("head.1.weight");
    NN_CHECK(h1.ndim == 4 && h1.shape[2] == 2 && h1.shape[3] == 2,
             "'%s': head.1.weight is not a 2x2 kernel", path_.c_str());
    NN_CHECK((int)h1.shape[0] == (int)h1.shape[1],
             "'%s': head.1 changes %d channels to %d; the head keeps its width there",
             path_.c_str(), (int)h1.shape[0], (int)h1.shape[1]);
}

void Weights::upload(std::vector<Staged>& staged) {
    uint64_t chunk_used = 0, cursor = 0;
    std::vector<uint64_t> chunk_sizes;
    std::vector<std::pair<uint32_t, uint64_t>> placement(staged.size());
    for (size_t i = 0; i < staged.size(); ++i) {
        const uint64_t bytes = (uint64_t)staged[i].data.size() * 4u;
        chunk_used = align_up(chunk_used, kAlign);
        if (chunk_used != 0 && chunk_used + bytes > kChunkBytes) {
            chunk_sizes.push_back(chunk_used);
            chunk_used = 0;
        }
        placement[i] = {(uint32_t)chunk_sizes.size(), chunk_used};
        chunk_used += bytes;
        cursor += bytes;
    }
    if (chunk_used) chunk_sizes.push_back(chunk_used);
    for (size_t i = 0; i < chunk_sizes.size(); ++i)
        chunks_.push_back(vk::device_alloc(chunk_sizes[i], "depthpro2-weights"));
    device_bytes_ = cursor;

    for (size_t i = 0; i < staged.size(); ++i) {
        Staged& s = staged[i];
        nn::Tensor t = tensors_.at(s.name);
        t.ptr = chunks_[placement[i].first] + placement[i].second;
        nn::tensor_from_host(t, s.data.data(), (int64_t)s.data.size());
        tensors_[s.name] = t;
        std::vector<float>().swap(s.data);
    }
    vk::Stream::get().sync();
}

void Weights::loadWithConfig(const std::string& path, const std::string& config_json) {
    NN_CHECK(!loaded_, "Weights::load called twice");
    path_ = path;
    parseConfig(config_json, path);

    SafetensorsFile file(path);

    // Read one tensor at a time rather than collecting the whole file as floats:
    // ViT-H is 3.5 GB, and the host copy would double at the moment the device
    // copy is built.
    std::vector<std::string> names = file.names();
    std::sort(names.begin(), names.end());
    std::vector<Staged> staged;
    staged.reserve(names.size());
    for (const std::string& name : names) {
        nn::OnnxTensor t = file.read(name);
        NN_CHECK(t.shape.size() <= 4, "'%s': '%s' has rank %zu; nn::Tensor holds 4",
                 path_.c_str(), name.c_str(), t.shape.size());
        Staged s;
        s.name = name;
        s.shape = std::move(t.shape);
        s.data = std::move(t.data);
        staged.push_back(std::move(s));
    }
    NN_CHECK(!staged.empty(), "'%s' holds no tensors", path_.c_str());

    // deriveFromTensors() reads shapes only, so it runs before the upload with
    // placeholder pointers: a bad checkpoint fails here, with the tensor named,
    // and never allocates.
    for (const Staged& s : staged) {
        nn::Tensor t;
        t.dtype = nn::DType::F32;
        t.ndim = (int32_t)std::max<size_t>(s.shape.size(), 1);
        for (size_t d = 0; d < s.shape.size(); ++d) t.shape[d] = s.shape[d];
        if (s.shape.empty()) t.shape[0] = 1;
        tensors_[s.name] = t;
    }
    deriveFromTensors();

    // Repack the three transposed convolutions in place: the original layout has
    // no reader, and keeping both copies would hold 16x the level-0 upsampler on
    // the device for nothing.
    struct Repacked { int level; std::string name; };
    std::vector<Repacked> pyramid;
    for (int level = 0; level < hp_.n_reassembled; ++level) {
        const int patch = transpose_patch_[level];
        if (patch == 0) continue;
        const std::string up = "encoder.reassemble." + std::to_string(level) + ".1.weight";
        for (Staged& s : staged) {
            if (s.name != up) continue;
            repackTranspose(s, patch);
            nn::Tensor& t = tensors_.at(up);
            t.ndim = (int32_t)s.shape.size();
            for (size_t d = 0; d < s.shape.size(); ++d) t.shape[d] = s.shape[d];
            pyramid.push_back({level, up});
            break;
        }
    }
    {
        const std::string head_up = "head.1.weight";
        for (Staged& s : staged) {
            if (s.name != head_up) continue;
            repackTranspose(s, kHeadUpsamplePatch);
            nn::Tensor& t = tensors_.at(head_up);
            t.ndim = (int32_t)s.shape.size();
            for (size_t d = 0; d < s.shape.size(); ++d) t.shape[d] = s.shape[d];
            break;
        }
    }
    // The decoder's fusion blocks upsample with their own 2x2 transposes, one
    // per level the decoder walks.
    for (int level = 0; level < hp_.n_reassembled; ++level) {
        const std::string name = "decoder.fusions." + std::to_string(level) + ".deconv.weight";
        for (Staged& s : staged) {
            if (s.name != name) continue;
            repackTranspose(s, 2);
            nn::Tensor& t = tensors_.at(name);
            t.ndim = (int32_t)s.shape.size();
            for (size_t d = 0; d < s.shape.size(); ++d) t.shape[d] = s.shape[d];
            break;
        }
    }

    upload(staged);

    for (const Repacked& r : pyramid) transpose_w_[r.level] = tensors_.at(r.name);
    for (int level = 0; level < hp_.n_reassembled; ++level)
        fusion_w_[level] = getf("decoder.fusions.%d.deconv.weight", level);
    head_up_w_ = tensors_.at("head.1.weight");
    NN_CHECK(head_up_w_.valid() && transpose_w_[0].valid() && transpose_w_[1].valid(),
             "'%s': the transposed convolutions were not packed", path_.c_str());

    loaded_ = true;
}

nn::Tensor Weights::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) return it->second;
    // A typo here would otherwise be a null tensor that faults in the forward
    // pass with no name attached. Offer the names that share a suffix.
    std::string similar;
    const size_t dot = name.rfind('.');
    const std::string tail = dot == std::string::npos ? name : name.substr(dot);
    for (const auto& kv : tensors_) {
        const std::string& k = kv.first;
        if (k.size() >= tail.size() &&
            k.compare(k.size() - tail.size(), tail.size(), tail) == 0) {
            if (!similar.empty()) similar += ", ";
            similar += k;
            if (similar.size() > 200) { similar += ", ..."; break; }
        }
    }
    NN_CHECK(false, "'%s' has no tensor '%s'%s%s", path_.c_str(), name.c_str(),
             similar.empty() ? "" : "; similarly named: ", similar.c_str());
    return nn::Tensor();
}

nn::Tensor Weights::getf(const char* fmt, ...) const {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    return get(buf);
}

nn::Tensor Weights::transposeW(int level) const {
    NN_CHECK(level >= 0 && level < hp_.n_reassembled,
             "transposeW(%d): the model has %d levels", level, hp_.n_reassembled);
    NN_CHECK(transpose_w_[level].valid(),
             "pyramid level %d has no transposed convolution (its reassemble module "
             "upsamples with a plain conv or not at all)", level);
    return transpose_w_[level];
}

nn::Tensor Weights::fusionDeconvW(int level) const {
    NN_CHECK(level >= 0 && level < hp_.n_reassembled,
             "fusionDeconvW(%d): the model has %d levels", level, hp_.n_reassembled);
    return fusion_w_[level];
}

}  // namespace depthpro2
