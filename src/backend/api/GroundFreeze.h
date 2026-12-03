#pragma once

#include <cstdint>

namespace backend {
// BDA layout shared with the Vulkan optimizer and exploration noise shaders.
struct GroundFreezeParams {
    uint64_t grid = 0;
    uint32_t nx = 0, ny = 0;
    float half_band = 0;
    float x0 = 0, y0 = 0, dx = 0, dy = 0;
};
static_assert(sizeof(GroundFreezeParams) == 40);

inline thread_local GroundFreezeParams ground_freeze_dispatch;
class GroundFreezeScope {
    GroundFreezeParams previous = ground_freeze_dispatch;
public:
    explicit GroundFreezeScope(GroundFreezeParams params) { ground_freeze_dispatch = params; }
    ~GroundFreezeScope() { ground_freeze_dispatch = previous; }
    GroundFreezeScope(const GroundFreezeScope&) = delete;
};
}
