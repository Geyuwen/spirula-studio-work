#pragma once
// Fuses a laser scan into the sparse reconstruction's seed points: the scan
// covers the ground evenly where COLMAP leaves holes, and thinning it to a
// grid makes the floor a thin sheet instead of a cloud. docs/notes/
// lidar-seed.md.

#include "data/DatasetParser.h"

#include <cstdint>
#include <string>
#include <vector>

namespace spirula::lidarseed {

// One point of the fused cloud.
struct Point {
    double xyz[3] = {0, 0, 0};
    uint8_t rgb[3] = {0, 0, 0};
};

struct Options {
    // Grid the scan is thinned to, in metres. The scan is far denser than the
    // reconstruction and than training needs; 0.05 keeps the floor continuous
    // at the scale a human walks past it.
    float voxel = 0.05f;
    // Ground band: a scan point this close to the fitted floor plane counts as
    // floor, and only floor points are thinned and merged. Tree crowns and
    // facades land in the images anyway and would only add floaters.
    float floor_band = 0.15f;
    // A scan point this close to a reconstruction point is dropped: the
    // reconstruction has it, and its color comes from a real observation.
    float dedupe = 0.05f;
    // Drops scan points this far from the reconstruction's footprint: the
    // 108 m scan around a 52 m block map stretched train_frame_scale to 0.06.
    float reach = 3.0f;
};

// Reads a binary/ascii `.pcd` (x y z, optionally rgb), returning the xyz only.
// Throws std::runtime_error when the file is missing or carries no xyz.
std::vector<Point> read_pcd(const std::string& path);

// Appends floor points thinned to `voxel`, colored from the nearest
// reconstruction point within a metre (neutral gray past it).
struct Stats {
    int64_t scan_points = 0;
    int64_t scan_floor = 0;
    int64_t scan_kept = 0;
    int64_t colmap_in = 0;
    int64_t colmap_kept = 0;
    int64_t appended = 0;
    int64_t reach_dropped = 0;
};
ColmapPoints3D fuse(const ColmapPoints3D& colmap, const std::vector<Point>& scan,
                    const Options& options, Stats* stats = nullptr);

}  // namespace spirula::lidarseed
