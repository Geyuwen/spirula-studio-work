// Occupancy occupancy grid lookup: which cells the mesh actually covers, so
// the trainer can refuse to put a splat where the scene has no surface.

#include "engine/Engine.h"
#include "backend/api/BackendRuntime.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct OccGrid {
    int nx = 0, ny = 0, nz = 0;
    float x0 = 0, y0 = 0, z0 = 0, voxel = 0;
    std::vector<uint8_t> cells;
    bool loaded = false;
};

OccGrid& grid() {
    static OccGrid g;
    return g;
}

inline int64_t index(const OccGrid& g, int64_t i, int64_t j, int64_t k) {
    return (i * g.ny + j) * g.nz + k;
}

}  // namespace

bool occ_grid_loaded() { return grid().loaded; }

bool occ_grid_load(const std::string& path) {
    OccGrid& g = grid();
    std::ifstream fh(path, std::ios::binary);
    if (!fh) return false;
    char magic[4] = {0, 0, 0, 0};
    fh.read(magic, 4);
    if (std::memcmp(magic, "OCC1", 4) != 0) return false;
    fh.read(reinterpret_cast<char*>(&g.nx), sizeof(g.nx));
    fh.read(reinterpret_cast<char*>(&g.ny), sizeof(g.ny));
    fh.read(reinterpret_cast<char*>(&g.nz), sizeof(g.nz));
    fh.read(reinterpret_cast<char*>(&g.x0), sizeof(g.x0));
    fh.read(reinterpret_cast<char*>(&g.y0), sizeof(g.y0));
    fh.read(reinterpret_cast<char*>(&g.z0), sizeof(g.z0));
    fh.read(reinterpret_cast<char*>(&g.voxel), sizeof(g.voxel));
    if (g.nx <= 0 || g.ny <= 0 || g.nz <= 0 || g.voxel <= 0) return false;
    const size_t n = (size_t)g.nx * g.ny * g.nz;
    g.cells.resize(n);
    fh.read(reinterpret_cast<char*>(g.cells.data()), (std::streamsize)n);
    if (!fh) return false;
    g.loaded = true;
    return true;
}

// True when a cube of half-extent `radius` around p holds no occupied cell.
// Out of bounds counts as empty: the model never reached there, so nothing
// should grow there either.
bool occ_grid_deep_empty(float px, float py, float pz, float radius) {
    const OccGrid& g = grid();
    if (!g.loaded) return false;
    const float qx = (px - g.x0) / g.voxel;
    const float qy = (py - g.y0) / g.voxel;
    const float qz = (pz - g.z0) / g.voxel;
    const int cells = std::max(0, (int)std::lround(radius / g.voxel));
    const int64_t ci = (int64_t)std::floor(std::min(std::max(qx, -1.0f), (float)g.nx));
    const int64_t cj = (int64_t)std::floor(std::min(std::max(qy, -1.0f), (float)g.ny));
    const int64_t ck = (int64_t)std::floor(std::min(std::max(qz, -1.0f), (float)g.nz));
    if (qx < -1 || qy < -1 || qz < -1 || qx > g.nx || qy > g.ny || qz > g.nz) return true;
    for (int64_t i = ci - cells; i <= ci + cells; i++) {
        if (i < 0 || i >= g.nx) continue;
        for (int64_t j = cj - cells; j <= cj + cells; j++) {
            if (j < 0 || j >= g.ny) continue;
            for (int64_t k = ck - cells; k <= ck + cells; k++) {
                if (k < 0 || k >= g.nz) continue;
                if (g.cells[(size_t)index(g, i, j, k)] != 0) return false;
            }
        }
    }
    return true;
}

// Nearest occupied cell centre, searched outward ring by ring. Returns false
// when the whole grid is empty, which only happens for a broken file.
static bool nearest_occupied(const OccGrid& g, int64_t ci, int64_t cj, int64_t ck,
                             int max_ring, int64_t* oi, int64_t* oj, int64_t* ok) {
    for (int r = 1; r <= max_ring; r++) {
        for (int64_t i = ci - r; i <= ci + r; i++) {
            if (i < 0 || i >= g.nx) continue;
            for (int64_t j = cj - r; j <= cj + r; j++) {
                if (j < 0 || j >= g.ny) continue;
                for (int64_t k = ck - r; k <= ck + r; k++) {
                    if (k < 0 || k >= g.nz) continue;
                    if (g.cells[(size_t)index(g, i, j, k)] == 0) continue;
                    *oi = i; *oj = j; *ok = k;
                    return true;
                }
            }
        }
    }
    return false;
}

// Move every splat standing in an empty cell onto the nearest occupied one.
// Nothing is deleted: a splat that would have grown in free space is placed
// where the mesh says a surface is, which is where it has to end up anyway.
int64_t engine_occ_snap(int64_t num_splats, float radius, int max_ring) {
    OccGrid& g = grid();
    if (!g.loaded || num_splats <= 0) return 0;
    auto& w = engine().world;
    if (w.means.data_ptr() == nullptr) return 0;

    const size_t n = (size_t)num_splats;
    std::vector<float3> hm(n);
    backend::memcpy_sync(hm.data(), w.means.data_ptr(), n * sizeof(float3),
                         backend::MemcpyKind::DeviceToHost);
    int64_t moved = 0;
    for (size_t i = 0; i < n; i++) {
        const float px = hm[i].x, py = hm[i].y, pz = hm[i].z;
        if (!occ_grid_deep_empty(px, py, pz, radius)) continue;
        const int64_t ci = (int64_t)std::floor((px - g.x0) / g.voxel);
        const int64_t cj = (int64_t)std::floor((py - g.y0) / g.voxel);
        const int64_t ck = (int64_t)std::floor((pz - g.z0) / g.voxel);
        int64_t oi, oj, ok;
        if (!nearest_occupied(g, std::min<int64_t>(std::max<int64_t>(ci, 0), g.nx - 1),
                              std::min<int64_t>(std::max<int64_t>(cj, 0), g.ny - 1),
                              std::min<int64_t>(std::max<int64_t>(ck, 0), g.nz - 1),
                              max_ring, &oi, &oj, &ok)) continue;
        hm[i].x = g.x0 + ((float)oi + 0.5f) * g.voxel;
        hm[i].y = g.y0 + ((float)oj + 0.5f) * g.voxel;
        hm[i].z = g.z0 + ((float)ok + 0.5f) * g.voxel;
        ++moved;
    }
    if (moved > 0)
        backend::memcpy_sync(w.means.data_ptr(), hm.data(), n * sizeof(float3),
                             backend::MemcpyKind::HostToDevice);
    return moved;
}
