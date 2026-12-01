// LidarSeed.cpp -- fuse a PCD laser scan into the sparse seed cloud.
//
// The reconstruction's own points cover walls and furniture; the scan's value
// is the floor, which the reconstruction samples too sparsely to give the floor
// gaussians a thin sheet to start from. Only floor points are merged, and they
// are thinned to a grid first: a raw scan is orders of magnitude denser than
// training needs. docs/notes/lidar-seed.md.

#include "data/LidarSeed.h"
#include "data/FileBytes.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace spirula::lidarseed {
namespace {

std::vector<double> numbers_after(const std::string& line) {
    std::vector<double> out;
    const char* p = line.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) break;
        char* end = nullptr;
        const double value = std::strtod(p, &end);
        if (end == p) break;
        out.push_back(value);
        p = end;
    }
    return out;
}

// The xyz columns of a PCD, resolved once from its header. Rows are fixed
// width, so a binary file is a stride walk and an ascii one a number walk.
struct Layout {
    int64_t count = 0;
    int ix = -1, iy = -1, iz = -1;
    bool binary = false;
    int64_t row_bytes = 0;
    int64_t data_offset = 0;
    std::vector<int64_t> offsets;
    std::vector<int> sizes;
};

Layout parse_header(const std::string& bytes, const std::string& path) {
    Layout out;
    std::vector<std::string> names;
    size_t pos = 0;
    while (pos < bytes.size()) {
        const size_t eol = bytes.find('\n', pos);
        const size_t end = eol == std::string::npos ? bytes.size() : eol;
        std::string line = bytes.substr(pos, end - pos);
        pos = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t space = line.find(' ');
        const std::string key = line.substr(0, space);
        const std::string rest = space == std::string::npos ? "" : line.substr(space + 1);
        if (key == "DATA") {
            out.binary = rest.compare(0, 6, "binary") == 0;
            if (rest == "binary_compressed")
                throw std::runtime_error("compressed PCD is not supported: " + path);
            out.data_offset = (int64_t)pos;
            break;
        }
        if (key == "POINTS") {
            out.count = (int64_t)std::strtoll(rest.c_str(), nullptr, 10);
        } else if (key == "FIELDS") {
            size_t p = 0;
            while (p < rest.size()) {
                size_t q = rest.find(' ', p);
                if (q == std::string::npos) q = rest.size();
                if (q > p) names.push_back(rest.substr(p, q - p));
                p = q + 1;
            }
        } else if (key == "SIZE") {
            for (double v : numbers_after(rest)) out.sizes.push_back((int)v);
        }
    }
    for (size_t i = 0; i < names.size(); i++) {
        if (names[i] == "x") out.ix = (int)i;
        else if (names[i] == "y") out.iy = (int)i;
        else if (names[i] == "z") out.iz = (int)i;
    }
    if (out.ix < 0 || out.iy < 0 || out.iz < 0)
        throw std::runtime_error("PCD has no x/y/z field: " + path);
    if (out.sizes.size() != names.size())
        throw std::runtime_error("PCD SIZE does not match FIELDS: " + path);
    out.offsets.assign(names.size(), 0);
    int64_t offset = 0;
    for (size_t i = 0; i < names.size(); i++) {
        out.offsets[i] = offset;
        offset += out.sizes[i];
    }
    out.row_bytes = offset;
    if (out.count <= 0)
        throw std::runtime_error("PCD declares no points: " + path);
    return out;
}

}  // namespace

std::vector<Point> read_pcd(const std::string& path) {
    const std::string bytes = read_file_bytes(path, "PCD");
    const Layout layout = parse_header(bytes, path);
    const auto coord = [&](int64_t row_start, int field) {
        // float32 is what every writer emits; a double column is read the same
        // way from its low half only if SIZE says 4.
        const int64_t at = row_start + layout.offsets[(size_t)field];
        const int size = layout.sizes[(size_t)field];
        if (size == 8) {
            double v;
            std::memcpy(&v, bytes.data() + at, sizeof v);
            return v;
        }
        float v;
        std::memcpy(&v, bytes.data() + at, sizeof v);
        return (double)v;
    };

    std::vector<Point> points;
    points.reserve((size_t)layout.count);
    if (layout.binary) {
        if (layout.data_offset + layout.count * layout.row_bytes > (int64_t)bytes.size())
            throw std::runtime_error("PCD binary body is shorter than its header says: " + path);
        for (int64_t i = 0; i < layout.count; i++) {
            const int64_t row = layout.data_offset + i * layout.row_bytes;
            Point p;
            p.xyz[0] = coord(row, layout.ix);
            p.xyz[1] = coord(row, layout.iy);
            p.xyz[2] = coord(row, layout.iz);
            points.push_back(p);
        }
        return points;
    }

    // ascii: one row per line, numbers in field order.
    size_t pos = (size_t)layout.data_offset;
    while (pos < bytes.size() && (int64_t)points.size() < layout.count) {
        const size_t eol = bytes.find('\n', pos);
        const size_t end = eol == std::string::npos ? bytes.size() : eol;
        const std::vector<double> row = numbers_after(bytes.substr(pos, end - pos));
        pos = end + 1;
        if ((int)row.size() <= std::max({layout.ix, layout.iy, layout.iz})) continue;
        Point p;
        p.xyz[0] = row[(size_t)layout.ix];
        p.xyz[1] = row[(size_t)layout.iy];
        p.xyz[2] = row[(size_t)layout.iz];
        points.push_back(p);
    }
    return points;
}

ColmapPoints3D fuse(const ColmapPoints3D& colmap, const std::vector<Point>& scan,
                    const Options& options, Stats* stats) {
    Stats local;
    local.scan_points = (int64_t)scan.size();
    local.colmap_in = colmap.num();

    // The floor: the z holding most scan points, taken over a coarse histogram
    // so a single stray return cannot name it. Gravity-aligned z is what the
    // capture pipeline produces; both clouds here share that frame.
    if (scan.empty()) {
        if (stats) *stats = local;
        return colmap;
    }
    double lo = scan[0].xyz[2], hi = scan[0].xyz[2];
    for (const Point& p : scan) {
        lo = std::min(lo, p.xyz[2]);
        hi = std::max(hi, p.xyz[2]);
    }
    const int kBins = 2000;
    const double bin = (hi - lo) / kBins > 0 ? (hi - lo) / kBins : 1.0;
    std::vector<int64_t> histogram((size_t)kBins, 0);
    for (const Point& p : scan) {
        int64_t b = (int64_t)((p.xyz[2] - lo) / bin);
        b = std::min<int64_t>(std::max<int64_t>(b, 0), kBins - 1);
        histogram[(size_t)b]++;
    }
    const int64_t modal = (int64_t)(std::max_element(histogram.begin(), histogram.end()) -
                                    histogram.begin());
    const double floor_z = lo + (modal + 0.5) * bin;

    // Thin the floor band to a grid, keeping one point per cell.
    std::unordered_map<uint64_t, int32_t> cell_of;
    cell_of.reserve(scan.size() / 4 + 16);
    const double inverse = 1.0 / std::max(options.voxel, 1e-4f);
    std::vector<Point> thinned;
    for (const Point& p : scan) {
        if (std::fabs(p.xyz[2] - floor_z) > options.floor_band) continue;
        local.scan_floor++;
        const int64_t cx = (int64_t)std::floor(p.xyz[0] * inverse);
        const int64_t cy = (int64_t)std::floor(p.xyz[1] * inverse);
        const int64_t cz = (int64_t)std::floor(p.xyz[2] * inverse);
        const uint64_t key = (uint64_t)(cx & 0x1FFFFF) | ((uint64_t)(cy & 0x1FFFFF) << 21) |
                             ((uint64_t)(cz & 0x1FFFFF) << 42);
        if (cell_of.emplace(key, (int32_t)thinned.size()).second) thinned.push_back(p);
    }
    local.scan_kept = (int64_t)thinned.size();

    // Reconstruction points are kept byte for byte: their color comes from real
    // observations, and a caller relies on that (the pipeline's assert).
    ColmapPoints3D fused;
    fused.xyz = colmap.xyz;
    fused.rgb = colmap.rgb;
    local.colmap_kept = colmap.num();

    // Binned, not pairwise: 327k x 400k never finishes on a real block map.
    const double cell = 1.0;
    auto key_of = [&](double x, double y, double z) {
        const int64_t cx = (int64_t)std::floor(x / cell);
        const int64_t cy = (int64_t)std::floor(y / cell);
        const int64_t cz = (int64_t)std::floor(z / cell);
        return (uint64_t)(cx & 0x1FFFFF) | ((uint64_t)(cy & 0x1FFFFF) << 21) |
               ((uint64_t)(cz & 0x1FFFFF) << 42);
    };
    std::unordered_map<uint64_t, std::vector<int32_t>> grid;
    grid.reserve((size_t)colmap.num() / 4 + 16);
    for (int64_t i = 0; i < colmap.num(); i++)
        grid[key_of(colmap.xyz[(size_t)i * 3 + 0], colmap.xyz[(size_t)i * 3 + 1],
                    colmap.xyz[(size_t)i * 3 + 2])]
            .push_back((int32_t)i);

    // Presence, not distance: a floor point survives when a reconstruction
    // point shares a 0.5 m cell within `reach`.
    const double fp = 0.5;
    const int fp_span = std::max(1, (int)std::ceil(options.reach / fp));
    std::unordered_set<uint64_t> footprint;
    footprint.reserve((size_t)colmap.num());
    auto fp_key = [&](int64_t cx, int64_t cy) {
        return (uint64_t)(cx & 0xFFFFFFFFull) | ((uint64_t)(cy & 0xFFFFFFFFull) << 32);
    };
    for (int64_t i = 0; i < colmap.num(); i++)
        footprint.insert(fp_key((int64_t)std::floor(colmap.xyz[(size_t)i * 3 + 0] / fp),
                                (int64_t)std::floor(colmap.xyz[(size_t)i * 3 + 1] / fp)));
    auto inside_reach = [&](double x, double y) {
        const int64_t cx = (int64_t)std::floor(x / fp);
        const int64_t cy = (int64_t)std::floor(y / fp);
        for (int dx = -fp_span; dx <= fp_span; dx++)
            for (int dy = -fp_span; dy <= fp_span; dy++)
                if (footprint.count(fp_key(cx + dx, cy + dy))) return true;
        return false;
    };
    const double dedupe2 = (double)options.dedupe * options.dedupe;
    const double color2 = cell * cell;
    for (const Point& p : thinned) {
        // 27 neighbouring cells: the scan point can sit anywhere in its own.
        int64_t nearest = -1;
        double nearest2 = color2;
        const int64_t bx = (int64_t)std::floor(p.xyz[0] / cell);
        const int64_t by = (int64_t)std::floor(p.xyz[1] / cell);
        const int64_t bz = (int64_t)std::floor(p.xyz[2] / cell);
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dz = -1; dz <= 1; dz++) {
                    const uint64_t key = (uint64_t)((bx + dx) & 0x1FFFFF) |
                                         ((uint64_t)((by + dy) & 0x1FFFFF) << 21) |
                                         ((uint64_t)((bz + dz) & 0x1FFFFF) << 42);
                    const auto it = grid.find(key);
                    if (it == grid.end()) continue;
                    for (int32_t candidate : it->second) {
                        const double ex = colmap.xyz[(size_t)candidate * 3 + 0] - p.xyz[0];
                        const double ey = colmap.xyz[(size_t)candidate * 3 + 1] - p.xyz[1];
                        const double ez = colmap.xyz[(size_t)candidate * 3 + 2] - p.xyz[2];
                        const double d2 = ex * ex + ey * ey + ez * ez;
                        if (d2 < nearest2) { nearest2 = d2; nearest = candidate; }
                    }
                }
        if (nearest >= 0 && nearest2 <= dedupe2) continue;   // the model has it
        if (!inside_reach(p.xyz[0], p.xyz[1])) { local.reach_dropped++; continue; }
        fused.xyz.push_back(p.xyz[0]);
        fused.xyz.push_back(p.xyz[1]);
        fused.xyz.push_back(p.xyz[2]);
        if (nearest >= 0) {
            fused.rgb.push_back(colmap.rgb[(size_t)nearest * 3 + 0]);
            fused.rgb.push_back(colmap.rgb[(size_t)nearest * 3 + 1]);
            fused.rgb.push_back(colmap.rgb[(size_t)nearest * 3 + 2]);
        } else {
            fused.rgb.push_back(128);
            fused.rgb.push_back(128);
            fused.rgb.push_back(128);
        }
        local.appended++;
    }
    if (stats) *stats = local;
    return fused;
}

}  // namespace spirula::lidarseed
