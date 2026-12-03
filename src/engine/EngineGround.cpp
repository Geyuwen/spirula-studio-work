// Ground-plane projection, applied to the world splats between steps.
//
// The photometric loss cannot flatten a floor seen at a grazing angle: on DS2
// (median pitch 6 degrees) a disc's centre moves a centimetre with almost no
// residual change, so the floor stays a 2 cm cloud and reads as haze. This
// projects it onto an external surface instead. Measured on DS2 at 15000
// steps: z MAD 16.5 mm and 14.7% of discs lying flat, against brush's 1.4 mm
// and 82%. Host-side because a shader-side loss needs a backward and the
// Vulkan SPIR-V needs slangc 2026.2.1, which this host does not have.
// docs/notes/ground-projection.md is the long form.

#include "engine/Engine.h"
#include "backend/api/BackendRuntime.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <vector>

namespace {

// The grid tools/make_ground_grid.py writes; h is NaN where uncovered.
struct GroundGrid {
    int nx = 0, ny = 0;
    double x0 = 0, y0 = 0, dx = 0, dy = 0;
    std::vector<float> cell;      // 4 floats per cell
    bool loaded = false;

    bool load(const std::string& path) {
        std::ifstream fh(path, std::ios::binary);
        if (!fh) return false;
        char magic[4] = {};
        fh.read(magic, 4);
        if (std::memcmp(magic, "GND1", 4) != 0) return false;
        int32_t n[2] = {};
        float o[2] = {};
        float d[2] = {};
        fh.read(reinterpret_cast<char*>(n), sizeof(n));
        fh.read(reinterpret_cast<char*>(o), sizeof(o));
        fh.read(reinterpret_cast<char*>(d), sizeof(d));
        if (!fh || n[0] <= 0 || n[1] <= 0 || !(d[0] > 0 && d[1] > 0) ||
            !std::isfinite(d[0]) || !std::isfinite(d[1]) ||
            !std::isfinite(o[0]) || !std::isfinite(o[1])) return false;
        nx = n[0];
        ny = n[1];
        x0 = o[0];
        y0 = o[1];
        dx = d[0];
        dy = d[1];
        cell.resize(size_t(nx) * ny * 4);
        fh.read(reinterpret_cast<char*>(cell.data()),
                std::streamsize(cell.size() * sizeof(float)));
        if (!fh) return false;
        loaded = true;
        return true;
    }

    // NaN height means "no constraint"; anything else is a surface.
    bool at(float x, float y, float& h, float n[3]) const {
        const double ix = (x - x0) / dx, iy = (y - y0) / dy;
        if (!(ix >= 0 && ix < nx && iy >= 0 && iy < ny)) return false;
        const int i = int(ix), j = int(iy);
        const float* c = &cell[(size_t(i) * ny + j) * 4];
        h = c[0];
        if (!std::isfinite(h)) return false;
        n[0] = c[1];
        n[1] = c[2];
        n[2] = c[3];
        return true;
    }
};

GroundGrid& grid() {
    static GroundGrid g;
    return g;
}

// Rows of the rotation matrix a unit quaternion stands for, matching the
// (w, x, y, z) order the engine stores.
void quat_to_mat(const float q[4], float R[9]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

// Rotation taking direction `a` onto direction `b`, as a unit quaternion.
// The splat's thinnest axis is whatever local axis its smallest log scale
// names, so the axis to turn is R times that local axis -- never +z.
void quat_dir_to_dir(const float a[3], const float b[3], float q[4]) {
    const float ax = a[1] * b[2] - a[2] * b[1];
    const float ay = a[2] * b[0] - a[0] * b[2];
    const float az = a[0] * b[1] - a[1] * b[0];
    const float sina = std::sqrt(ax * ax + ay * ay + az * az);
    const float cosa = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (sina < 1e-6f) {
        if (cosa > 0.0f) { q[0] = 1; q[1] = q[2] = q[3] = 0; return; }
        // Anti-parallel: a half turn about any perpendicular axis.
        float px = -a[1], py = a[0], pz = 0.0f;
        if (px * px + py * py < 1e-8f) { px = 0; py = -a[2]; pz = a[1]; }
        const float pn = std::sqrt(px * px + py * py + pz * pz);
        q[0] = 0; q[1] = px / pn; q[2] = py / pn; q[3] = pz / pn;
        return;
    }
    const float half = 0.5f * std::atan2(sina, cosa);
    const float sn = std::sin(half) / sina;
    q[0] = std::cos(half);
    q[1] = ax * sn; q[2] = ay * sn; q[3] = az * sn;
}

// Hamilton product, so the freshly built z->n rotation can be composed in
// front of whatever the splat already had.
void quat_mul(const float a[4], const float b[4], float out[4]) {
    out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    out[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    out[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    out[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

}  // namespace

backend::GroundFreezeParams engine_ground_device_freeze(float band) {
    if (band == 0) return {};
    const auto& g = grid();
    if (!g.loaded || !std::isfinite(band) || band <= 0)
        throw std::runtime_error("ground freeze requires a loaded GND1 grid and a finite positive band");
    auto& device = engine().ground_freeze_grid;
    if (!device.data_ptr()) {
        const size_t n = size_t(g.nx) * g.ny;
        if (n + g.nx + g.ny + 2 > UINT32_MAX)
            throw std::runtime_error("ground freeze grid exceeds Vulkan indexing range");
        // Store the first representable world coordinate of each cell. This
        // preserves the host's double lookup at fp32 cell boundaries.
        std::vector<float> packed;
        packed.reserve(n + g.nx + g.ny + 2);
        auto boundaries = [&](int count, double origin, double step) {
            for (int64_t i = 0; i <= count; ++i) {
                double edge = origin + i * step;
                float f = static_cast<float>(edge);
                packed.push_back(f < edge ? std::nextafter(f, INFINITY) : f);
            }
        };
        boundaries(g.nx, g.x0, g.dx);
        boundaries(g.ny, g.y0, g.dy);
        for (size_t i = 0; i < n; ++i) packed.push_back(g.cell[4*i]);
        DeviceVector<float> uploaded;
        uploaded.resize_dynamic(VramCategory::Other, "ground_freeze_grid", packed.size());
        backend::memcpy_sync(uploaded.data_ptr(), packed.data(), packed.size()*sizeof(float),
                             backend::MemcpyKind::HostToDevice);
        device = uploaded;
    }
    return {reinterpret_cast<uint64_t>(device.data_ptr()), uint32_t(g.nx), uint32_t(g.ny),
            band, float(g.x0), float(g.y0), float(g.dx), float(g.dy)};
}

bool ground_grid_loaded() { return grid().loaded; }

bool ground_grid_load(const std::string& path) {
    engine().ground_freeze_grid = {};
    grid().loaded = false;
    return grid().load(path);
}

GroundFreezeSnapshot engine_ground_freeze_capture(float half_band, int64_t count, bool capture_quats) {
    GroundFreezeSnapshot snapshot;
    if (half_band == 0.0f) return snapshot;
    if (!(half_band > 0.0f) || !std::isfinite(half_band) || !grid().loaded)
        throw std::runtime_error("ground freeze requires a finite positive band and a loaded GND1 grid");
    if (count == 0) return snapshot;
    const auto& world = engine().world;
    // Densification publishes the new live count only after it adds noise.
    if (count < 0 || count > world.means.size() || !world.means.data_ptr() ||
        (capture_quats && (count > world.quats.size() || !world.quats.data_ptr())))
        throw std::runtime_error("ground freeze geometry buffers do not cover the live rows");
    snapshot.count = count;
    snapshot.means.resize(count);
    snapshot.mask.resize(count);
    backend::memcpy_sync(snapshot.means.data(), world.means.data_ptr(), count * sizeof(float3),
                         backend::MemcpyKind::DeviceToHost);
    for (int64_t i = 0; i < count; ++i) {
        const float3 mean = snapshot.means[i];
        float h, normal[3];
        if (grid().at(mean.x, mean.y, h, normal) && std::fabs(mean.z - h) <= half_band) {
            snapshot.mask[i] = 1;
            ++snapshot.frozen;
        }
    }
    if (snapshot.frozen && capture_quats) {
        snapshot.quats.resize(count);
        backend::memcpy_sync(snapshot.quats.data(), world.quats.data_ptr(), count * sizeof(float4),
                             backend::MemcpyKind::DeviceToHost);
    }
    return snapshot;
}

// Bound host scratch and skip whole empty chunks. Fully masked chunks can be
// restored or cleared directly without reading their updated device values.
namespace {
template<class T>
void freeze_rows(const GroundFreezeSnapshot& snapshot, DeviceVector<T> state, const T* original) {
    if (!snapshot.frozen) return;
    const size_t n = snapshot.mask.size();
    if (!state.data_ptr() || state.size() < (int64_t)n)
        throw std::runtime_error("ground freeze requires fp32 buffers covering the live rows");
    constexpr size_t chunk = 65536;
    std::vector<T> scratch;
    for (size_t first = 0; first < n; first += chunk) {
        const size_t size = std::min(n - first, chunk);
        const auto begin = snapshot.mask.begin() + first;
        const auto marked = std::count(begin, begin + size, uint8_t{1});
        if (!marked) continue;
        T* dst = state.data_ptr() + first;
        const size_t bytes = size * sizeof(T);
        if ((size_t)marked == size) {
            if (original) backend::memcpy_sync(dst, original + first, bytes, backend::MemcpyKind::HostToDevice);
            else backend::memset_sync(dst, 0, bytes);
            continue;
        }
        scratch.resize(size);
        backend::memcpy_sync(scratch.data(), dst, bytes, backend::MemcpyKind::DeviceToHost);
        for (size_t j = 0; j < size; ++j)
            if (begin[j]) scratch[j] = original ? original[first + j] : T{};
        backend::memcpy_sync(dst, scratch.data(), bytes, backend::MemcpyKind::HostToDevice);
    }
}
}  // namespace

void engine_ground_freeze_clear_moments(const GroundFreezeSnapshot& snapshot) {
    if (snapshot.count <= 0 || snapshot.mask.size() != (size_t)snapshot.count || !snapshot.frozen)
        return;
    const auto& opt = engine().optim;
    freeze_rows<float3>(snapshot, opt.g1_means, nullptr);
    freeze_rows<float3>(snapshot, opt.g2_means, nullptr);
    freeze_rows<float4>(snapshot, opt.g1_quats, nullptr);
    freeze_rows<float4>(snapshot, opt.g2_quats, nullptr);
}

void engine_ground_freeze_restore(const GroundFreezeSnapshot& snapshot) {
    if (snapshot.count <= 0 || !snapshot.frozen) return;
    if (snapshot.mask.size() != (size_t)snapshot.count ||
        snapshot.means.size() != (size_t)snapshot.count ||
        (!snapshot.quats.empty() && snapshot.quats.size() != (size_t)snapshot.count))
        throw std::runtime_error("ground freeze snapshot dimensions are inconsistent");
    freeze_rows(snapshot, engine().world.means, snapshot.means.data());
    if (!snapshot.quats.empty())
        freeze_rows(snapshot, engine().world.quats, snapshot.quats.data());
}

// One projection pass. `snap` pulls centres onto the mesh surface, `thin`
// clamps the thinnest axis, `align` turns discs to face the surface.
// Returns how many splats were moved.

// One pixel's footprint on the floor, in metres. A disc smaller than this
// covers part of a pixel and the floor reads as transparent: at 0.5 m camera
// height that starts past 4 m. Nearest camera only, so this is a lower bound.
float pixel_footprint(const float3& p, int64_t cam_count) {
    if (cam_count <= 0) return 0.0f;
    const auto& cs = engine().projective_centers_host;
    if (cs.empty()) return 0.0f;
    float best = 1e30f;
    int64_t bi = 0;
    const int64_t m = (int64_t)cs.size();
    for (int64_t k = 0; k < m; ++k) {
        const float dx = p.x - cs[k].x, dy = p.y - cs[k].y, dz = p.z - cs[k].z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best) { best = d2; bi = k; }
    }
    const float dist = std::sqrt(best);
    const float height = p.z - cs[bi].z;
    if (height <= 0.0f || height > 4.0f) return 0.0f;   // below the camera only
    const float fx = 800.0f;                             // this dataset's focal, in pixels
    return dist * dist / (fx * height);
}

int64_t engine_ground_project(int64_t num_splats,
                              float snap_radius,
                              float thin_max,
                              bool align,
                              float fade,
                              float opacity_min,
                              float scale_min,
                              float grow_mult,
                              float thin_protect_opacity,
                              float thin_protect_band,
                              bool  lock_thin) {
    if (!grid().loaded || num_splats <= 0) return 0;

    auto* means = engine().world.means.data_ptr();
    auto* quats = engine().world.quats.data_ptr();
    auto* scales = engine().world.scales.data_ptr();
    auto* opac = engine().world.opacities.data_ptr();
    if (!means || !quats || !scales || !opac) return 0;
    const int64_t n = std::min(num_splats, engine().cur_num_splats);
    if (n <= 0) return 0;

    const size_t nn = size_t(n);
    std::vector<float3> hm(nn);
    std::vector<float4> hq(nn);
    std::vector<float3> hs(nn);
    std::vector<float> ho(nn);
    backend::memcpy_sync(hm.data(), means, nn * sizeof(float3),
                         backend::MemcpyKind::DeviceToHost);
    backend::memcpy_sync(hq.data(), quats, nn * sizeof(float4),
                         backend::MemcpyKind::DeviceToHost);
    backend::memcpy_sync(hs.data(), scales, nn * sizeof(float3),
                         backend::MemcpyKind::DeviceToHost);
    backend::memcpy_sync(ho.data(), opac, nn * sizeof(float),
                         backend::MemcpyKind::DeviceToHost);

    const GroundGrid& g = grid();
    const int64_t cam_n = (int64_t)engine().projective_centers_host.size();
    int64_t touched = 0;
    for (int64_t i = 0; i < n; ++i) {
        float h = 0.0f, nrm[3] = {0, 0, 1};
        const bool covered = g.at(hm[i].x, hm[i].y, h, nrm);

        // Fork tines float above the floor, so the snap radius misses them and
        // opacity_reg fades them until they read as floor. Lift them back.
        if (thin_protect_opacity > 0.0f && covered) {
            const float above = hm[i].z - h;
            if (above > snap_radius && above < thin_protect_band &&
                occ_grid_loaded() &&
                !occ_grid_deep_empty(hm[i].x, hm[i].y, hm[i].z, 0.0f)) {
                const float cl = std::min(thin_protect_opacity, 0.995f);
                const float want = std::log(cl / (1.0f - cl));
                if (ho[i] < want) ho[i] = want;
            }
        }

        if (!covered) continue;

        const float dz = h - hm[i].z;
        if (std::fabs(dz) > snap_radius) continue;

        // Move the centre onto the surface. A `fade` below 1 leaves part of
        // the offset in place so a single pass cannot drag a mis-seeded splat
        // through the floor it belongs above.
        const float moved = dz * fade;
        if (std::fabs(moved) > 1e-7f) {
            hm[i].z += moved;
            ++touched;
        }
        // Clamp means "do not grow past"; lock means "hold this value". On
        // boxes2 a clamped disc crept 4 mm to 6 mm while its centre stayed
        // pinned, which is a ball, not a disc.
        if (thin_max > 0.0f) {
            const float* s = &hs[i].x;
            int thin = 0;
            if (s[1] < s[thin]) thin = 1;
            if (s[2] < s[thin]) thin = 2;
            const float want = std::log(thin_max);
            const bool set_it = lock_thin || s[thin] > want;
            if (set_it) {
                if (thin == 0) hs[i].x = want;
                else if (thin == 1) hs[i].y = want;
                else hs[i].z = want;
            }
        }
        // Loss and shape regularisers both prefer a floor disc smaller and
        // fainter than its surface: at 0.5 m one pixel spans 67 mm of floor at
        // 5 m, so a shrunken disc stops covering pixels. Lift it back.
        if (opacity_min > 0.0f || scale_min > 0.0f) {
            const float* s = &hs[i].x;
            int thin = 0;
            if (s[1] < s[thin]) thin = 1;
            if (s[2] < s[thin]) thin = 2;
            // Stored opacities are logits, so the floor is compared there.
            if (opacity_min > 0.0f) {
                const float clamp = std::min(opacity_min, 0.995f);
                const float want_logit = std::log(clamp / (1.0f - clamp));
                if (ho[i] < want_logit) ho[i] = want_logit;
            }
            if (scale_min > 0.0f) {
                const float want = std::log(scale_min);
                for (int a = 0; a < 3; ++a) {
                    if (a == thin) continue;
                    if (s[a] < want) {
                        if (a == 0) hs[i].x = want;
                        else if (a == 1) hs[i].y = want;
                        else hs[i].z = want;
                    }
                }
            }
            if (grow_mult > 0.0f) {
                const float fp = pixel_footprint(hm[i], cam_n);
                if (fp > 0.0f) {
                    const float want = std::log(0.5f * grow_mult * fp);
                    const float* s2 = &hs[i].x;
                    int th2 = 0;
                    if (s2[1] < s2[th2]) th2 = 1;
                    if (s2[2] < s2[th2]) th2 = 2;
                    for (int a = 0; a < 3; ++a) {
                        if (a == th2) continue;
                        if (s2[a] < want) {
                            if (a == 0) hs[i].x = want;
                            else if (a == 1) hs[i].y = want;
                            else hs[i].z = want;
                        }
                    }
                }
            }
        }
        if (align) {
            const float q0[4] = {hq[i].x, hq[i].y, hq[i].z, hq[i].w};
            float R[9];
            quat_to_mat(q0, R);
            int thin = 0;
            if (hs[i].y < (&hs[i].x)[thin]) thin = 1;
            if (hs[i].z < (&hs[i].x)[thin]) thin = 2;
            const float d[3] = {R[0 + thin], R[3 + thin], R[6 + thin]};
            float q_rot[4];
            quat_dir_to_dir(d, nrm, q_rot);
            // A `fade` below 1 turns by part of the angle, not part of the
            // quaternion: the result stays unit length for every fade.
            if (fade < 0.999f) {
                const float half_full = std::acos(std::min(1.0f, std::fabs(q_rot[0])));
                const float sgn = q_rot[0] < 0 ? -1.0f : 1.0f;
                const float half = half_full * fade;
                const float an = std::sqrt(q_rot[1] * q_rot[1] +
                                           q_rot[2] * q_rot[2] + q_rot[3] * q_rot[3]);
                const float sn = std::sin(half);
                q_rot[0] = std::cos(half);
                if (an > 1e-6f) {
                    q_rot[1] = sgn * sn * q_rot[1] / an;
                    q_rot[2] = sgn * sn * q_rot[2] / an;
                    q_rot[3] = sgn * sn * q_rot[3] / an;
                } else {
                    q_rot[1] = q_rot[2] = q_rot[3] = 0.0f;
                }
                q_rot[0] = std::fabs(q_rot[0]);
            }
            float q_out[4];
            quat_mul(q_rot, q0, q_out);
            const float qn = std::sqrt(q_out[0] * q_out[0] + q_out[1] * q_out[1] +
                                       q_out[2] * q_out[2] + q_out[3] * q_out[3]);
            if (qn > 1e-9f) {
                hq[i].x = q_out[0] / qn;
                hq[i].y = q_out[1] / qn;
                hq[i].z = q_out[2] / qn;
                hq[i].w = q_out[3] / qn;
            }
        }
    }

    if (touched == 0) return 0;
    backend::memcpy_sync(means, hm.data(), nn * sizeof(float3),
                         backend::MemcpyKind::HostToDevice);
    backend::memcpy_sync(quats, hq.data(), nn * sizeof(float4),
                         backend::MemcpyKind::HostToDevice);
    backend::memcpy_sync(scales, hs.data(), nn * sizeof(float3),
                         backend::MemcpyKind::HostToDevice);
    backend::memcpy_sync(opac, ho.data(), nn * sizeof(float),
                         backend::MemcpyKind::HostToDevice);
    return touched;
}

