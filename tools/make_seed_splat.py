#!/usr/bin/env python3
"""Turn a LiDAR cloud into the splat PLY that --init-ply seeds training with.

The long form, including the height bands and the log-domain footgun, is
docs/notes/ground-constraint-seeds.md.

Seeding with an axis-aligned ball per point leaves the floor looking like haze:
spirula starts every splat with a random orientation, so a flat surface gets
discs lying at random angles and no amount of projection teaches them to lie
down. This writes discs instead -- the thin axis along the measured normal and
the two in-plane axes wide enough to cover the surface.

Three height bands get different voxel sizes because a 10 cm grid merges a
fork tine into the floor it floats over: floor keeps 0.10 (it is flat, nothing
to lose), structure within 2 m keeps 0.04 so thin parts survive, roof and
distance keep 0.10.

    make_seed_splat.py cloud.pcd ground.grid out.ply
"""
import argparse
import struct
import sys

import numpy as np

# 62 float properties per splat, in this order. scale_* and opacity are
# log-domain: a raw 0.02 in scale_0 loads as exp(0.02), a 1.02 m splat that
# swallows the room. The writer re-checks the round trip below.
SPLAT_PROPS = (
    ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    + [f"f_rest_{i}" for i in range(45)]
    + ["opacity", "scale_0", "scale_1", "scale_2",
       "rot_0", "rot_1", "rot_2", "rot_3"]
)
SH_DEGREE_3_REST = 45


def read_pcd(path):
    with open(path, "rb") as fh:
        fields = []
        counts = []
        n = 0
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            key = line.split()[0]
            if key == "FIELDS":
                fields = line.split()[1:]
            elif key == "COUNT":
                counts = [int(v) for v in line.split()[1:]]
            elif key == "POINTS":
                n = int(line.split()[1])
            elif key == "DATA":
                break
        if not counts:
            counts = [1] * len(fields)
        dt = np.dtype([(f, "<f4", c) for f, c in zip(fields, counts)])
        raw = fh.read(n * dt.itemsize)
    a = np.frombuffer(raw, dtype=dt, count=n)
    # np.frombuffer leaves a (N, 1) sub-array on every field even when COUNT is
    # 1, which broadcasts the wrong way later; ravel each one.
    g = lambda k: np.asarray(a[k]).ravel().astype(np.float64)
    xyz = np.stack([g("x"), g("y"), g("z")], 1)
    nrm = np.stack([g("normal_x"), g("normal_y"), g("normal_z")], 1)
    return xyz, nrm


def read_grid(path):
    with open(path, "rb") as fh:
        if fh.read(4) != b"GND1":
            raise SystemExit(f"{path}: not a GND1 grid")
        nx, ny, x0, y0, dx, dy = struct.unpack("<iiffff", fh.read(24))
        rec = np.dtype([("h", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
        g = np.frombuffer(fh.read(nx * ny * rec.itemsize), dtype=rec, count=nx * ny)
    return nx, ny, x0, y0, dx, dy, g.reshape(nx, ny)


def lookup_height(grid, xyz):
    nx, ny, x0, y0, dx, dy, cells = grid
    i = np.floor((xyz[:, 0] - x0) / dx).astype(np.int64)
    j = np.floor((xyz[:, 1] - y0) / dy).astype(np.int64)
    inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    i = np.clip(i, 0, nx - 1)
    j = np.clip(j, 0, ny - 1)
    h = cells["h"][i, j]
    covered = inside & np.isfinite(h)
    return covered, np.where(covered, h, 0.0)


def sample_floor(grid, spacing):
    """One seed per `spacing` cell, on the surface, for every covered cell.

    LiDAR only returns what the scanner saw, and the floor under a pallet or a
    machine is shadowed, so the cloud alone leaves holes the projection then has
    nothing to pull shut. The mesh already knows that surface.
    """
    nx, ny, x0, y0, dx, dy, cells = grid
    h = cells["h"]
    ii, jj = np.nonzero(np.isfinite(h))
    x = x0 + (ii + 0.5) * dx
    y = y0 + (jj + 0.5) * dy
    nrm = np.stack([cells["nx"][ii, jj], cells["ny"][ii, jj], cells["nz"][ii, jj]], 1)
    key = np.floor(np.stack([x, y], 1) / spacing).astype(np.int64)
    _, uniq = np.unique(key, axis=0, return_index=True)
    pick = np.sort(uniq)
    return np.stack([x[pick], y[pick], h[ii, jj][pick]], 1), nrm[pick]


def quat_from_z(normals):
    """Rotation taking local +z to the given normal, as (w, x, y, z)."""
    w = 1.0 + np.clip(normals[:, 2], -1.0, 1.0)
    axis = np.stack([normals[:, 1], -normals[:, 0], np.zeros(len(normals))], 1)
    s = np.linalg.norm(axis, axis=1)
    q = np.zeros((len(normals), 4))
    ok = s > 1e-6
    q[ok, 0] = w[ok]
    q[ok, 1:] = axis[ok] / s[ok, None]
    q[~ok] = [0.0, 1.0, 0.0, 0.0]
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cloud", help="dufomap_output.pcd from the block")
    ap.add_argument("grid", help="ground.grid written by make_ground_grid.py")
    ap.add_argument("out", help="splat PLY to pass as --init-ply")
    ap.add_argument("--inplane-scale", type=float, default=0.5,
                    help="in-plane radius as a fraction of the voxel (default 0.5)")
    ap.add_argument("--thin-scale", type=float, default=0.004,
                    help="disc thickness in metres (default 0.004)")
    ap.add_argument("--opacity", type=float, default=0.85,
                    help="starting opacity (default 0.85)")
    ap.add_argument("--floor-band", type=float, default=0.03,
                    help="half-width of the flat floor band in metres (default 0.03)")
    ap.add_argument("--near-band", type=float, default=2.0,
                    help="height below which structure keeps the dense voxel (default 2.0)")
    ap.add_argument("--floor-spacing", type=float, default=0.05,
                    help="cell size for mesh-sampled floor seeds (default 0.05)")
    ap.add_argument("--no-floor-fill", action="store_true",
                    help="keep only LiDAR seeds, do not sample the mesh")
    args = ap.parse_args()

    xyz, nrm = read_pcd(args.cloud)
    print(f"cloud {len(xyz):,} points  z[{xyz[:, 2].min():.2f},{xyz[:, 2].max():.2f}]")

    nn = np.linalg.norm(nrm, axis=1)
    good = nn > 1e-6
    nrm[good] = nrm[good] / nn[good][:, None]
    nrm[~good] = [0.0, 0.0, 1.0]
    # Flip upward-facing normals only: a floor's underside normal must not
    # become the disc's +z or the disc flips under the surface.
    flip = nrm[:, 2] < 0.0
    nrm[flip] *= -1.0

    grid = read_grid(args.grid)
    covered, h = lookup_height(grid, xyz)
    # The floor band snaps to the mesh surface: a LiDAR return 25 mm above the
    # floor is scanner noise, not a shelf, and leaving it there freezes a haze
    # layer that the projection is then told not to move.
    snap = covered & (np.abs(xyz[:, 2] - h) < args.floor_band)
    xyz[snap, 2] = h[snap]
    dz = xyz[:, 2] - h

    voxel = np.full(len(xyz), 0.10)
    near = covered & (dz >= 0.02) & (dz < args.near_band)
    voxel[near] = 0.04
    thin = covered & (dz >= 0.02) & (dz < 0.45) & (np.abs(nrm[:, 2]) > 0.5) & (nrm[:, 2] > 0.0)
    voxel[thin] = 0.02
    floor = covered & (np.abs(dz) < 0.02)
    voxel[floor] = 0.10

    sel = np.where(good & (xyz[:, 2] > -0.6) & (xyz[:, 2] < 7.0))[0]
    key = np.floor(xyz[sel] / voxel[sel, None]).astype(np.int64)
    _, uniq = np.unique(key, axis=0, return_index=True)
    pick = sel[np.sort(uniq)]

    xyz_p = xyz[pick]
    nrm_p = nrm[pick]
    inplane = voxel[pick] * args.inplane_scale
    # The floor under a pallet is shadowed in the cloud; sample the mesh so the
    # projection has a disc to pin there instead of open air.
    if not args.no_floor_fill:
        fx, fn = sample_floor(grid, args.floor_spacing)
        xyz_p = np.concatenate([xyz_p, fx], 0)
        nrm_p = np.concatenate([nrm_p, fn], 0)
        inplane = np.concatenate([inplane, np.full(len(fx), args.floor_spacing
                                                   * args.inplane_scale)], 0)
        filled = len(fx)
    else:
        filled = 0
    # log() is mandatory: see SPLAT_PROPS above.
    scale = np.log(np.stack([inplane, inplane, np.full(len(inplane), args.thin_scale)], 1))
    alpha = min(max(args.opacity, 1e-3), 1.0 - 1e-3)
    logit = np.log(alpha / (1.0 - alpha))
    q = quat_from_z(nrm_p)

    out = np.zeros(len(inplane), dtype=np.dtype([(p, "<f4") for p in SPLAT_PROPS]))
    out["x"], out["y"], out["z"] = xyz_p[:, 0], xyz_p[:, 1], xyz_p[:, 2]
    out["nx"], out["ny"], out["nz"] = nrm_p[:, 0], nrm_p[:, 1], nrm_p[:, 2]
    out["opacity"] = logit
    for k, c in enumerate(["scale_0", "scale_1", "scale_2"]):
        out[c] = scale[:, k]
    for k, c in enumerate(["rot_0", "rot_1", "rot_2", "rot_3"]):
        out[c] = q[:, k]

    # Self-check the round trip before writing: a metre value left in a log
    # field loads as exp(metres), which is how a 0.02 disc became a 1.02 m ball.
    back = np.exp(np.stack([out["scale_0"], out["scale_1"], out["scale_2"]], 1))
    want = np.stack([inplane, inplane, np.full(len(inplane), args.thin_scale)], 1)
    if not np.allclose(back, want, rtol=1e-5, atol=1e-7):
        raise SystemExit("scale is not log-encoded; exp() round trip failed")
    if not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5):
        raise SystemExit("seed quaternions are not unit length")

    header = [f"ply", "format binary_little_endian 1.0", f"element vertex {len(inplane)}"]
    header += [f"property float {p}" for p in SPLAT_PROPS] + ["end_header"]
    with open(args.out, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode())
        fh.write(out.tobytes())

    print(f"seed {len(inplane):,} splats")
    print(f"  lidar {len(pick):,} (floor {int(floor[pick].sum()):,} "
          f"near {int(near[pick].sum()):,} thin {int(thin[pick].sum()):,})  "
          f"mesh-filled {filled:,}")
    print(f"  in-plane p50 {np.median(inplane) * 1000:.1f} mm  "
          f"thin {args.thin_scale * 1000:.1f} mm  opacity {alpha:.2f}")
    print(f"  x[{xyz_p[:, 0].min():.1f},{xyz_p[:, 0].max():.1f}] "
          f"y[{xyz_p[:, 1].min():.1f},{xyz_p[:, 1].max():.1f}]")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
