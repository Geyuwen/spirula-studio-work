#!/usr/bin/env python3
"""Fill the gaps a semantic ground mesh leaves with horizontal LiDAR returns.

The mesh only carries faces the segmenter called "ground"; a corridor mesh
covers the corridor and leaves the rest of the floor unconstrained, which the
trainer then fills freely. Horizontal scan returns sit on that same floor, so
they can supply the height where the mesh has none. Mesh cells always win:
the mesh is a surface, the scan is a point sample.

    merge_lidar_ground.py ground.grid scan.pcd out.grid [--band 0.2] [--res 0.02]
"""
import argparse
import struct
import sys

import numpy as np


def read_grid(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GND1":
            raise SystemExit(f"{path}: not a GND1 grid")
        nx, ny = struct.unpack("<ii", f.read(8))
        x0, y0, dx, dy = struct.unpack("<ffff", f.read(16))
        a = np.frombuffer(f.read(), dtype=np.dtype([("h", "<f4"), ("n", "<f4", 3)]),
                          count=nx * ny)
    return a["h"].reshape(nx, ny), a["n"].reshape(nx, ny, 3), (nx, ny, x0, y0, dx, dy)


def read_pcd(path):
    fh = open(path, "rb")
    hdr = {}
    while True:
        line = fh.readline().decode("ascii", "ignore").strip()
        if not line or line.startswith("#"):
            continue
        k, *v = line.split()
        hdr[k] = v
        if k == "DATA":
            break
    n = int(hdr["POINTS"][0])
    fields, types, counts = hdr["FIELDS"], hdr["TYPE"], list(map(int, hdr["COUNT"]))
    dt = np.dtype([(nm, "<f4" if t == "F" else "<u4" if t == "U" else "<i4", c)
                   for nm, t, c in zip(fields, types, counts)])
    a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt, count=n)
    fh.close()
    return a, n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid")
    ap.add_argument("pcd")
    ap.add_argument("out")
    ap.add_argument("--band", type=float, default=0.20,
                    help="keep horizontal returns within this distance of the mesh floor")
    ap.add_argument("--nz", type=float, default=0.85,
                    help="|normal_z| above which a return counts as horizontal")
    args = ap.parse_args()

    h, n, (nx, ny, x0, y0, dx, dy) = read_grid(args.grid)
    cov = np.isfinite(h)
    a, cnt = read_pcd(args.pcd)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64).reshape(cnt, 3)
    nz = a["normal_z"].astype(np.float64).ravel()
    horiz = np.abs(nz) > args.nz
    P = xyz[horiz]
    print(f"scan {cnt:,} points, horizontal {horiz.sum():,}")

    # The floor level to hold horizontal returns to: the mesh median, which is
    # the surface the training ground projection already trusts.
    floor = float(np.nanmedian(h))
    P = P[np.abs(P[:, 2] - floor) < args.band]
    print(f"  near the mesh floor ({floor:+.3f} m, band {args.band}): {len(P):,}")

    i = np.floor((P[:, 0] - x0) / dx).astype(np.int64)
    j = np.floor((P[:, 1] - y0) / dy).astype(np.int64)
    keep = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    i, j, z = i[keep], j[keep], P[keep, 2]

    # Per-cell median height; a cell with two surfaces (a shelf above the
    # floor) would otherwise average into a plane that exists nowhere.
    order = np.lexsort((z, j, i))
    i, j, z = i[order], j[order], z[order]
    key = i * ny + j
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    counts = np.diff(np.r_[starts, len(key)])
    med = np.add.reduceat(z, starts) / counts
    lo = np.minimum.reduceat(z, starts)
    hi = np.maximum.reduceat(z, starts)
    ok = (hi - lo) < args.band
    si, sj, sh = i[starts][ok], j[starts][ok], med[ok]
    print(f"  scan cells {len(starts):,}, multi-surface dropped {int((~ok).sum()):,}")

    filled = cov.copy()
    filled[si, sj] = True
    new_only = filled & ~cov
    # Mesh wins; the scan only writes where the mesh said nothing.
    hh = np.where(cov, h, np.full_like(h, np.nan))
    hh[si, sj] = np.where(cov[si, sj], hh[si, sj], sh)
    nn = n.copy()
    nn[si, sj] = np.where(cov[si, sj, None], nn[si, sj], np.array([0.0, 0.0, 1.0]))

    miss = np.isnan(hh)
    with open(args.out, "wb") as f:
        f.write(b"GND1")
        f.write(struct.pack("<iiffff", nx, ny, x0, y0, dx, dy))
        cells = np.zeros((nx, ny, 4), dtype=np.float32)
        cells[..., 0] = np.where(miss, np.nan, hh)
        cells[..., 1:] = nn.astype(np.float32)
        f.write(cells.tobytes())
    print(f"mesh cells {int(cov.sum()):,} + scan-only {int(new_only.sum()):,} "
          f"= {int(filled.sum()):,} / {nx * ny:,} ({100 * filled.mean():.1f}%)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
