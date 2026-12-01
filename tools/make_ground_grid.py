#!/usr/bin/env python3
"""Rasterize a ground mesh into the height/normal grid that --ground-mesh reads.

The grid is a plain binary file the trainer mmaps once:

    char[4]  "GND1"
    int32    nx, ny
    float    x0, y0, dx, dy
    then nx*ny cells of { float h, float nx, float ny, float nz }

h is NaN for a cell the mesh does not cover, which the trainer reads as
"no constraint here". Normals point up (nz > 0) and are unit length.

Coverage is decided by rasterizing the mesh triangles at cell centres and
keeping the highest hit, so an overlapping floor/ceiling pair resolves to the
floor. A cell whose triangles disagree about height by more than --spread is
counted as ambiguous and left out.

  tools/make_ground_grid.py ground.ply ground.grid --res 0.02
"""

import argparse
import struct
import sys

import numpy as np


def read_ply_mesh(path):
    """Vertices (n,3), vertex normals (n,3) and triangles (m,3) of a PLY mesh."""
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise SystemExit(f"{path}: not a PLY")
        fmt = None
        elements = []          # [(name, count, [(prop, type)])]
        while True:
            line = fh.readline()
            if not line:
                raise SystemExit(f"{path}: truncated header")
            tok = line.split()
            if not tok:
                continue
            if tok[0] == b"format":
                fmt = tok[1].decode()
            elif tok[0] == b"element":
                elements.append((tok[1].decode(), int(tok[2]), []))
            elif tok[0] == b"property":
                if elements:
                    if tok[1] == b"list":
                        # property list <count-type> <index-type> <name>
                        elements[-1][2].append((tok[-1].decode(), "list"))
                    else:
                        elements[-1][2].append((tok[-1].decode(), tok[-2].decode()))
            elif tok[0] == b"end_header":
                break
        if fmt != "binary_little_endian":
            raise SystemExit(f"{path}: need binary_little_endian, got {fmt}")

        size_of = {"char": 1, "uchar": 1, "int8": 1, "uint8": 1,
                   "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
                   "int": 4, "uint": 4, "int32": 4, "uint32": 4,
                   "float": 4, "float32": 4, "double": 8, "float64": 8}
        np_of = {"char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
                 "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
                 "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
                 "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}

        verts, norms, tris = None, None, []
        for name, count, props in elements:
            if any(t == "list" for _, t in props):
                # Face element: one count byte, then that many uint indices.
                rows = []
                for _ in range(count):
                    n = fh.read(1)[0]
                    rows.append(np.frombuffer(fh.read(4 * n), dtype="<u4"))
                if rows:
                    tris = [tuple(int(x) for x in r) for r in rows]
                continue
            # Fixed-size element: a structured array decodes mixed widths at once.
            dt = np.dtype([(p, "<" + np_of[t]) for p, t in props])
            raw = fh.read(dt.itemsize * count)
            if len(raw) != dt.itemsize * count:
                raise SystemExit(f"{path}: truncated {name} element")
            arr = np.frombuffer(raw, dtype=dt, count=count)
            if name == "vertex":
                verts = np.stack([arr["x"], arr["y"], arr["z"]],
                                 axis=1).astype(np.float64)
                if "nx" in dt.names:
                    norms = np.stack([arr["nx"], arr["ny"], arr["nz"]],
                                     axis=1).astype(np.float64)
        if verts is None:
            raise SystemExit(f"{path}: no vertex element")
        return verts, norms, tris


def rasterize(verts, norms, tris, res, spread):
    """Height and unit-up normal per cell, NaN where the mesh does not cover."""
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    nx = int(np.ceil((hi[0] - lo[0]) / res)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / res)) + 1
    top = np.full((nx, ny), -np.inf, dtype=np.float64)
    bot = np.full((nx, ny), np.inf, dtype=np.float64)
    wn = np.zeros((nx, ny, 3), dtype=np.float64)
    wsum = np.zeros((nx, ny), dtype=np.float64)

    tri = np.asarray([t for t in tris if len(t) == 3], dtype=np.int64)
    if len(tri) == 0:
        raise SystemExit("mesh has no triangles")
    v0 = verts[tri[:, 0]]

    # Per-triangle bounding box in cell space, then barycentric test per cell.
    p0 = (verts[tri[:, 0]] - lo) / res
    p1 = (verts[tri[:, 1]] - lo) / res
    p2 = (verts[tri[:, 2]] - lo) / res
    nrm = norms if norms is not None else np.zeros((len(verts), 3))
    hit_cells = 0
    for k in range(len(tri)):
        a, b, c = p0[k], p1[k], p2[k]
        i0 = max(0, int(np.floor(min(a[0], b[0], c[0]))))
        i1 = min(nx - 1, int(np.ceil(max(a[0], b[0], c[0]))))
        j0 = max(0, int(np.floor(min(a[1], b[1], c[1]))))
        j1 = min(ny - 1, int(np.ceil(max(a[1], b[1], c[1]))))
        if i1 < i0 or j1 < j0:
            continue
        gi, gj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        px = gi + 0.5
        py = gj + 0.5
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
        l1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        z = (l0 * v0[k, 2] + l1 * verts[tri[k, 1], 2] + l2 * verts[tri[k, 2], 2])[inside]
        ii = gi[inside]
        jj = gj[inside]
        top[ii, jj] = np.maximum(top[ii, jj], z)
        bot[ii, jj] = np.minimum(bot[ii, jj], z)
        # Normal: the triangle's own normal, which is what the splat should
        # align to. Vertex normals get averaged per cell afterwards.
        e1 = verts[tri[k, 1]] - verts[tri[k, 0]]
        e2 = verts[tri[k, 2]] - verts[tri[k, 0]]
        tn = np.cross(e1, e2)
        ln = np.linalg.norm(tn)
        if ln > 0:
            wn[ii, jj] += tn / ln
            wsum[ii, jj] += 1.0
            hit_cells += int(inside.sum())

    covered = np.isfinite(top)
    ambiguous = covered & ((top - bot) > spread)
    # Keep the floor: cells where the mesh has both a floor and a ceiling are
    # resolved by taking the lower surface, which is what top/bot already split.
    h = np.where(covered & ~ambiguous, bot, np.nan)
    n = wn / np.maximum(wsum[..., None], 1e-9)
    if norms is not None:
        # Blend in the vertex normals, which are smoother than per-face ones.
        vn = np.zeros((nx, ny, 3), dtype=np.float64)
        vc = np.zeros((nx, ny), dtype=np.float64)
        vi = np.clip(((verts[:, 0] - lo[0]) / res).astype(int), 0, nx - 1)
        vj = np.clip(((verts[:, 1] - lo[1]) / res).astype(int), 0, ny - 1)
        np.add.at(vn, (vi, vj), nrm)
        np.add.at(vc, (vi, vj), 1.0)
        vn /= np.maximum(vc[..., None], 1e-9)
        mixed = n * 0.5 + vn * 0.5
        use = np.linalg.norm(mixed, axis=2) > 1e-6
        n = np.where(use[..., None], mixed, n)
    ln = np.linalg.norm(n, axis=2)
    good = ln > 1e-6
    n = np.where(good[..., None], n / np.maximum(ln, 1e-9)[..., None], np.array([0.0, 0.0, 1.0]))
    flip = n[..., 2] < 0
    n[flip] *= -1.0
    return h, n, (lo[0], lo[1], res, nx, ny), dict(
        hits=hit_cells, covered=int(covered.sum()), ambiguous=int(ambiguous.sum()),
        cells=nx * ny)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--res", type=float, default=0.02, help="cell size in metres")
    ap.add_argument("--spread", type=float, default=0.25,
                    help="cells whose surfaces differ by more than this are skipped")
    args = ap.parse_args()

    verts, norms, tris = read_ply_mesh(args.mesh)
    print(f"mesh {args.mesh}: {len(verts)} verts {len(tris)} faces")
    h, n, (x0, y0, res, nx, ny), stats = rasterize(verts, norms, tris, args.res, args.spread)
    print(f"grid {nx}x{ny} @ {res} m  covered {stats['covered']} "
          f"ambiguous {stats['ambiguous']} hit {stats['hits']}")
    if stats["covered"] == 0:
        raise SystemExit("nothing covered; check the mesh units")

    miss = np.isnan(h)
    with open(args.out, "wb") as fh:
        fh.write(b"GND1")
        # Header matches EngineGround.cpp's reader: nx, ny, x0, y0, dx, dy.
        # Cells are square here, so dx == dy == res.
        fh.write(struct.pack("<iiffff", nx, ny, x0, y0, res, res))
        cells = np.zeros((nx, ny, 4), dtype=np.float32)
        cells[..., 0] = np.where(miss, np.nan, h)
        cells[..., 1:] = n.astype(np.float32)
        fh.write(cells.tobytes())
    hv = h[~miss]
    print(f"wrote {args.out}: h p1/p50/p99 = "
          f"{np.percentile(hv, 1):.3f}/{np.percentile(hv, 50):.3f}/{np.percentile(hv, 99):.3f} m")
    nz = n[~miss][:, 2]
    print(f"normal nz>0.9 {float((nz > 0.9).mean()) * 100:.1f}%  p50 {float(np.median(nz)):.3f}")


if __name__ == "__main__":
    main()
