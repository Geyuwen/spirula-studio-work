#!/usr/bin/env python3
"""Turn brush's Open3D occupancy VoxelGrid PLY into the OCC1 bitmap the
trainer reads.

The PLY stores integer lattice indices, not world coordinates: `origin` and
`voxel_size` are elements of their own, then one vertex per occupied cell.
The OCC1 file is a dense byte bitmap over the same lattice, so a lookup is
one index instead of a search.

    make_occ_grid.py occupancy_voxel010.ply out.occ
"""
import argparse
import struct
import sys

import numpy as np


def read_voxel_ply(path):
    with open(path, "rb") as fh:
        elements = []          # (name, count, [(prop, dtype)])
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line == "end_header":
                break
            if line.startswith("element "):
                _, name, count = line.split()
                elements.append([name, int(count), []])
            elif line.startswith("property "):
                parts = line.split()
                if parts[1] == "list":
                    raise SystemExit(f"{path}: list property in {elements[-1][0]}")
                elements[-1][2].append((parts[2], parts[1]))
        types = {"double": "<f8", "float": "<f4", "uchar": "u1", "int": "<i4"}
        out = {}
        for name, count, props in elements:
            dt = np.dtype([(p, types[t]) for p, t in props])
            raw = fh.read(dt.itemsize * count)
            out[name] = np.frombuffer(raw, dtype=dt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("out")
    args = ap.parse_args()

    d = read_voxel_ply(args.ply)
    origin = np.array([d["origin"]["x"][0], d["origin"]["y"][0],
                       d["origin"]["z"][0]], dtype=np.float32)
    voxel = float(d["voxel_size"]["val"][0])
    idx = np.stack([d["vertex"]["x"], d["vertex"]["y"], d["vertex"]["z"]], 1)
    idx = np.round(idx).astype(np.int64)
    if idx.min() < 0:
        raise SystemExit(f"{args.ply}: negative lattice index {idx.min()}")

    dims = idx.max(0) + 1
    bitmap = np.zeros(int(dims[0]) * int(dims[1]) * int(dims[2]), dtype=np.uint8)
    flat = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    bitmap[flat] = 1

    with open(args.out, "wb") as fh:
        fh.write(b"OCC1")
        # Same field order as EngineOcc.cpp's reader.
        fh.write(struct.pack("<iii", int(dims[0]), int(dims[1]), int(dims[2])))
        fh.write(struct.pack("<ffff", origin[0], origin[1], origin[2], voxel))
        fh.write(bitmap.tobytes())

    occ = int(bitmap.sum())
    print(f"lattice {dims[0]}x{dims[1]}x{dims[2]} @ {voxel} m  "
          f"occupied {occ} / {bitmap.size} ({100.0 * occ / bitmap.size:.2f}%)")
    print(f"origin {origin[0]:.3f} {origin[1]:.3f} {origin[2]:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
