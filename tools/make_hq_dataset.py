#!/usr/bin/env python3
"""Build an HQ (fisheye-native) dataset from a v66 pose run.

v66 算的位姿是在去畸变口径上解的，但 compute_undistort_map 传的是 R=eye(3)，
去畸变不改光心和朝向，所以同一份 (R,t) 在鱼眼坐标系里同样成立 —— 字节照抄，
只把 cameras.txt 换成 OPENCV_FISHEYE 和 2912 的内参。

用法：
  make_hq_dataset.py --pose-run <out_pose_dir> --fisheye <out/cameras> --out <dir>
"""
import argparse, json, os, shutil
from pathlib import Path

CAM_IDS = {"left": 1, "right": 2}

def read_calibration(path):
    cal = json.load(open(path))
    out = {}
    for c in cal["cameras"]:
        i, d = c["intrinsic"], c["distortion"]["params"]
        out[c["name"]] = (i["fl_x"], i["fl_y"], i["cx"], i["cy"],
                          d["k1"], d["k2"], d["k3"], d["k4"])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-run", required=True,
                    help="v66 的 out_pose_dir（含 sparse_gs/0）")
    ap.add_argument("--fisheye", required=True,
                    help="鱼眼原图目录（含 left/ 和 right/）")
    ap.add_argument("--calibration", required=True, help="calibration.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=2912)
    ap.add_argument("--height", type=int, default=2912)
    a = ap.parse_args()

    pose = Path(a.pose_run) / "sparse_gs" / "0"
    if not (pose / "images.txt").is_file():
        raise SystemExit(f"no images.txt under {pose}")
    out = Path(a.out)
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    cal = read_calibration(a.calibration)

    # cameras.txt：pin hole -> OPENCV_FISHEYE
    lines = ["# Camera list with one line of data per camera:",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
             "# Number of cameras: 2"]
    for side, cid in CAM_IDS.items():
        if side not in cal:
            raise SystemExit(f"calibration has no '{side}' camera")
        fx, fy, cx, cy, k1, k2, k3, k4 = cal[side]
        lines.append(f"{cid} OPENCV_FISHEYE {a.width} {a.height} "
                     f"{fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f} "
                     f"{k1:.12f} {k2:.12f} {k3:.12f} {k4:.12f}")
    (out / "sparse" / "0" / "cameras.txt").write_text("\n".join(lines) + "\n")

    # images.txt / points3D.txt：原样。points3D 必须是 .txt，spirula 不读 .ply。
    shutil.copy2(pose / "images.txt", out / "sparse" / "0" / "images.txt")
    p3d = pose / "points3D.txt"
    if p3d.is_file():
        shutil.copy2(p3d, out / "sparse" / "0" / "points3D.txt")
    else:
        print(f"WARNING: {p3d} missing; spirula will have no seed points")

    # images/<side>/<name> -> 鱼眼原图
    for side in CAM_IDS:
        src, dst = Path(a.fisheye) / side, out / "images" / side
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.jpg"):
            link = dst / f.name
            if not link.exists():
                os.symlink(f.resolve(), link)
    print(f"HQ dataset written to {out}")

if __name__ == "__main__":
    main()
