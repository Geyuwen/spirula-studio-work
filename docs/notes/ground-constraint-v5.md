# v5 baseline: mesh-snapped seeds and a tight freeze band

This is the recipe the ground constraint ships with. `tools/make_seed_splat.py`
writes the seeds, the four `--ground-*` flags below configure the training-time
side, and the numbers are measured on the four skyland blocks.

## Seeds

LiDAR returns near the floor are snapped onto the ground mesh before they are
written, and every mesh cell also contributes a seed of its own. Without the
snap the raw cloud's ~25 mm scanner noise became the seed height, and a seed
that starts 25 mm up splits into children 25 mm up forever. Without the mesh
fill the floor under a pallet has no seed at all, because LiDAR never saw it.

| block | seeds before | after | within 2 mm | 2-30 mm haze | footprint |
|---|---|---|---|---|---|
| testcenterF2 | 605,498 | 797,337 | 3.3% -> 45.4% | 11.4% -> 0.0% | 49.6% -> 62.0% |
| exhibition 0904 | 195,425 | 242,420 | - -> 45.8% | - -> 0.0% | - -> 75.7% |
| exhibition 0122 | 335,880 | 387,560 | 1.7% -> 39.4% | 4.7% -> 0.0% | - -> 74.5% |

## Training flags

    --ground-mesh          raw ground submesh, rasterised at 0.02 m
    --ground-snap-radius   0.03   metres
    --ground-freeze-band   0.03   metres, the same value
    --ground-opacity-min   0.5
    --ground-project-every 1 --ground-project-start-iter 200 --ground-project-stop-iter 8000
    --ground-align 1 --ground-lock-thin 1 --ground-thin-max 0.012

Band and snap radius are equal on purpose. A wider band used to freeze the
2-6 cm layer the 2 cm snap radius could not pull down, which parked tens of
thousands of splats in mid-air and read as haze at the grazing angles these
blocks are shot from. A narrower band would let the floor drift.

## Measured (8000 steps, high tier)

| block | PSNR | SSIM | footprint | floor splats | alpha @6 deg |
|---|---|---|---|---|---|
| testcenterF2 | 23.7488 | 0.86605 | 56.6% -> 64.0% | 682,720 -> 1,260,156 | 0.176 -> 0.261 |
| exhibition 0904 | 25.0862 | 0.85630 | 45.3% -> 61.7% | 173,645 -> 311,435 | 0.217 -> 0.256 |
| exhibition 0122 | 24.4504 | 0.87510 | 65.7% -> 71.5% | 546,645 -> 1,128,206 | 0.201 -> 0.317 |

Floor height stays pinned: MAD 0.00 mm and tilt 0.0 degrees on all three.
