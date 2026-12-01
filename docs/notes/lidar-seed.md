# Fusing a laser scan into the seed cloud

A `.pcd` scan is offered as `lidar_seed` on the dataset screen. Where the
reconstruction's own points are sparse, the scan is dense: the floor in
particular comes out of COLMAP as a scatter of points too far apart to give
the floor gaussians a thin sheet to start from, and no amount of training
recovers a surface that has nothing to grow from.

`data/LidarSeed.h` reads the scan, thins it to a grid and merges the parts of
it that the reconstruction is missing. `data/parsers/DatasetCommon.cpp` calls
it while the dataset is prepared, so everything downstream — the trainer, the
dense run, `spirula train` — sees one more seed cloud and no new option.

## What is merged

Three filters, in this order, all on the scan's points:

1. **Floor band** (`floor_band`, default 0.15 m). A point within this band of
   the fitted floor plane counts as floor; only floor points go on. Tree
   crowns and facades reach the images anyway, and a facade pasted on twice —
   once as reconstruction, once as scan — is a floater. The floor is the one
   surface the reconstruction reliably fails to cover.
2. **Dedupe** (`dedupe`, default 0.05 m). A scan point this close to a
   reconstruction point is dropped: the reconstruction has it, and its colour
   comes from a real observation rather than from the scan's calibration.
3. **Reach** (`reach`, default 3.0 m). Scan points further than this from the
   reconstruction's footprint are dropped. A capture here shipped a 108 m
   scan around a 52 m block map; the extra points stretched
   `train_frame_scale` to 0.06, which the trainer then spent the run undoing.

What survives is thinned to a grid of `lidar_seed_voxel` (default 0.05 m)
before merging. Without that, a mobile scan's several hundred points per
square metre become a wall of gaussians where one layer would do; 0.05 m keeps
the floor continuous at the scale a person walks past it.

## Cost

The scan is read once and the grid is a hash of the surviving points, so the
cost is linear in the scan and paid once per dataset preparation. A 108 m
capture's scan is read and fused in a few seconds; the grid is what keeps the
seed cloud from growing by the scan's full size, which on that capture would
have been more points than the reconstruction had.

## When it is not used

A dataset with no `lidar_seed` is unchanged. A scan whose format carries no
`xyz` — or a missing file — throws while the dataset is read, which is the
right time: the run has not started and the seed cloud it would have used is
the one the user asked to fix.

For the alignment of a reconstruction against a full scan (poses, depth and
normal maps from the scan rather than from monocular geometry), see
`docs/notes/lidar-alignment.md`; that is a different path, and the two are
independent.
