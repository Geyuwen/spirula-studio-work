# Seeding ground-constrained training

`tools/make_seed_splat.py` writes the splat PLY that `--init-ply` takes. Two
things about it are worth knowing before changing it.

**`scale_*` and `opacity` are log-domain.** The reader applies `exp()` to every
scale and a sigmoid to opacity, so writing a raw `0.02` metre radius stores
`exp(0.02) = 1.02 m` instead. A room seeded that way fills with metre-wide
blobs and the loss never recovers — on the 0122 hall that showed up as
`num_dead` climbing past half a million inside 1600 steps while PSNR sat at 14.
The tool re-checks the `exp()` round trip before it writes and refuses to
produce a file that fails it.

**The three height bands exist because one voxel size cannot serve them.** A
10 cm grid merges a fork tine into the floor it floats 15 cm above, so the
tines never get their own seed and the floor absorbs them. The bands are:

| band | height above the gridded floor | voxel | in-plane radius |
|---|---|---|---|
| floor | \|dz\| < 0.03 m | 0.10 m | 50 mm |
| structure | 0.03 ≤ dz < 2.0 m | 0.04 m | 20 mm |
| roof and beyond | dz ≥ 2.0 m | 0.10 m | 50 mm |

Thin horizontal panels (`0.03 ≤ dz < 0.45`, `nz > 0.5`) drop to a 0.02 m voxel
so a pallet deck or fork tine keeps its own seeds instead of being rounded into
the floor.

Every disc is written with its thin axis along the measured normal. Seeding
with axis-aligned balls leaves each splat with a random orientation, and no
amount of projection teaches a floor to lie flat: on boxes2 the discs sat at a
median 29.8° to vertical after 15000 steps, against brush's 1.5°.

## Regenerating the seeds for a block

```sh
python3 tools/make_seed_splat.py \
  <block>/out/dufomap_output.pcd \
  <dataset>/ground.grid \
  <dataset>/seed_splat_layer.ply
```

The grid must come from the *same* reconstruction as the poses you will train
with. A grid rasterised from one pose set and a `sparse/` from another puts the
floor on a plane tilted by the difference — 5.5° between boxes2's two pose
sets, which reads as "the floor is sloped" in the viewer and cannot be fixed
by projection.
