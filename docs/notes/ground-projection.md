# Ground projection

`--ground-mesh` supplies the floor from outside the photometric loss.
`src/engine/EngineGround.cpp` implements it; `tools/make_ground_grid.py`
produces the file it reads.

## Why the loss cannot do this

A wide indoor scan looks at the floor at a grazing angle: on the DS2 capture
the median camera pitch is 6 degrees and 1898 of 2120 frames are within 11
degrees of horizontal. At that angle a floor disc covers very few pixels, so
the photometric residual barely changes when its centre moves a centimetre up
or down. The optimiser leaves the floor as a 2 cm-thick cloud of discs that
each match the images about equally well, which reads as haze and never
converges no matter how long training runs.

Measured on DS2, 15000 steps, `3dgs` preset: the floor's z MAD is 16.5 mm and
only 14.7% of floor discs have their thin axis within 10 degrees of vertical.
The same scene trained by brush, which projects onto a mesh every step, sits at
1.4 mm and 82%. The gap is the constraint, not the training length.

## What the projection does

A mesh of the floor surface is rasterized to a grid of cells, 2 cm square by
default, each holding the surface height and its unit normal
(`tools/make_ground_grid.py`, format documented in that file). Every
`--ground-project-every` steps, in the trainer's step loop and under the same
lock the step holds, `engine_ground_project` copies the splats to the host,
and for each splat whose centre falls inside a covered cell and within
`--ground-snap-radius` of the surface:

- the centre moves onto the surface, scaled by `--ground-fade`;
- the thinnest of its three log-scales is clamped to `--ground-thin-max`;
- unless `--ground-align 0`, the disc is turned so its thin axis follows the
  cell normal, again scaled by the fade.

Only those attributes are written, and only for the selected splats. The rest
of the scene keeps the shape the photometric loss chose.

## Why host-side, not a kernel

Both alternatives were rejected for concrete reasons:

- A loss term in `src/shaders/` needs a matching backward, and regenerating the
  Vulkan SPIR-V it embeds needs `slangc` 2026.2.1 exactly (`src/shaders/build.bash`).
  A host without that toolchain cannot build the Vulkan backend at all, which is
  the backend this project trains with.
- Reusing the `pca_reg` neighbourhood machinery would have meant computing a
  target normal per splat on the device and threading it through the PCA solve,
  its atomic gradient accumulation and its Vulkan mirror.

Reading the splats back and writing them out again needs neither, and works
unchanged on both backends. It costs one round trip per projection, which is
why the interval is coarse and the default lands the last pass where refining
stops.

## Tuning

`--ground-fade` is the lever worth reaching for first. A full snap (1.0) makes
the floor geometrically flat in one pass, and on a grazing view a flat disc
covers less than a tilted one, so the floor can lose coverage and the render
gets darker there. Lowering the fade converges over several passes and leaves
the loss more room to keep the discs visible.

`--ground-thin-max 0` turns off the thickness clamp and keeps only the
flattening, which is the other useful single-variable experiment.

The projection has no effect unless `--ground-mesh` names a readable grid; the
trainer treats an unreadable path as fatal rather than ignoring it, because a
projection that does nothing looks exactly like one that works.
