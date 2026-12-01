# Quality from the frame count

`--camera-budget auto` (the default) picks the `--quality` tier from how many
frames one camera holds, instead of asking a person to judge a detail level for
every dataset in a queue. `src/config/BudgetTier.h` implements it.

## The mapping

| frames on the busiest camera | tier | `cap_max` | `num_iterations` |
| --- | --- | --- | --- |
| below 500 | `low` | 200000 | 15000 |
| 500 to 999 | `medium` | 1000000 | 30000 |
| 1000 to 2500 | `high` | 3000000 | 50000 |
| above 2500 | `ultra` | 10000000 | 80000 |

The budgets are the stock tiers' own (`quality_budget()` in
`src/config/TrainConfig.h`); this only renames the axis that selects one. A
`--quality` given by hand wins, and a resumed run keeps the tier its checkpoint
was trained under.

## Counting the frames

`<cameras dir>/manifest.txt`, when the capture tool wrote one, is the
authority: it counts what was recorded, including frames a partial
reconstruction dropped. Its lines are `camera<TAB>timestamp<TAB>file`, so the
first column tallies directly.

Without a manifest the parsed COLMAP camera records are counted instead
(`ParsedDataset::camera_ids`), and a format that records no camera
(nerfstudio, Metashape) counts every image against one camera -- which is what
a dataset of distinct frames is.

## Why the budget and the run length move together

A budget only pays off if the run is long enough to refine what it grows, and a
run only pays off if the budget lets it grow. On the block-map capture (1355
frames per camera, 316556 seed points) `medium`'s 1M budget was reached at step
3001 of 30000 and held flat afterwards: 27000 steps spent refining a model that
had already hit its ceiling. PSNR kept climbing on the schedule below, which is
why the pairing matters more than either number alone.
