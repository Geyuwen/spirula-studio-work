# Mask defaults

Every run masks the same three things, because every capture comes off the same
rig: the lens tube, whoever is working the capture, and the sky. Asking each run
to rediscover that costs a ticked box per dataset and gets it wrong when nobody
ticks it, so they are the defaults (`src/app/MaskDefaults.h`) rather than
options.

## The shell is not a circle

The testcenterF2 capture (`2026-08-31_16-51-11testcenterF2`, 1060 × 2 frames,
2912 square fisheyes) is a rounded square of content, then a chromatic fringe,
then the tube's inner wall, then black. Fitted, `detect_fisheye_border` finds a
circle that keeps 86.2% of the frame — and leaves the fringe in, because the
fringe is brighter than the `--dark 16` threshold all the way out:

| r/H | luma | saturation |
|---|---|---|
| 0.46 | 139 | 24 |
| 0.49 | 98 | 41 |
| 0.52 | 26 | 94 |
| 0.55 | 5 | 109 |

The three corners the user boxed sit at r/H 0.48–0.56, inside that fringe, which
is why a fitted circle cut none of them off (box 1: 0.0% covered, box 3: 0.0%).

Swept over the frame:

| r | keep | fringe cleared | operator cut |
|---|---|---|---|
| 0.534 (fitted) | 86.16% | 0.0% | 0.0% |
| 0.520 | 83.42% | 46.3% | 0.0% |
| 0.500 | 78.54% | 12.7% | 0.0% |
| 0.490 | 75.43% | 98.6% | 16.5% |
| **0.450** | **63.62%** | **100.0%** | **39.9%** |

0.45 is the value chosen, and the cost is explicit: the operator stands against
the lens and spans r/H 0.405-0.494, so 0.45 removes 14.1%, 40.8% and 49.4% of
them in the three measured frames. 0.52 would have kept all of them.

What buys that back is the false positive. The barrel leaves a grey ramp from
r/H 0.45 out to the frame edge (median luma 108 at 0.45-0.47, 65 at 0.48-0.50,
40 at 0.50-0.52, 8 at 0.52-0.54, 1 at 0.55-0.57), and Grounding DINO reads that
ramp as clothing. On one garden frame `--text clothing` alone masked 33.1% of
the picture as a ring around the whole frame -- not a person, the ramp. The shell
is the only thing that removes it:

| r | detection left |
|---|---|
| 0.45 | 0.02% |
| 0.50 | 11.67% |
| 0.52 | 16.54% |
| 0.54 | 20.35% |

So 0.45 is chosen for the ramp, not for the fringe, and the four terms that
match the ramp by themselves are gone from the default prompt -- see below.

Detection resolution does not fix the rest either. Swept the detector's own
input (short side, long cap) over the same frames:

| short,cap | frame 1 | frame 2 | frame 3 |
|---|---|---|---|
| 800,1333 (default) | 5.47% | 6.38% | 5.06% |
| 1000,1666 | 5.44% | 6.31% | 5.00% |
| 1200,2000 | 5.47% | 6.18% | 5.07% |
| 1600,2666 | 100% (nothing found) | 100% | 100% |

IoU against the default is 0.965-0.9994, so 4x the pixels buys nothing and the
largest setting loses every detection outright. The default stays.

A drawn set, or a border the run fitted, beats the default and is left alone
(`apply_default_shell`), so a lens someone measured is still theirs.

## The sky is a geometry model, not a phrase

Asked for "sky", Grounding DINO answers a white ceiling indoors: 43.0% of an
indoor frame came back as sky, and masking it threw the ceiling away. Nothing
about the phrase fixes that — `gdino-base` gives 72.3% keep and 32 s/frame.

MoGe's validity head (`src/moge/`, `app/SkyMask.h`) reports where it has no
geometry at all, which is sky and nothing else:

|  | MoGe | Depth Anything 3 Metric | IoU |
|---|---|---|---|
| indoor | 0.22% | 0.01% | — |
| outdoor | 17.18% | 17.31% | **0.958** |

Per frame outdoors: 0.951 / 0.984 / 0.961 / 0.936. So the DA3 port is not
needed; `moge2-vitb` is already in the cache.

Sky is written as the **segment** class (`kMaskSegment = 128`), not ignore:
`src/sfm/core/Mask.h`'s `isSegmentByte` drops those keypoints from the
reconstruction while the trainer keeps them, which is what stops the sky from
becoming a hole in the background. 0 means segment in the mask
`fold_segment()` reads, so `SkyMask::predict()` writes 0 for sky, 255 otherwise
— writing 255 turned the whole frame into segment, which is how this was caught.

`fold_segment()` only promotes pixels that are still `kMaskKeep`. The tube is
black, so MoGe calls it sky too; promoting it would put the tube back into
training. The shell already made those pixels ignore, and they stay ignore.

## People, and what they wear

`person` alone reaches 20.4% of the operator's white shirt and 3.1% of their
navy trousers, because the detector boxes the torso and the frame edge cuts the
rest. The clothing terms are separate prompts for that reason:

| prompt | white cloth | navy | whole frame ignored |
|---|---|---|---|
| `person` | 20.4% | 3.1% | 5.37% |
| `person; clothing; sleeve; pants; trousers; shoes` | **98%+** | **98%+** | 2.56% |

The default prompt (`kMaskPrompt`) is `person; people; pedestrian; worker` plus
the garments (`shirt; sleeve; pants; trousers; shoes`), what people carry
(`mobile phone; phone held up; selfie stick; tripod; backpack`) and their
shadow. `kMaskNegativePrompt` keeps paintings, statues and reflections out of
it — a poster of a person is not a person, and painting it out costs the wall.

Four terms are deliberately absent: `clothing`, `handbag`, `photographer` and
`visitor`. Each one matches the barrel's grey ramp on its own and rings the
whole frame, which no per-box rule can catch — the shell covers the ramp, and
these words only cost. Measured on the garden frame below, keeping only the
term under test:

| term | keep | term | keep |
|---|---|---|---|
| `clothing` | 66.9% | `person` | 100% |
| `handbag` | 66.9% | `people` | 100% |
| `photographer` | 66.9% | `backpack` | 100% |
| `visitor` | 66.9% | `tripod` | 100% |
| `pedestrian` | 66.9% | `shirt` | 100% |
| `mobile phone` | 66.9% | `trousers` | 99.4% |
| `worker` | 89.5% | `selfie stick` | 99.9% |

`pedestrian` and `mobile phone` ring it too, but both are load-bearing for the
people this rig films, so they stay; the shell is expected to carry the ramp.

## What a run looks like

Indoor and outdoor frames through the default recipe:

```
indoor   12 frames  ignore 2.56%  segment(sky)  1.92%  keep 95.52%
outdoor   8 frames  ignore 2.47%  segment(sky) 17.44%  keep 80.09%
```

Indoors the sky is a white ceiling MoGe declines to call sky, and the segment
class is the tube. Outdoors it is the sky, and the tube is still ignore.
