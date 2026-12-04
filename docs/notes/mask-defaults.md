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

| r | keep | fringe cleared | real content lost |
|---|---|---|---|
| 0.534 (fitted) | 86.16% | 0.0% | 0.00% |
| 0.500 | 78.54% | 92.4% | 5.30% |
| 0.490 | 75.43% | 98.6% | 16.53% |
| **0.450** | **63.62%** | **100.0%** | **65.65%** |

0.45 is the value chosen: it is the first radius that clears the fringe
everywhere, at the cost of a fifth of the frame. The content it cuts is the
out-of-focus rim, which no reconstruction wants.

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

The default prompt (`kMaskPrompt`) is that list plus what people carry
(`mobile phone; phone held up; selfie stick; tripod; backpack; handbag`) and
their shadow. `kMaskNegativePrompt` keeps paintings, statues and reflections
out of it — a poster of a person is not a person, and painting it out costs the
wall.

## What a run looks like

Indoor and outdoor frames through the default recipe:

```
indoor   12 frames  ignore 2.56%  segment(sky)  1.92%  keep 95.52%
outdoor   8 frames  ignore 2.47%  segment(sky) 17.44%  keep 80.09%
```

Indoors the sky is a white ceiling MoGe declines to call sky, and the segment
class is the tube. Outdoors it is the sky, and the tube is still ignore.
