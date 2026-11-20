# Depth Pro 2 (`src/depthpro2/`)

Apple's Depth Pro 2 on the inference layer (`src/nn/`): one image in, a metric
depth map out, with no PyTorch, no CoreML and no converter.

Status: **the forward pass is ported and byte-compared against the reference.**
`safetensors` weights are read directly (no torch pickle), the DINOv3 encoder
and the DPT decoder are typed out against `network/encoder.py` and
`network/decoder.py`, and `tests/depthpro2_test.cpp` holds every stage to
golden tensors dumped from the reference implementation on the same input.

It sits beside `src/metric3d/`, `src/moge/` and `src/marigold/`;
`app/GeometryModel.h` is the seam that picks one, and `--model depthpro2-s`
spells the choice.

## Why it is here

Depth Pro 2 predicts **metric** depth with one forward pass and no auxiliary
network: the head emits inverse depth scaled by the focal length, so a caller
that knows its camera's focal gets metres straight out. Against the other three

- Metric3D v2 predicts depth in a *canonical* frame (focal 1000) and needs a
  focal to become metric.
- MoGe-2 predicts an affine point map and needs a one-parameter solve.
- Marigold v2 predicts depth only up to an affine map of its logarithm.

Depth Pro 2 needs neither, and it predicts no normals and no mask. That is the
whole trade: fewer moving parts, less output.

## Rules

- **Vulkan only**, like the other three. Built with `SS_BUILD_SAM` (which is
  what builds `ss_nn`).
- **Model-specific things live here, never in `nn/`.** Like `src/moge/`, this
  library has no `shaders/` directory: every kernel it runs is a general op, so
  there is no module set to register and no `NN_ENSURE_EMBEDDED_MODULES` call.
- **No camera model reaches this directory.** The network sees a pinhole image;
  `app/GeometryWarp.h` is the seam that resamples a fisheye or a panorama into
  one. The one camera number that does reach it is the face's focal length,
  because that is what turns inverse depth into metres.
- **The weights are Apple's and research-only.** They are never bundled and
  never mirrored; `model/Fetch.h` explains the terms and the gate.

## The licence is the important part

Every published checkpoint carries Apple's **Machine Learning Research Model
License**, which grants use "exclusively for Research Purposes" and states that
research "does not include any commercial exploitation, product development or
use in any commercial product or service". That is not compatible with this
repository's GPLv3.

So the weights are treated exactly as the SAM checkpoints are
(`src/app/gui/ModelCache.cpp`):

- fetched at runtime from Apple's own CDN through Hugging Face, never vendored;
- behind a consent gate (`core/LicenseConsent.h`, family `depthpro2`) that
  refuses the download until the user has accepted the terms;
- never re-hosted on the project mirror, because Apple's terms do not permit
  redistribution.

The **code** in this directory is a reimplementation written against the
published architecture and the published weights, not derived from Apple's
source, so the licence bounds the weights and not this tree. `LICENSES/Apple-
AMLR-DepthPro2.txt` is the verbatim text the consent dialog shows.

## Four things that would be silently wrong

Each of these produces a plausible depth map rather than an error.

**The normalization is ImageNet's, not 0.5.** `IMAGENET_MEAN = (0.485, 0.456,
0.406)` and `IMAGENET_STD = (0.229, 0.224, 0.225)`. Half-and-half produces a
map that looks right and is wrong everywhere.

**The pad is replication, not zeros.** `INPUT_MULTIPLE = 32`: `predict_inverse_depth`
pads by `-side % 32` with `mode="replicate"` and crops the result back. A
zero-padded border is a black frame, the network reads a black frame as very far
away, and the patch embedding at the border has already seen it before the crop.

**`depth = f_px / (width * inverse_depth)`, and `width` is the input's.** Not the
padded tensor's. Using the padded width scales every distance by a factor that
nobody notices until a measurement is wrong.

**A cross-frame block with one frame is a plain block.** `cross_frame_blocks`
names four blocks in `config.json`, and they hold the same thirteen tensors as
any other block -- there is no separate cross-attention weight. The reference
pools the prefix over frames and concatenates the frames' patches along the
sequence, both of which are the identity for one frame; spirula predicts one
image at a time, so the plain path is what runs. Measured:
`max_abs_diff = 1.9e-06` against the same block called normally, which is float
noise, so the per-image seam needs no change.

## The pyramid, level by level

`config.json` carries two lists that cannot be derived from the weights, which
is why it is fetched and hashed alongside them:

| preset | backbone | `reassembled_blocks` | `cross_frame_blocks` | `dim_decoder` | `dims_reassemble` |
|---|---|---|---|---|---|
| `depthpro2-s` | vit_small_patch16_dinov3 | 2, 5, 8, 11 | 5, 7, 9, 11 | 64 | 48, 96, 192, 384 |
| `depthpro2-b` | vit_base_patch16_dinov3 | 2, 5, 8, 11 | 5, 7, 9, 11 | 128 | 96, 192, 384, 768 |
| `depthpro2-l` | vit_large_patch16_dinov3.lvd1689m | 5, 11, 17, 23 | 9 … 23 | 256 | 256, 512, 1024, 1024 |
| `depthpro2-h` | vit_huge_plus_patch16_dinov3 | 7, 15, 23, 31 | 11 … 31 | 256 | 256, 512, 1024, 1024 |

Each reassemble module lands at a different scale, and that is what the four
levels are:

| level | module | scale | S/B | L/H |
|---|---|---|---|---|
| 0 | `1x1` + `ConvTranspose2d(4, stride=4)` | 4× the patch grid | 48 | 256 |
| 1 | `1x1` + `ConvTranspose2d(2, stride=2)` | 2× | 96 | 512 |
| 2 | `1x1` only | 1× (the patch grid) | 192 | 1024 |
| 3 | `1x1` + `Conv2d(3, stride=2, padding=1)` | **½×** -- a halving, not an upsample | 384 | 1024 |

Level 3 is the one to watch: it is the only level that shrinks, and it does so
with a plain zero-padded stride-2 convolution, not a transposed one. That makes
`gh` and `gw` even a precondition of the whole decoder -- `decode()` checks it
before running anything.

The decoder then walks **coarsest to finest**, and each step is the same three
moves: add `resnet1(skip)` when there is a skip, refine with `resnet2`, upsample
2×. The coarsest fusion block takes no skip at all -- the reference does not even
build `resnet1` for it, so a checkpoint has no such tensor and asking for one is
an error, not a zero tensor.

The head then doubles once, not twice: `3x3` in, `ConvTranspose2d(2, stride=2)`,
`3x3`, ReLU, `1x1`, ReLU. The decoder lands at half the input resolution and the
head's one transpose is what makes the output exactly the input size, with no
resize anywhere.

## Transposed convolutions

`nn` has no general transposed convolution, only `conv_transpose2x2` (kernel 2)
and `conv_transpose_patch` (kernel == stride). Every transpose in this model is
non-overlapping, so all of them take the patch form and their weights are
rewritten at load time. `Weights::get` therefore returns a **shape the file does
not have** for exactly these names:

```
encoder.reassemble.0.1.weight       [Cin, Cout, 4, 4]  ->  [Cout*16, Cin]
encoder.reassemble.1.1.weight       [Cin, Cout, 2, 2]  ->  [Cout*4,  Cin]
decoder.fusions.{0..3}.deconv.weight [Cin, Cout, 2, 2] ->  [Cout*4,  Cin]
head.1.weight                       [Cin, Cout, 2, 2]  ->  [Cout*4,  Cin]
```

Everything else is verbatim. Note that the transposed-convolution bias belongs to
`head.1` and to the two pyramid upsamplers, and that the decoder's four
`fusions.*.deconv` are built **without** a bias, so there is nothing to fetch.

## Rotary position embedding

DINOv3's RoPE is rebuilt on the host, because it is the only part of the model
with no weights and its numerics are exact rather than fitted:

- `dim = head_dim // 4`, `exponents = 2 * arange(dim) / (head_dim // 2)`,
  `periods = 100 ** exponents` (temperature 100).
- `normalize_coords = "max"`: the denominator is `max(gh, gw)` for both axes,
  and the coordinate is `(i + 0.5) / denom`, mapped from `[0, 1]` to `[-1, 1]`.
- `angles = 2π * coord / period`, flattened to `head_dim / 2 = 32` values.
- `rotate_half = True`, which in timm's layout is `torch.cat([x, x], -1)`; the
  table is `cat([sin, cos], -1)`, so `head_dim` values per token.
- `nn::rope(..., split_half = true)` matches that pairing, so the table goes in
  as-is and the reference's `rotate_half` copy is not needed.

Verified against timm to `max_abs_diff = 5.96e-08` on a 4×4 and a 6×6 grid,
which is float32 noise. A row/column transposition or a wrong denominator would
not be.

## Memory

`planArenaBytes` bounds the whole pass up front, because the arena is a bump
allocator whose growth rebases every pointer already handed out -- an
under-estimate is silent corruption, not a fault. `Predictor::predict` therefore
checks that the capacity did not move, the same way `moge` does.

Two presets are worth sizing: S is 97 MB of weights and runs a 32-aligned
512×512 frame in a few hundred megabytes; H is 3.5 GB and is the one to avoid on
a 8 GB card.

## Reading order

1. `model/Hparams.h` -- what the checkpoint states and what is derived.
2. `model/Weights.h` -- the repacks, and why they exist.
3. `model/Encoder.cpp` -- the ViT, RoPE and the four taps.
4. `model/Decoder.cpp` -- the fusion walk and the head.
5. `model/Predictor.cpp` -- normalization, padding, and `depth = f_px/(width·inv)`.

## Debugging

`SS_DEPTHPRO2_DUMP=<dir>` writes one `.npy` per stage (`input`,
`enc.embed`, `enc.rope`, `enc.block{..}`, `enc.tap{0..3}`, `reassemble{0..3}`,
`decoder.out`, `inverse_depth`, `depth`) for comparison against
`/tmp/dp2s/golden.py`'s output. The dump is off unless the variable is set.
