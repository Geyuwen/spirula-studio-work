#!/usr/bin/env python3
"""DepthPro2-S reference dump: every stage's activations, for the C++ port to match.

Runs Apple's own network/encoder.py + network/decoder.py against the published
safetensors, on a fixed synthetic input, and writes each stage's tensor to
/tmp/dp2s/golden/. The C++ side compares against these files, not against a
depth map -- a depth map is one number per pixel, and a wrong rope table still
produces a plausible one.

pillow_heif is imported by depth_pro_2.utils for HEIF decoding only. This
script never decodes an image, so it is stubbed out rather than installed.

Sizes are 64x64 (4x4 patches) and 96x96 (6x6 patches): both multiples of 32, and
6x6 is not a power of two, so a row/column transposition shows up.
"""
import sys, types, json
from pathlib import Path

import torch

REPO = Path("/tmp/dp2repo/src")
OUT = Path("/tmp/dp2s/golden")
OUT.mkdir(parents=True, exist_ok=True)

_heif = types.ModuleType("pillow_heif")
_heif.register_heif_opener = lambda: None
sys.modules["pillow_heif"] = _heif
sys.path.insert(0, str(REPO))

from safetensors.torch import load_file
from depth_pro_2.model import DepthPro2


def dump(name, t):
    t = t.detach().float().cpu().contiguous()
    t.numpy().tofile(OUT / f"{name}.bin")
    flat = t.reshape(-1)
    print(f"  {name:30s} {str(list(t.shape)):22s} "
          f"mean {t.mean():+.6f} std {t.std():.6f} "
          f"min {t.min():+.6f} max {t.max():+.6f} "
          f"| first4 {[round(float(v), 6) for v in flat[:4]]}")


def run(model, H, W, seed, tag):
    print(f"\n=== {tag}: {H}x{W} ===")
    torch.manual_seed(seed)
    # 0..1 image, then (x - IMAGENET_MEAN) / IMAGENET_STD: `input` is what
    # patch_embed sees, not what came off disk.
    img = torch.rand(1, 3, H, W)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    x = (img - mean) / std
    dump(f"{tag}.raw", img)
    dump(f"{tag}.input", x)

    with torch.no_grad():
        enc = model.encoder
        grid = (H // enc.patch_size, W // enc.patch_size)

        tok = enc.embed(x)
        dump(f"{tag}.enc.embed", tok)

        rope = enc.rope.get_embed(shape=grid)
        dump(f"{tag}.enc.rope", rope)
        # rope is (n, head_dim/2, 2) as (cos, sin); dump the split for clarity
        d = rope.shape[-1] // 1
        dump(f"{tag}.enc.rope.head0", rope[0])

        npt = enc.num_prefix_tokens
        for idx, block in enumerate(enc.blocks):
            if idx not in enc.cross_frame_blocks:
                tok = block(tok, rope=rope)
                kind = "plain"
            else:
                tok = enc.cross_frame_attention(block, tok, rope)
                kind = "xfrm"
            if idx in (0, 1, 2, 5, 8, 11):
                dump(f"{tag}.enc.block{idx:02d}.{kind}", tok)

        feats, _ = enc.encode(x)
        for j, f in enumerate(feats):
            dump(f"{tag}.enc.tap{j}", f)

        reas = enc.reassemble_tokens(feats, grid)
        for j, r in enumerate(reas):
            dump(f"{tag}.reassemble{j}", r)

        dec = model.decoder(reas)
        dump(f"{tag}.decoder.out", dec)

        inv = model.head(dec)
        dump(f"{tag}.head.inverse_depth", inv)

        pred = model.predict_inverse_depth(x)
        dump(f"{tag}.pred.inverse_depth", pred)

        # focal 500 px, width W -> depth = f_px / (W * inverse_depth)
        full = model.infer(x[0], f_px=torch.tensor(500.0))
        dump(f"{tag}.pred.depth_metric", full["depth"])


def main():
    cfg = json.loads(Path("/tmp/dp2s/config.json").read_text())
    print("config:", cfg)

    model = DepthPro2(precision=torch.float32, **cfg)
    sd = load_file("/tmp/dp2s/model.safetensors")
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"loaded {len(sd)} tensors, strict=True")

    run(model, 64, 64, 0, "s64")
    run(model, 96, 96, 1, "s96")

    n = len(list(OUT.glob("*.bin")))
    total = sum(p.stat().st_size for p in OUT.glob("*.bin"))
    print(f"\nwrote {n} files, {total/1e6:.2f} MB -> {OUT}")


if __name__ == "__main__":
    main()
