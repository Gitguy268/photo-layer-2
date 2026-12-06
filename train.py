"""Train Photo-Layer-2 on flattened Layars-1 RGBA graphics and score novel seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from base_model import LayerModel as PhotoModel
from model import LayerModel
from layars import layer

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "weights/photo-layer-coco-v1.safetensors"
BASE_SHA = "d104b122a8dc3ec59804f6b24dd414e8f0eb2351b9b50b8ab7a93792db2731e3"


def examples(start, count, size, device):
    rows = []
    for index in range(start, start + count):
        rng = random.Random(index)
        # Multiples of five are opaque canvases in Layars-1. Here the subject is an overlay.
        seed = 5 * index + rng.randint(1, 4)
        rgba = layer(seed, size)
        rgba = rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < .5 else rgba
        pixels = torch.from_numpy(np.asarray(rgba, dtype=np.float32) / 255).permute(2, 0, 1)
        plate = torch.tensor([rng.randrange(256) / 255 for _ in range(3)])[:, None, None]
        rgb, alpha = pixels[:3], pixels[3:]
        # Quantize the composite as a normal flattened RGB image would be stored.
        flat = plate.lerp(rgb, alpha).mul(255).round().div(255)
        rows.append((flat, rgb, alpha))
    return [torch.stack(items).to(device) for items in zip(*rows)]


def errors(alpha, color, truth, rgb):
    diff = (alpha - truth).abs()
    band = F.max_pool2d(truth, 5, 1, 2) + F.max_pool2d(-truth, 5, 1, 2)
    axes = (1, 2, 3)
    black = color * alpha - rgb * truth
    white = black + truth - alpha
    return dict(alpha_mae=diff.mean(axes),
                edge_mae=(diff * band).sum(axes) / band.sum(axes).clamp_min(1),
                composite_mae=(black.abs() + white.abs()).mean(axes) / 2)


@torch.inference_mode()
def evaluate(model, start, count, size, device):
    sums = {}
    for offset in range(0, count, 4):
        flat, rgb, truth = examples(start + offset, min(4, count-offset), size, device)
        logits, color, _ = model(flat)
        for key, values in errors(logits.sigmoid(), color, truth, rgb).items():
            sums[key] = sums.get(key, 0.) + values.sum().item()
    return {key: value/count for key, value in sums.items()}


def train(base, output, steps, size, device, commit=lambda: None):
    if steps < 1 or size < 48:
        raise ValueError("Provide positive steps and a training size of at least 48")
    if hashlib.sha256(Path(base).read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Expected the COCO v1 photo checkpoint from the SD project")
    torch.manual_seed(130)
    torch.set_num_threads(4)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    photo = PhotoModel().eval()
    photo.load_state_dict(load_file(str(base)))
    model = LayerModel().eval()
    state = model.state_dict()
    state.update(photo.state_dict())
    model.load_state_dict(state)
    model.requires_grad_(False).to(device)
    model.graphics.requires_grad_(True)
    optim = torch.optim.AdamW(model.graphics.parameters(), lr=.001)
    resume = output / "progress.pt"
    config = dict(steps=steps, size=size, base_sha256=BASE_SHA, batch_size=6)
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Configuration differs from saved run")
        model.graphics.load_state_dict(saved["head"])
        optim.load_state_dict(saved["optimizer"])
        start, best, best_head, selected = (saved[k] for k in ("step", "best", "best_head", "selected"))
    else:
        start, selected, best, best_head = 0, 0, float("inf"), None
    for step in range(start + 1, steps + 1):
        flat, rgb, truth = examples(step * 6, 6, size, device)
        alpha, color, _, _ = model.graphics(flat)
        loss = sum(values.mean() for values in errors(alpha, color, truth, rgb).values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 40 == 0 or step == steps:
            val = evaluate(model, 1_000_000_000, 20, size, device)
            if sum(val.values()) < best:
                best = sum(val.values())
                selected = step
                best_head = {k: v.detach().cpu().clone() for k, v in model.graphics.state_dict().items()}
            print(f"step {step}/{steps}, validation {val}", flush=True)
            torch.save(dict(config=config, step=step, best=best, best_head=best_head, selected=selected,
                            head=model.graphics.state_dict(), optimizer=optim.state_dict()), output / "progress.tmp")
            os.replace(output / "progress.tmp", resume)
            commit()
    model.graphics.load_state_dict(best_head)
    # Test the deployed resolution, independently of the training resolution.
    test = (2_000_000_000, 64, 224, device)
    baseline = evaluate(photo.to(device), *test)
    candidate = evaluate(model, *test)
    meta = dict(name="Photo-Layer-2", device=device, config=config, selected_step=selected,
                test_graphics=64, test_size=224, baseline=baseline, candidate=candidate,
                improved=all(candidate[k] < baseline[k] for k in baseline))
    temp = output / "model.tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temp),
              metadata={"name": "Photo-Layer-2", "base_sha256": BASE_SHA})
    os.replace(temp, output / "model.safetensors")
    meta["sha256"] = hashlib.sha256((output / "model.safetensors").read_bytes()).hexdigest()
    temp = output / "metrics.tmp"
    temp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(temp, output / "metrics.json")
    commit()
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(train(**vars(parser.parse_args())), indent=2))
