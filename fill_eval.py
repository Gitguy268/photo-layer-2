"""Score the fill behind a lifted subject: the model's background against LaMa, inside the hole only.

Each photo gets an elliptical "sticker" cut from the next photo, so the clean background is known.
"""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from safetensors.torch import load_file

from model import LayerModel, resize
from separate import lama_fill, load_lama, pil_tensor, separate, to_image


def sticker(clean, donor, seed):
    rng = random.Random(seed)
    w, h = clean.size
    rx, ry = (round(rng.uniform(.18, .28) * d) for d in (w, h))
    cx, cy = round(rng.uniform(.35, .65) * w), round(rng.uniform(.35, .65) * h)
    # Draw at 4x and shrink for an antialiased edge.
    mask = Image.new("L", (4 * w, 4 * h))
    ImageDraw.Draw(mask).ellipse((4 * (cx - rx), 4 * (cy - ry), 4 * (cx + rx), 4 * (cy + ry)), fill=255)
    alpha = np.asarray(mask.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)[..., None] / 255
    top = np.asarray(ImageOps.fit(donor, (w, h)), dtype=np.float32)
    flat = np.asarray(clean, dtype=np.float32) * (1 - alpha) + top * alpha
    return Image.fromarray(flat.round().astype(np.uint8)), alpha[..., 0]


def score(result, clean, hole):
    error = np.abs(np.asarray(result.convert("RGB"), dtype=np.float32) - np.asarray(clean, dtype=np.float32)) / 255
    mse = float((error[hole] ** 2).mean())
    return {"mae": float(error[hole].mean()), "psnr": float(10 * np.log10(1 / max(mse, 1e-10)))}


@torch.inference_mode()
def known_hole(model, lama, flat, truth):
    """Fill quality alone: both fills get the true sticker outline instead of the detected matte."""
    full = pil_tensor(flat)
    scale = 224 / max(flat.size)
    small = pil_tensor(flat.resize(tuple(max(1, round(d * scale)) for d in flat.size), Image.Resampling.LANCZOS))
    background = resize(model(small)[2], full.shape[-2:])
    alpha = torch.from_numpy(truth)[None, None]
    return {"model": to_image(full.lerp(background, alpha)), "lama": to_image(lama_fill(lama, full, alpha))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="folder of clean .jpg/.png photos")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "runs/modal/model.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(4)
    model = LayerModel().eval()
    model.load_state_dict(load_file(str(a.weights)))
    lama = load_lama()
    paths = sorted(p for p in a.photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    photos = [Image.open(p).convert("RGB") for p in paths]
    rows, seconds = [], {"model": 0., "lama": 0.}
    for i, (path, clean) in enumerate(zip(paths, photos)):
        flat, truth = sticker(clean, photos[(i + 1) % len(photos)], i)
        hole, row = truth > .5, {"photo": path.name}
        for mode, session in (("model", None), ("lama", lama)):
            start = time.perf_counter()
            layers = separate(model, flat, 1, 224, session)
            seconds[mode] += time.perf_counter() - start
            if len(layers) == 1:
                row["detected"] = False
                break
            found = np.asarray(layers[-1].getchannel("A"), dtype=np.float32) / 255 > .5
            row["detected"] = True
            row["iou"] = float((found & hole).sum() / max(1, (found | hole).sum()))
            row[mode] = score(layers[0], clean, hole)
        row["known_hole"] = {mode: score(image, clean, hole) for mode, image in known_hole(model, lama, flat, truth).items()}
        rows.append(row)
    scored = [r for r in rows if r["detected"]]
    summary = {mode: {"mae": float(np.mean([r[mode]["mae"] for r in scored])) if scored else None,
                      "psnr": float(np.mean([r[mode]["psnr"] for r in scored])) if scored else None,
                      "seconds_per_photo": seconds[mode] / len(rows)} for mode in ("model", "lama")}
    known = {mode: {key: float(np.mean([r["known_hole"][mode][key] for r in rows])) for key in ("mae", "psnr")}
             for mode in ("model", "lama")}
    report = {"photos": len(rows), "detected": len(scored), "known_hole": known,
              "mean_iou": float(np.mean([r["iou"] for r in scored])) if scored else None,
              "summary": summary, "rows": rows}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("photos", "detected", "mean_iou", "summary", "known_hole")}, indent=2))


if __name__ == "__main__":
    main()
