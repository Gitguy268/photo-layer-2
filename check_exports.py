"""Evaluate actual exported masks on original photo-model fixtures and novel graphics."""
import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors.torch import load_file

from base_model import LayerModel as PhotoModel
from model import LayerModel
from separate import export, separate, to_image
from train import BASE, ROOT, examples


def iou(left, right):
    return float((left & right).sum() / max(1, (left | right).sum()))


def read_alpha(layers, size):
    if len(layers) == 1:
        return np.zeros(size[::-1], dtype=np.float32)
    return np.asarray(layers[-1].getchannel("A"), dtype=np.float32) / 255


def check(args):
    # Reuse the original hand-drawn annotations verbatim.
    import ast
    tree = ast.parse((args.source / "check_photos.py").read_text())
    outlines = next(ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign)
                    and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "OUTLINES")
    photos = []
    for path, points in outlines.items():
        with Image.open(args.resources / path) as im:
            im = im.convert("RGB")
        mask = Image.new("L", im.size)
        ImageDraw.Draw(mask).polygon([(x*im.width/300, y*im.height/200) for x, y in points], fill=255)
        box = (0, 0, im.width, round(.90*im.height))
        photos.append((path, im.crop(box), np.asarray(mask.crop(box)) > 128))
    with Image.open(args.resources / "style/image-1.jpg") as im:
        im = im.convert("RGB")
    pixels = np.asarray(im, dtype=float)
    leaves = (pixels[:,:,1] > 45) & (pixels[:,:,1] > pixels[:,:,0]*.91) & (pixels[:,:,1] > pixels[:,:,2]*1.18)
    photos.append(("style/image-1.jpg", im, leaves))
    torch.set_num_threads(4)
    report = {}
    for name, model, weights in (("original", PhotoModel(), BASE), ("candidate", LayerModel(), args.weights)):
        model.load_state_dict(load_file(str(weights)))
        model.eval()
        scores = {path: iou(read_alpha(separate(model, im, 1, 224), im.size) >= .5, truth)
                  for path, im, truth in photos}
        alpha_errors, emitted = [], 0
        for index in range(32):
            flat, _, truth = examples(3_000_000_000 + index, 1, 224, "cpu")
            im = to_image(flat)
            layers = separate(model, im, 2, 224)
            alpha_errors.append(float(np.abs(read_alpha(layers, im.size) - truth[0, 0].numpy()).mean()))
            emitted += len(layers) > 1
        report[name] = dict(photo_iou=scores, mean_photo_iou=float(np.mean(list(scores.values()))),
                            graphics=32, graphics_with_foreground=emitted,
                            exported_alpha_mae=float(np.mean(alpha_errors)))
    # An image larger than a tile exercises seams, PNG alpha, and ORA packaging.
    im = Image.new("RGB", (817, 513), (35, 40, 45))
    ImageDraw.Draw(im).ellipse((367, 206, 530, 400), fill=(180, 95, 78))
    layers = separate(model, im, 2, 224)
    if len(layers) != 2 or any(layer.size != im.size for layer in layers):
        raise AssertionError("Unexpected layers for the tiled export")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "export"
        export(layers, folder)
        with ZipFile(folder / "layers.ora") as archive:
            if archive.testzip() or archive.read("mergedimage.png") != (folder / "preview.png").read_bytes():
                raise AssertionError("OpenRaster preview verification failed")
        with Image.open(folder / "preview.png") as preview:
            error = np.abs(np.asarray(im, dtype=float) - np.asarray(preview.convert("RGB"), dtype=float))
            if error.max() > 2:
                raise AssertionError(f"Graphic recomposition error: {error.max()} levels")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/local/model.safetensors")
    parser.add_argument("--source", type=Path, default=Path("../photo-layer-model"))
    parser.add_argument("--resources", type=Path, default=Path("/Applications/darktable.app/Contents/Resources/share/darktable"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args), indent=2) + "\n")
