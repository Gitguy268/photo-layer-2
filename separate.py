"""Export an image as a back-to-front PNG stack and an editable OpenRaster file."""
import argparse
import io
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image, ImageOps
import torch
from safetensors.torch import load_file

from model import LayerModel, resize


def pil_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)/255).permute(2,0,1).unsqueeze(0)


def to_image(tensor):
    array = tensor[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
    return Image.fromarray(array)


def graphic_layers(head, current, plate):
    # Six pixels cover the max pool and both convolutions at tile boundaries.
    width, height = current.size
    result = Image.new("RGBA", current.size)
    active = 0
    peak = 0.
    for y in range(0, height, 384):
        for x in range(0, width, 384):
            right, bottom = min(x+384, width), min(y+384, height)
            box = (max(0, x-6), max(0, y-6), min(width, right+6), min(height, bottom+6))
            tile = pil_tensor(current.crop(box)).to(plate.device)
            delta = (tile - plate).abs().amax(dim=1, keepdim=True)
            alpha, color = head.estimate(tile, plate, delta)
            core = (slice(y-box[1], bottom-box[1]), slice(x-box[0], right-box[0]))
            alpha = alpha[:, :, core[0], core[1]]
            color = color[:, :, core[0], core[1]]
            active += (alpha > .08).sum().item()
            peak = max(peak, alpha.max().item())
            result.paste(to_image(torch.cat((color, alpha), 1)), (x, y))
    if active < 3 or peak <= .12:
        return None
    bg = tuple(plate.flatten().mul(255).round().int().tolist())
    return Image.new("RGB", current.size, bg), result


@torch.inference_mode()
def separate(model, original, max_foregrounds, size):
    current = original.convert("RGB")
    foregrounds = []
    previous = None
    for _ in range(max_foregrounds):
        scale = size / max(current.size)
        small = current.resize(tuple(max(1, round(d*scale)) for d in current.size), Image.Resampling.LANCZOS)
        device = next(model.parameters()).device
        rgb = pil_tensor(small).to(device)
        if hasattr(model, "graphics"):
            plate, _, gate = model.graphics.backdrop(rgb)
            if gate.item() == 1:
                layers = graphic_layers(model.graphics, current, plate)
                if layers is not None:
                    current, overlay = layers
                    foregrounds.append(overlay)
                break
        logits, foreground, background = model(rgb)
        matte = logits.sigmoid()
        if (matte > .65).float().mean().item() < .008:
            break
        support = matte > .5
        if previous is not None:
            exposed = (support & ~previous).sum() / support.sum().clamp_min(1)
            if exposed.item() < .28:
                break
        previous = support if previous is None else previous | support
        # Recover the inferred hidden color before lifting alpha to source size.
        fill = ((background - rgb*(1-matte))/matte.clamp_min(.001)).clamp(0,1)
        full = pil_tensor(current)
        shape = full.shape[-2:]
        alpha = resize(matte.cpu(), shape)
        fg = (full + resize((foreground-rgb).cpu(),shape)).clamp(0,1)
        current = to_image(full.lerp(resize(fill.cpu(),shape),alpha))
        foregrounds.append(to_image(torch.cat([fg,alpha],1)))
    return [current.convert("RGBA")] + list(reversed(foregrounds))


def encode(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def export(layers, directory):
    directory = Path(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)/"export"
        stage.mkdir()
        w,h = layers[0].size
        root = ET.Element("image",w=str(w),h=str(h),version="0.0.3",name="Photo layers")
        stack = ET.SubElement(root,"stack")
        merged = layers[0].copy()
        with ZipFile(stage/"layers.ora","w") as archive:
            archive.writestr("mimetype","image/openraster",compress_type=ZIP_STORED)
            for i,layer in enumerate(layers):
                label = "Background" if i == 0 else f"Foreground {i}"
                name = f"{i:02d}-{label.lower().replace(' ','-')}.png"
                content = encode(layer)
                (stage/name).write_bytes(content)
                archive.writestr("data/"+name,content)
                stack.insert(0,ET.Element("layer",name=label,src="data/"+name,
                            attrib={"composite-op":"svg:src-over","opacity":"1.0","visibility":"visible","x":"0","y":"0"}))
                if i:
                    merged = Image.alpha_composite(merged,layer)
            archive.writestr("stack.xml",ET.tostring(root,encoding="utf-8",xml_declaration=True))
            preview = encode(merged)
            archive.writestr("mergedimage.png",preview)
            thumb = merged.copy()
            thumb.thumbnail((256,256))
            archive.writestr("Thumbnails/thumbnail.png",encode(thumb))
        (stage/"preview.png").write_bytes(preview)
        os.rename(stage,directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--weights",type=Path,default=None)
    parser.add_argument("--max-foregrounds",type=int,choices=[1,2,3,4],default=2)
    parser.add_argument("--size",type=int,default=224,help="long edge for photo analysis and backdrop classification")
    a = parser.parse_args()
    if a.size < 28:
        parser.error("--size must be at least 28")
    torch.set_num_threads(4)
    model = LayerModel().eval()
    root = Path(__file__).resolve().parent
    weights = a.weights or root / "runs/modal/model.safetensors"
    if a.weights is None and not weights.is_file():
        weights = root / "runs/local/model.safetensors"
    model.load_state_dict(load_file(str(weights)))
    with Image.open(a.image) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    layers = separate(model,original,a.max_foregrounds,a.size)
    export(layers,a.output)
    print(f"Wrote {len(layers)} layers at {original.width} x {original.height} to {a.output}")


if __name__ == "__main__":
    main()
