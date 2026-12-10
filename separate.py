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
from torch.nn import functional as F
from safetensors.torch import load_file

from model import LayerModel, resize


def pil_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)/255).permute(2,0,1).unsqueeze(0)


def to_image(tensor):
    array = tensor[0].permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
    return Image.fromarray(array)


# LaMa big-lama (Apache-2.0), Carve-Photos' ONNX export: 512 x 512 fixed, image 0-1, mask 1 = hole, output 0-255.
LAMA = dict(repo_id="Carve/LaMa-ONNX", filename="lama_fp32.onnx", revision="c3c0c9e468934d62e79c329e35d82dd09ff8c444")


def load_lama():
    # Imported here so the default fill needs neither package.
    import onnxruntime
    from huggingface_hub import hf_hub_download
    return onnxruntime.InferenceSession(hf_hub_download(**LAMA))


def lama_fill(session, image, alpha):
    """Repaint what alpha covers with LaMa on a 512 px crop around the hole, blended back by coverage."""
    height, width = image.shape[-2:]
    grow = max(1, round(.01*max(width, height)))
    # Faint matte (< .3) stays as the model filled it; growing the rest repaints the subject's halo too.
    weight = F.max_pool2d(((alpha - .3)/.4).clamp(0, 1), 2*grow+1, 1, grow)
    ys, xs = torch.nonzero(weight[0, 0] > 0, as_tuple=True)
    if not len(xs):
        return image
    # shortcut: crop is scaled to LaMa's fixed 512, big holes on large photos come back soft; upgrade by tiling or a larger LaMa export
    side = max(512, round(1.5*max(xs.max()-xs.min(), ys.max()-ys.min()).item()))
    w, h = min(side, width), min(side, height)
    x = min(max(0, (xs.min()+xs.max()).item()//2 - w//2), width-w)
    y = min(max(0, (ys.min()+ys.max()).item()//2 - h//2), height-h)
    crop, cover = image[..., y:y+h, x:x+w], weight[..., y:y+h, x:x+w]
    mask = (resize((cover > 0).float(), (512, 512)) > 0).float()
    small = resize(crop, (512, 512))*(1-mask)
    out = session.run(None, {"image": small.numpy(), "mask": mask.numpy()})[0]
    filled = resize(torch.from_numpy(out)/255, (h, w)).clamp(0, 1)
    result = image.clone()
    result[..., y:y+h, x:x+w] = crop.lerp(filled, cover)
    return result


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
def separate(model, original, max_foregrounds, size, lama=None):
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
        filled = full.lerp(resize(fill.cpu(),shape),alpha)
        current = to_image(filled if lama is None else lama_fill(lama, filled, alpha))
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
    parser.add_argument("--fill",choices=["model","lama"],default="model",
                        help="fill behind lifted subjects with the model's 224 px background or with LaMa (downloads 208 MB once)")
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
    layers = separate(model,original,a.max_foregrounds,a.size,load_lama() if a.fill == "lama" else None)
    export(layers,a.output)
    print(f"Wrote {len(layers)} layers at {original.width} x {original.height} to {a.output}")


if __name__ == "__main__":
    main()
