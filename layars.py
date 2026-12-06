"""Reproducible antialiased artwork with known straight RGBA values."""
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def layer(seed, size=256):
    rng = random.Random(seed)
    side = size * 3
    edge = side // 12
    opaque = seed % 5 == 0
    background = tuple(rng.randrange(256) for _ in range(3)) + (255,) if opaque else (0, 0, 0, 0)
    canvas = Image.new("RGBA", (side, side), background)
    for _ in range(rng.randint(2, 6)):
        ink = tuple(rng.randrange(256) for _ in range(3)) + (rng.choice([96, 155, 210, 255, 255]),)
        x, y = (rng.randint(edge, side // 2) for _ in range(2))
        w, h = (rng.randint(edge, side // 2 - edge) for _ in range(2))
        box = (x, y, x + w, y + h)
        element = Image.new("RGBA", canvas.size)
        pen = ImageDraw.Draw(element)
        kind = rng.randrange(4)
        if kind == 0:
            pen.ellipse(box, fill=ink)
        elif kind == 1:
            pen.rounded_rectangle(box, radius=min(w, h) // 6, outline=ink, width=rng.randint(3, 15))
        elif kind == 2:
            pen.line([(x, y + h), (x + w // 2, y), (x + w, y + h)], fill=ink, width=rng.randint(3, 18))
        else:
            font = ImageFont.load_default(size=rng.randint(edge // 2, edge))
            pen.text((x, y), rng.choice(["Aa", "Studio", "012", "Edit", "Light"]), font=font, fill=ink)
        canvas.alpha_composite(element)
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def tensor(seed, size):
    pixels = np.array(layer(seed, size), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
