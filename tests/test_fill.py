"""Self-check for lama_fill with a fake session (no download). Run: python tests/test_fill.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from separate import lama_fill  # noqa: E402


class Grey:
    """Stands in for LaMa: returns mid grey (0-255) and records what it was given."""
    def run(self, _, feeds):
        self.feeds = feeds
        assert feeds["image"].shape == (1, 3, 512, 512) and feeds["mask"].shape == (1, 1, 512, 512)
        return [np.full((1, 3, 512, 512), 127.5, np.float32)]


image = torch.rand(1, 3, 700, 1000)
alpha = torch.zeros(1, 1, 700, 1000)
assert lama_fill(Grey(), image, alpha) is image, "no subject, no change"

alpha[..., 300:400, 450:550] = 1
session = Grey()
out = lama_fill(session, image, alpha)
assert torch.allclose(out[..., 300:400, 450:550], torch.full((1, 3, 100, 100), .5)), "hole repainted"
assert torch.equal(out[..., :, :200], image[..., :, :200]), "far pixels untouched"
assert torch.equal(out[..., :50, :], image[..., :50, :]), "far pixels untouched"
mask = session.feeds["mask"]
assert ((session.feeds["image"] * mask) == 0).all(), "hole is blanked before LaMa sees it"
assert 0 < mask.mean() < .5, "mask covers the hole, not the whole crop"

# A subject touching the border keeps the crop inside the image.
alpha = torch.zeros(1, 1, 300, 400)
alpha[..., :, 350:] = 1
out = lama_fill(Grey(), torch.rand(1, 3, 300, 400), alpha)
assert out.shape == (1, 3, 300, 400) and torch.allclose(out[..., :, 360:], torch.full((1, 3, 300, 40), .5))
print("ok")
