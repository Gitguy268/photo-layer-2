"""Train Photo-Layer-2 on one Modal L4 and download the selected checkpoint."""
import hashlib
import json
from pathlib import Path
import tempfile

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("Photo-Layer-2")
volume = modal.Volume.from_name("photo-layer-2-training", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.6.0", "numpy==2.2.6", "Pillow==11.3.0", "safetensors==0.5.3")
         .env({"PYTHONPATH": "/project"}))
for name in ("base_model.py", "model.py", "train.py", "layars.py", "weights/photo-layer-coco-v1.safetensors"):
    image = image.add_local_file(ROOT / name, "/project/" + name)


@app.function(image=image, gpu="L4", cpu=4, timeout=3600, max_containers=1, volumes={"/data": volume})
def fit():
    from train import BASE, train
    volume.reload()
    run = Path("/data/graphic-matte-v1")
    if not (run / "metrics.json").is_file():
        train(BASE, run, steps=800, size=168, device="cuda", commit=volume.commit)
    return json.loads((run / "metrics.json").read_text())


@app.local_entrypoint()
def main():
    report = fit.remote()
    parent = ROOT / "runs"
    parent.mkdir(exist_ok=True)
    target = parent / "modal"
    if target.exists():
        digest = hashlib.sha256((target / "model.safetensors").read_bytes()).hexdigest()
        if digest == report["sha256"] and json.loads((target / "metrics.json").read_text()) == report:
            print(f"Verified completed training at {target}")
            return
        raise FileExistsError(f"Different artifacts already exist at {target}")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        weights = bundle / "model.safetensors"
        with weights.open("wb") as stream:
            for chunk in volume.read_file("graphic-matte-v1/model.safetensors"):
                stream.write(chunk)
        if hashlib.sha256(weights.read_bytes()).hexdigest() != report["sha256"]:
            raise OSError("Downloaded checkpoint failed SHA-256 verification")
        (bundle / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        bundle.rename(target)
    print(json.dumps(report, indent=2))
