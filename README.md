<div align="center">

# Photo-Layer-2

Split a picture into foreground and background layers, with a better alpha.

[![CI](https://github.com/Gitguy268/photo-layer-2/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/photo-layer-2/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2)

</div>

Photo-Layer-2 separates an RGB image into editable foreground PNGs, a background PNG, and an OpenRaster document. It starts from the original project's COCO-trained photo checkpoint. A small additional network estimates transparency for lettering, line art, and shapes on nearly uniform backgrounds.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2), with [GGUF](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Photo-Layer-2 --include "runs/*" --include "weights/*" --local-dir .
```

## Separate an image

From this directory on the development Mac, run

```sh
~/.venvs/spot-snake/bin/python separate.py input.png output-layers
```

Choose a new output directory. Open `output-layers/layers.ora` in Krita or GIMP. The CLI uses the downloaded Modal model when present and otherwise uses the included locally trained model. Use `--weights` to select a checkpoint explicitly. On another machine install the dependencies in `requirements.txt` first.

The photo path uses the original 224-pixel COCO model and can peel multiple subjects. For a sufficiently uniform perimeter and background, the exporter estimates the backdrop from the border and extracts one combined artwork layer. It computes the graphic matte in tiles at source resolution. A graphic embedded in a busy photo can still be grouped with other subjects. Similar foreground and background colors can produce ambiguous alpha estimates.

## Fill behind the layers (optional)

When a subject is lifted off, the model fills the hole it leaves from its 224-pixel background estimate, so the hole looks blurry at full size. Add `--fill lama` to repaint the hole with [LaMa](https://github.com/advimman/lama) instead:

```sh
~/.venvs/spot-snake/bin/python separate.py input.png output-layers --fill lama
```

The first run downloads `lama_fp32.onnx` (208 MB) from [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) at a pinned revision. LaMa is licensed under Apache-2.0 and was trained on Places2. It repaints a 512 × 512 crop around the hole, grown by 1% of the long edge so the subject's halo goes too. Faint parts of the matte (alpha below 0.3) keep the model fill. With several subjects, each deeper layer is peeled from the repainted picture. The flat-backdrop path already knows its exact backdrop colour, so it doesn't use LaMa. The default `--fill model` gives the same output as before. LaMa always works at 512 px, so a large subject on a large photo (say 1500 px or more across) comes back softer than the rest of the picture. The scores below come from photos about 640 px wide.

`fill_eval.py` pastes an elliptical cut-out from another photo onto 12 COCO val2017 photos, so the clean background is known. It then scores the background layer inside the cut-out only. Lower MAE and higher PSNR are better.

| Hole | Fill | MAE | PSNR (dB) | Time per photo |
| --- | --- | ---: | ---: | ---: |
| Detected by the model (IoU 0.54) | model | 0.230 | 11.1 | 0.03 s |
| Detected by the model (IoU 0.54) | LaMa | 0.201 | 12.2 | 1.4 s |
| True outline | model | 0.228 | 11.2 | |
| True outline | LaMa | 0.155 | 13.9 | |

With the true outline, LaMa was better on all 12 photos. With the detected matte it was better on 9 of 12. The cut-out pixels that the matte misses stay in both fills, which is why both error levels are high. Times are on an M4 MacBook Air CPU. Results are in `runs/fill/metrics.json`. To rerun, pass `fill_eval.py` a folder of photos and an `--output` path.

## Model and evaluation

The original photo checkpoint supplies subject detection and background completion. The added branch uses Layars-1's antialiased RGBA generator. It learns from flattened, 8-bit RGB composites with known straight-alpha targets. The training loss measures alpha error, boundary-weighted alpha error, and visible color error on black and white. The Layars-1 Ming decoder projection depends on Ming's latent features. Photo-Layer-2 uses the generator and loss formulation with its own image-space refinement network.

The included CPU run used 400 optimizer steps, six new graphics per step, and 20 separate validation graphics for checkpoint selection. It selected step 360. On 64 additional 224-pixel graphics the original and selected checkpoint scored as follows. Lower is better.

| Error | Original COCO checkpoint | Photo-Layer-2 |
| --- | ---: | ---: |
| Alpha MAE | 0.03377 | 0.00928 |
| Boundary-weighted alpha MAE | 0.27684 | 0.06284 |
| Composite MAE on black and white | 0.01709 | 0.00464 |

A separate check through the exporter used 32 new graphics and four darktable photos from the original project's evaluation. Foreground exports increased from 29 to 32 on the graphics. Exported alpha MAE fell from 0.03211 to 0.00672. Both models produced a mean mask IoU of 0.53380 on the four photos with approximate outlines. The graphics benchmark uses uniform backgrounds and the same generator family as training. Results for both evaluations are in `runs/local/`.

## Train on Modal

With an authenticated Modal CLI, run

```sh
modal run modal_train.py
```

Put the trained local checkpoint from Hugging Face in `runs/local/` first. The GPU job uses one L4 for up to one hour, with 800 steps at 168 pixels. It uploads the original COCO checkpoint and code. Training images are generated on the worker. Training state is committed every 40 steps to the named Modal volume `photo-layer-2-training`. Running the same command after an interruption resumes the run or retrieves completed results. The launcher verifies the returned checkpoint's SHA-256 digest and stores the standalone model and metrics under `runs/modal/` on the drive.

To reproduce the local training and exporter checks, choose a local run directory and execute

```sh
~/.venvs/spot-snake/bin/python train.py --output runs/reproduction
~/.venvs/spot-snake/bin/python check_exports.py --weights runs/reproduction/model.safetensors --output runs/reproduction/exports.json
```

The export check reads the annotations in the original SD project and darktable's installed sample photos. Use `--source` and `--resources` to override those locations. The local run used PyTorch 2.15.0 and Pillow 13.0.0. The Modal image pins its own dependencies in `modal_train.py`.

The original encoder attribution is in [NOTICE](NOTICE) and [LICENSE-DA3](LICENSE-DA3).
