# Contributing

Bug reports that include the command you ran, the full error and your OS, Python version and device (CPU, CUDA or Apple MPS) are the most useful thing you can send.

## Before a pull request

```sh
python -m compileall -q .
python tests/test_fill.py   # needs torch; checks the LaMa fill math without downloading LaMa
```

Never commit model weights, checkpoints, datasets, caches or `.env` files. Weights live on Hugging Face. Do not add GPL, LGPL or AGPL code or dependencies. Keep pull requests small and focused.
