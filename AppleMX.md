# Apple Silicon (M-series) GPU Support

This project trains and samples on the Apple Silicon GPU via PyTorch's MPS (Metal Performance Shaders) backend. Tested on an M4 with PyTorch 2.12.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision numpy

# Verify MPS is available
.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"
# -> True

# Train (defaults to -d mps)
.venv/bin/python train.py -e 100

# Generate names from a checkpoint
.venv/bin/python -c "
from generator import RNNLayerGenerator
g = RNNLayerGenerator('./models/rnn_layer_epoch_100.pt', device='mps')
print(g.sample(letter='W', race='tiefling', gender='female'))
"
```

## Changes made to enable MPS

### `train.py` — argparse

```python
parser.add_argument("-e",  "--epochs",        type=int,   default=300)
parser.add_argument("-bs", "--batch_size",    type=int,   default=128)
parser.add_argument("-hs", "--hidden_size",   type=int,   default=128)
parser.add_argument("-lr", "--learning_rate", type=float, default=0.0001)
parser.add_argument("-d",  "--device",        default="mps", choices=["cpu", "cuda", "mps"])
parser.add_argument("-v",  "--verbose",       type=int,   default=1)
```

- Added `"mps"` to `--device` choices and made it the default.
- Added `type=int` / `type=float` to the numeric flags. Previously these came through as strings, which crashed `range(self.epochs)` on any non-default CLI invocation. The defaults happened to be int literals so `python train.py` (no args) worked by accident.

### `utils.py` — `load_model`

```python
def load_model(path, device="mps"):
    # weights_only=False because checkpoints are whole-object pickles
    # (torch.save(model)), not state_dicts. Required for PyTorch >= 2.6.
    model = torch.load(path, map_location=device, weights_only=False)
    return model.to(device)
```

Two fixes:
- **`map_location=device`** — lets a checkpoint trained on one backend (e.g., `cuda`) be loaded on another (`mps` or `cpu`) without an unpickle-time device-mismatch error.
- **`weights_only=False`** — PyTorch 2.6 flipped this default to `True`. Because this repo uses `torch.save(model_object)` instead of `torch.save(model.state_dict())`, the safe loader refuses to unpickle the custom `RNNLayerModel` / `RNNCellModel` classes. We trust our own checkpoints, so opt back into the full pickle path.

## MPS vs. CUDA: things to know

- **`torch.backends.mps.is_available()`** is the canonical check. Don't trust `torch.cuda.is_available()` on a Mac — it'll just return `False`.
- **MPS unified memory.** No host↔device copy cost; tensors live in shared RAM. Big batches that would OOM a discrete GPU may still fit, but they also compete with the rest of the system for the same memory pool.
- **Some ops fall back to CPU silently.** Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if you hit an unsupported op; otherwise you'll get a hard error. The LSTM path used here works natively as of PyTorch 2.x.
- **Determinism.** MPS RNG is separate from CUDA/CPU. For reproducibility, seed `torch.mps.manual_seed()` in addition to `torch.manual_seed()`.

## Test run (M4, 15 epochs)

```
Epoch:  1, Loss 3.3681
Epoch:  5, Loss 2.1218
Epoch: 10, Loss 1.9095
Epoch: 15, Loss 1.7071
```

Generated samples after 15 epochs (quality is rough; README's results use ~100):

```
tiefling male   (start=W): Wusmaliaz
tiefling female (start=W): Wynna
```

## Why MPS, not MLX?

MLX (Apple's array framework) is often faster on Apple Silicon and has cleaner unified-memory semantics, but porting this repo would mean rewriting the model, training loop, dataset pipeline, and giving up the README's PyTorch-specific tutorial content (`pack_padded_sequence`, `ignore_index`, etc. — concepts that don't map 1:1 to MLX). MPS gives the M4 GPU speedup with a one-line device change.
