# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> Note: the parent `/Users/gcp/Projects/Nomad/CLAUDE.md` documents an unrelated multi-project workspace (Nomad RPG platform). This directory is a standalone repo ([gcp0703/DnD-name-generator](https://github.com/gcp0703/DnD-name-generator), a neural-network character-name generator) with its own remote and its own history; the Nomad root `.gitignore` excludes it. Ignore the parent file's ports, services, and architecture when working here. The live name generator for Nomad is the sibling `NomadNames` library.
>
> **Keep the phrase "unrelated multi-project workspace" above verbatim.** `Nomad/Docs/scripts/lint_docs.py` greps this file for it (`STANDALONE_MARKER`, two call sites) and uses it to exclude this repo from the workspace lint — its docs and its venv are not Nomad's to police. Rewording that sentence turns the lint back on and it starts reporting this repo's own placeholders as defects.
>
> **It is not fully decoupled, and the exception is one-directional.** This repo imports nothing from Nomad (`git grep -nE "nomad_|NomadNames|from nomad"` matches only this file). But **one Nomad module reads this repo's files at runtime**: `MapViewer/backend/services/tiefling_names.py` resolves `NomadNameGen/data/tiefling_{male,female}.txt` at module load and today loads 324 + 355 names from them. Its docstring calls the pool "vendored", which it is not — the files are read live from here. So renaming, moving or restructuring `data/` breaks MapViewer's tiefling names **silently**: `_load_pool` logs a warning and returns `[]`, and the namer falls back to the dragonborn alias, which is the exact "scaly warrior instead of infernal" bug that module was written to remove. Found 2026-08-09; the sentence this replaces claimed nothing in the workspace used this repo at all.

## Project Rule — No Unapproved Architecture Deviations

The existing architecture is authoritative. Any deviation from established patterns, layers, or boundaries — the repository/service layering, world-state derivation ownership, coordinate and unit conventions, documented tech and testing approaches, and cross-repo contracts — MUST be approved before implementation. State the deviation, the reason, and the alternatives, then get explicit sign-off. When unsure whether something is a deviation, treat it as one and ask.

## Project overview

Character-level LSTM that generates D&D character names conditioned on race and gender. Educational PyTorch project — the point is to demonstrate variable-length sequence handling (padding, packing, `ignore_index` loss), not to be a production name service. See `README.md` for the project's narrative explanation.

## Common commands

Training (writes checkpoints to `./models/` and loss to `train_loss.log`):

```bash
python train.py -t layer -e 300 -bs 128 -hs 128 -lr 0.0001    # defaults to -d mps (Apple Silicon GPU)
python train.py -d cuda                 # NVIDIA GPU
python train.py -d cpu                  # CPU fallback
python train.py -t cell                 # alternative LSTMCell-based model
```

Generating names from a trained checkpoint:

```bash
python generator.py -mp ./models/rnn_layer_epoch_100.pt
```

Note: `generator.py`'s `__main__` ignores `-mp` and hardcodes `./models/rnn_layer_epoch_100.pt`. To sample programmatically, import `RNNLayerGenerator` and call `.sample(letter, race, gender)` or `.generate(num_samples)`.

Evaluation notebook: `notebooks/evaluation.ipynb` (dataset stats, training, sample comparison against nearest dataset names).

No test suite, linter config, or `requirements.txt`. Dependencies are `torch`, `torchvision` (used only for `Compose`), and `numpy`.

## Architecture

Data flow: `data/{race}_{gender}.txt` → `DnDCharacterNameDataset` → `DataLoader` with `collate_fn` → `RNNCellModel` or `RNNLayerModel` → `Generator` for sampling.

**Input encoding.** Each timestep's input is the concatenation of three one-hot vectors: the current character, the race, and the gender. So `input_size = vocab.size + races.size + genders.size`. Race and gender are repeated at every timestep — they're not just an initial condition. The vocabulary uses `string.ascii_letters + '-'` with the end-of-name character `.` mapped to index `0`.

**The two model variants are intentional.**
- `RNNCellModel` uses `nn.LSTMCell` and the training loop iterates over timesteps in Python, accumulating loss per step. Slower but conceptually transparent.
- `RNNLayerModel` uses `nn.LSTM` with `pack_padded_sequence` / `pad_packed_sequence` for variable-length sequences in one forward pass. Faster and the recommended variant (`-t layer` is default).

Both are paired via `TrainerFactory` (`"cell"` ↔ `RNNCellTrainer`, `"layer"` ↔ `RNNLayerTrainer`). `Trainer` is an abstract base — subclasses must implement `init_dataset/init_loader/init_model/init_criterion/init_optimizer`.

**Variable-length sequence handling — the load-bearing detail.** `collate_fn` sorts the batch by descending length (required by `pack_padded_sequence`), pads inputs with `0`, and pads **targets with `-1`**. The loss is `nn.CrossEntropyLoss(ignore_index=-1)` so padded timesteps don't contribute. Tensors throughout are `[T, B, *]` (time-first), not batch-first — be careful if mixing with code that assumes `batch_first=True`.

**Sampling.** Generators draw from `OneHotCategorical(logits=output)` then `argmax` (equivalent to multinomial sampling). Stop on `.` or `max_len` (default 50). For `RNNLayerGenerator`, each step is a length-1 packed sequence — slow but reuses the training-time forward pass.

**Persistence.** `utils.save_model` / `load_model` use `torch.save(model)` (whole-object pickle, not `state_dict`). This means loading requires the model class to be importable at the same path — moving or renaming `model.py` will break existing checkpoints.

## Gotchas

- `train.py`'s argparse defaults (`epochs=300`, `lr=0.0001`, `batch_size=128`, `hidden_size=128`) differ from the `RNNCellTrainer`/`RNNLayerTrainer` constructor defaults (`epochs=50`, `lr=0.0005`, `batch_size=512`). The CLI defaults win when running `python train.py`.
- `argparse` returns strings for `--epochs`/`--batch_size`/etc. They're passed through to the trainer, which mostly works because PyTorch coerces them, but be aware if adding arithmetic on these args.
- `device='mps'` is the default (Apple Silicon GPU). Pass `-d cuda` on NVIDIA or `-d cpu` to force CPU.
- `load_model` uses `map_location=device`, so checkpoints trained on one backend (mps/cuda/cpu) can be loaded on another.
- `data.py:33` uses `name is not ""` (identity comparison) — a CPython quirk that happens to work for short interned strings. Don't "fix" without checking it still filters empty lines correctly.
- Checkpoints are saved at epochs 1, 5, 10, 15, and every 25 thereafter (`RNNLayerTrainer` uses `(epoch+1) % 25`, `RNNCellTrainer` uses `epoch % 25` — slightly different cadence).
