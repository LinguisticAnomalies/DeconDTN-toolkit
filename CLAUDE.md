# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Test Commands

```bash
# Install in editable mode (recommended for development)
uv pip install -e .

# Run all tests
just test

# Run a specific test file
just test tests/models/test_algorithms.py

# Run linting with ruff
uv run ruff check . --fix

# Format code
uv run ruff format .

# Type checking with ty
just type-check

# Run QA (format + lint + type check + test)
just qa

# Build package
just build

# Run tests with coverage
just coverage
```

Note: `uv` is the recommended package manager. All commands use Python 3.11 by default (see `justfile` for version options).

## Code Architecture

DeconDTN Toolkit addresses **provenance shift** in text classification — when a model learns to recognize data source rather than relevant features. The codebase is built on PyTorch and HuggingFace transformers.

### Core Components

**`trainer.py`** — Main training entry point
- `TrainConfig`: Configuration dataclass with defaults for dataset, algorithm, model, seeds, and training hyperparameters
- `Trainer`: Orchestrates data splitting, algorithm initialization, training loop, evaluation, and checkpointing

**`algorithms.py`** — Algorithm implementations (20+ algorithms)
- Base `Algorithm` class defines `update()` and `predict()` interface
- Algorithms inherit from `ERM` (Empirical Risk Minimization) or directly from `Algorithm` when they have different architectures
- Key algorithms: ERM, DANN, CDANN, IRM, GroupDRO, Fish, Mixup, CAD, CondCAD, MMD, CORAL, LISA, LfF, JTT, DFR, Backdoor, DualFilter, TAPER, DAPPER
- Algorithms requiring two-stage training (JTT, DFR, DualFilter, TAPER, DAPPER) use `first_stage_step_frac` hyperparameter to determine when to switch stages

**`datasets.py`** — Dataset implementations
- `ProvenancShiftDataset` is the base class; all datasets inherit from it
- Key property: `alpha` computes P(Y=i|Z=j)/P(Y=i|Z!=j) — the confounding strength measure
- `alpha_split()` method creates train/val/test splits, optionally with controlled alpha values for evaluation
- Available datasets: SHAC, HateSpeech, Amazon_Reviews_2018, CivilComments, MultiNLI, MIMIC_III_SubpopBench

**`networks.py`** — Neural network architectures
- `Featurizer`: BERT-based text encoder (wraps HuggingFace transformers)
- `Classifier`: MLP classifier head
- `MLP`: Generic multi-layer perceptron
- `WholeFish`: Special architecture for Fish algorithm

**`hparams_registry.py`** — Hyperparameter grids
- `default_hparams(algorithm, dataset)`: Returns default hyperparameters
- `random_hparams(algorithm, dataset, seed)`: Returns randomized hyperparameters for hyperparameter sweeps

### Data Flow

1. Dataset is instantiated and optionally split via `alpha_split()` with controlled confounding strength
2. Training data is grouped by domain (attribute), creating one `TextDataset` per domain
3. Algorithm is instantiated with input shape, number of classes, number of domains, and hyperparameters
4. Training loop iterates over minibatches from all domains, calling `algorithm.update(minibatches)`
5. Evaluation runs on train/val/test splits at `checkpoint_freq` intervals
6. Model selection uses early stopping on validation metrics (`es_criteria`: IIDMicroAccuracy or IIDWorstAccuracy)

### Key Hyperparameters

- `alpha_train`, `alpha_test`: Control confounding strength in training/test environments
- `pz`, `py`: Marginal probabilities for attribute and label
- `first_stage_step_frac`: Fraction of training steps for first stage (two-stage algorithms)
- `n_test_env`: Number of different test environments to evaluate

### Algorithm-Specific Notes

- **DualFilter, TAPER, DAPPER**: Two-stage algorithms. First stage trains for attribute prediction, second stage for label prediction. The `predict()` method routes to the correct stage based on current step.
- **Backdoor**: Uses frozen featurizer with trainable domain embeddings; requires `pz` hyperparameter
- **DANN/CDANN**: Domain adversarial training with discriminator network; uses different lr for discriminator and generator
- **Fish**: Meta-learning algorithm that maintains inner and outer network copies

## Project Structure

```
src/decon_dtn_toolkit/
├── __init__.py
├── __main__.py          # CLI entry point
├── algorithms.py        # All algorithm implementations
├── datasets.py          # Dataset classes
├── hparams_registry.py  # Hyperparameter configs
├── networks.py          # NN architectures (Featurizer, Classifier)
├── trainer.py           # TrainConfig and Trainer
└── utils/
    ├── alg_utils.py     # Algorithm utilities (ParamDict, random_pairs, etc.)
    ├── data_utils.py    # Data splitting and alpha computation
    ├── misc.py          # Tee (output redirection), random utilities
    └── train_utils.py   # TextDataset, DataLoader wrappers, evaluation
```