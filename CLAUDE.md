# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Neural network study scripts using TensorFlow and Keras 3. The README, plot labels, commit messages and most code comments are in Portuguese. Follow the existing language in README and user-facing strings.

## Commands

Dependencies are managed with uv (Python 3.14, see `.python-version`).

```bash
uv sync                # CPU install
uv sync --extra gpu    # with CUDA libraries (~5 GB); a later `uv sync` without the flag removes them

# Run one script end to end without opening plot windows
MPLBACKEND=Agg uv run python scripts/tf-keras-housing.py
```

No build step, test suite or linter is configured. Verification consists of running the affected script.

## Structure

Each file in `scripts/` is an independent study with no shared modules. The scripts are divided into `# %%` cells and are meant to be run cell by cell in the VS Code interactive window (`ipykernel`).

- Bare expressions at the end of a cell (for example, a rounded DataFrame of metrics) are intentional notebook output. They print nothing when the file is run as a plain script.
- Each script prints the detected device (GPU or CPU) at startup and must keep working without a GPU.
- Datasets are downloaded on first run (`keras.datasets`, `sklearn.datasets`).
- Seeds are fixed (`keras.utils.set_random_seed(42)`; `random_state=42` for splits).

## README results

`README.md` reports each script's architecture, parameter count, hyperparameters, metrics, sample predictions and figures (stored in `image/README/`), plus written analysis of them. The figures and tables of each study come from a single execution. A change that affects training requires updating all of these together for that study.
