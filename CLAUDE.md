# Claude Code Guidelines for model-tarka Project

## Project Overview
This is a PyTorch demo repository for building models on toy problems, currently focused on fitting a 3-layer MLP to a sine wave.

## Important Directories

### Source Code
- `src/model_tarka/` - Main package containing models, datasets, and utilities
- `scripts/` - Executable training and evaluation scripts

### Documentation
- `documentation/` - Project documentation and design plans

### Generated/Temporary Files
- `mlruns/` - **DO NOT INVESTIGATE** - MLFlow tracking directory for experiment logs
  - This directory contains auto-generated experiment tracking data
  - Exploring this wastes tokens and provides no useful code context
  - All relevant metrics are logged via MLFlow UI, not file inspection

### Other
- `.venv/` - Virtual environment (ignore)
- `__pycache__/`, `*.egg-info` - Build artifacts (ignore)

## Coding Conventions
- Follow standard Python conventions (PEP 8)
- Use type hints where appropriate
- Prefer simple, readable implementations over complex optimizations
- Keep training logic separate from model/dataset definitions

## Testing
- Scripts should be runnable via `python scripts/<script>.py`
- Scripts should support IPython `%run` command
- Use `--no-mlflow` flag for quick iteration without experiment tracking
