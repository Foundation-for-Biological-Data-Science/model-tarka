# Claude Code Guidelines for model-tarka

## Project Overview

PyTorch demo repository for building supervised learning models on toy problems. Includes examples for both regression (sine wave fitting) and classification (MNIST digit recognition).

**Architecture:** Clean layered design with generic workflow/metrics modules and specific application implementations.

## Key Directories

```
src/model_tarka/
├── workflow/          # Generic: MLflow, checkpointing, runtime modes
├── metric_helpers/    # Generic: Framework-agnostic metrics
└── applications/      # Specific: Problem implementations
    └── sine_lookup/   # Sine wave fitting demo

scripts/               # Lightweight CLI wrappers (~60 lines each)
documentation/         # Architecture docs (see below)
tests/                 # Unit tests
```

## Module Structure

**Dependency rule:** Applications depend on generic modules, never the reverse.

```
applications/ → workflow/     (for orchestration)
applications/ → metric_helpers/  (for metrics)
workflow/ ⊥ metric_helpers/   (independent)
```

Each application exports a `setup_*_workflow()` function:
```python
from model_tarka.applications.sine_lookup import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig
from model_tarka.workflow import RuntimeMode

config = SineModelConfig(n_epochs=10)
runner = setup_sine_workflow(config, enable_mlflow=False)
runner.run(RuntimeMode.FULL)
```

## Quick Reference

### Import Patterns

```python
# Workflow
from model_tarka.workflow import (
    ExperimentContext, RuntimeMode, SupervisedWorkflowRunner,
    checkpoint_model, load_model_from_checkpoint
)

# Metrics
from model_tarka.metric_helpers.regression_metrics import compute_mae, compute_mse
from model_tarka.metric_helpers.accumulation import MetricsAccumulator

# Applications
from model_tarka.applications.sine_lookup import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig
```

### Runtime Modes

```bash
python scripts/sine_fitting.py                      # FULL: train + test
python scripts/sine_fitting.py --train-only         # Train + checkpoint
python scripts/sine_fitting.py --test-only --run-id <id>  # Test from checkpoint
python scripts/sine_fitting.py --no-mlflow          # No experiment tracking
```

### Testing

```bash
.venv/bin/python -m pytest tests/ -v
```

## Coding Conventions

- Follow PEP 8
- Type hints encouraged
- Framework-agnostic metrics (accept NumPy arrays)
- Convert PyTorch tensors to NumPy explicitly: `tensor.numpy()`, `tensor.detach().numpy()`
- Prefer editing existing files over creating new ones
- No emojis unless requested

## Creating New Applications

1. Copy `applications/sine_lookup/` as template
2. Implement: `model.py`, `data.py`, `config.py`, `metrics.py`, `visualization.py`
3. Create `generate_runner.py` with `setup_*_workflow()` function
4. Export setup function from `__init__.py`
5. (Optional) Create CLI script in `scripts/`

See `documentation/module_dependencies.md` for detailed guidance.

## Documentation

**For detailed information, consult:**

- **`documentation/module_dependencies.md`** - Module structure, dependencies, creating applications
- **`documentation/streaming_analytics.md`** - Metrics architecture design
- **`documentation/workflow_phase2.md`** - Workflow system implementation details
- **`documentation/ipython_usage.md`** - IPython/Jupyter usage patterns

## Important Notes

- **DO NOT investigate `mlruns/`** - MLflow auto-generated directory, wastes context
- All abstractions are explicit wrappers - visibility over convenience
- Scripts are optional - workflows can be imported and used programmatically
- Generic modules (`workflow/`, `metric_helpers/`) are independent and framework-agnostic
