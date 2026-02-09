# IPython Usage Guide

**Document Version:** 1.0
**Last Updated:** 2026-02-08

## Overview

This guide covers using model_tarka workflows from IPython/Jupyter environments. The package is designed to work seamlessly in both script and interactive contexts.

## Quick Start

### Recommended: Direct Import (No Script Needed)

The preferred way to use workflows from IPython is to import and configure directly:

```python
# Start IPython in project directory
cd /Users/asif/code/model_tarka
.venv/bin/ipython

# Import and run
from model_tarka.applications.sine_lookup import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig
from model_tarka.workflow import RuntimeMode

config = SineModelConfig(n_epochs=10, learning_rate=0.001)
runner = setup_sine_workflow(config, enable_mlflow=False)
runner.run(RuntimeMode.FULL)
```

## Common Usage Patterns

### Quick Experiment (No MLflow)

```python
from model_tarka.applications.sine_lookup import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig
from model_tarka.workflow import RuntimeMode

config = SineModelConfig(n_epochs=5)
runner = setup_sine_workflow(config, enable_mlflow=False)
runner.run(RuntimeMode.FULL)
```

### With MLflow Logging

```python
config = SineModelConfig(n_epochs=10, learning_rate=0.001)
runner = setup_sine_workflow(config, enable_mlflow=True)
runner.run(RuntimeMode.FULL)
```

### Train-Only Mode (Save Checkpoint)

```python
config = SineModelConfig(n_epochs=100)
runner = setup_sine_workflow(config, enable_mlflow=True)
runner.run(RuntimeMode.TRAIN_ONLY)

# Note the run_id from the output for later testing
```

### Test-Only Mode (Load from Checkpoint)

```python
config = SineModelConfig()  # Config must match training
runner = setup_sine_workflow(config, enable_mlflow=True)
runner.run(RuntimeMode.TEST_ONLY, run_id="abc123...")
```

### Inspect Configuration Before Running

```python
config = SineModelConfig(n_epochs=10, hidden_units=50)
runner = setup_sine_workflow(config, enable_mlflow=False)

# Inspect before running
print(f"Epochs: {runner.config.n_epochs}")
print(f"Hidden units: {runner.config.hidden_units}")
print(f"Experiment: {runner.experiment_name}")

# Run when ready
runner.run(RuntimeMode.FULL)
```

## Alternative: Using %run (Legacy)

Scripts can also be executed with `%run`:

```python
%run scripts/sine_fitting.py --no-mlflow
%run scripts/sine_fitting.py --train-only
%run scripts/sine_fitting.py --test-only --run-id abc123
```

**Note on %run behavior:**
- Module state persists between runs (matplotlib backend, MLflow state, imports)
- For clean state, restart kernel: `%reset` or restart IPython
- Scripts include cleanup logic but kernel restart guarantees clean state

## Environment Detection

The workflow system automatically detects IPython environments and adjusts behavior:
- Disables MLflow UI auto-opening in IPython (prints URL instead)
- Properly handles matplotlib backend configuration
- Detection logic: `hasattr(sys, 'ps1') or 'IPython' in sys.modules`

## Tips

1. **Use direct imports over scripts** - More flexible and Pythonic
2. **Disable MLflow for quick iterations** - Set `enable_mlflow=False`
3. **Inspect before running** - Check `runner.config` and `runner.experiment_name`
4. **Save configurations** - Create multiple config objects for different experiments
5. **Restart kernel for clean state** - When needed, use `%reset` or restart IPython

## Example Session

```python
# Full workflow from scratch
from model_tarka.applications.sine_lookup import setup_sine_workflow
from model_tarka.applications.sine_lookup.config import SineModelConfig
from model_tarka.workflow import RuntimeMode

# Quick test (5 epochs, no MLflow)
config_test = SineModelConfig(n_epochs=5)
runner = setup_sine_workflow(config_test, enable_mlflow=False)
runner.run(RuntimeMode.FULL)

# Full training (100 epochs, with MLflow)
config_full = SineModelConfig(n_epochs=100, learning_rate=0.001)
runner = setup_sine_workflow(config_full, enable_mlflow=True)
runner.run(RuntimeMode.FULL)

# Experiment with different architectures
config_wide = SineModelConfig(n_epochs=50, hidden_units=100)
runner = setup_sine_workflow(config_wide, enable_mlflow=True)
runner.run(RuntimeMode.FULL)
```

## Related Documentation

- **Workflow System**: See `documentation/workflow_phase2.md`
- **Creating Applications**: See `documentation/module_dependencies.md`
- **Runtime Modes**: See `documentation/workflow_phase2.md`
