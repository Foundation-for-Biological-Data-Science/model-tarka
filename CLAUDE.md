# Claude Code Guidelines for model-tarka Project

## Project Overview
This is a PyTorch demo repository for building models on toy problems, currently focused on fitting a 3-layer MLP to a sine wave.

## Architecture Overview

### Streaming Analytics System
The project uses a **streaming metrics architecture** for efficient training and evaluation:

- **Streaming metrics**: Computed per-batch without storing data (MAE, MSE, RMSE, max_error)
- **Sampled metrics**: Minimal data sampling for visualization (configurable per use case)
- **Separation of concerns**: Metric definitions separate from accumulation logic
- **Performance**: ~4x faster than naive accumulation approach

Key design: `MetricsDefinition` classes specify what to compute, `MetricsAccumulator` executes the definitions.

See `documentation/streaming_analytics.md` for full architecture details.

## Important Directories

### Source Code
- `src/model_tarka/` - Main package containing models, datasets, and utilities
  - `workflow/` - Generic workflow utilities for experiment tracking
    - `context.py` - ExperimentContext (MLflow lifecycle, no-op pattern)
    - `config.py` - Configuration helpers (reflection-based logging)
    - `modes.py` - Runtime modes (train-only, test-only, full)
  - `metric_helpers/` - Generic metrics infrastructure
    - `metric_specs.py` - MetricsDefinition base class and StreamingMetricSpec
    - `regression_metrics.py` - Pure metric functions and RegressionMetricsDefinition
    - `accumulation.py` - Generic MetricsAccumulator (framework-agnostic)
  - `applications/` - Problem-specific implementations
    - `sine_model.py` - Sine fitting model and dataset
    - `sine_config.py` - SineModelConfig dataclass with auto-logging
    - `sine_metrics.py` - Sine-specific metrics definitions and trackers
    - `sine_visualization.py` - Sine plotting functions
- `scripts/` - Executable training and evaluation scripts
  - `sine_fitting.py` - Main training script with MLflow integration

### Documentation
- `documentation/` - Project documentation and design plans
  - `streaming_analytics.md` - Full architecture design with implementation guide
  - `workflow.md` - Workflow design analysis and phased approach
  - `workflow_phase2.md` - Phase 2 implementation: minimal viable abstractions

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
- Runtime modes: `--train-only`, `--test-only --run-id <id>`, or full (default)
- Current test coverage:
  - `tests/test_regression_metrics.py` - Tests pure metric functions
  - `tests/test_sine_visualization.py` - Tests visualization functions
  - Integration testing via `scripts/sine_fitting.py`

## Key Design Patterns

### Workflow System (Phase 2)

**Goal**: Reduce boilerplate while maintaining full visibility into training logic.

**Key abstractions**:

1. **ExperimentContext** - No-op pattern for MLflow lifecycle
   ```python
   from model_tarka.workflow import ExperimentContext

   context = ExperimentContext("experiment_name", enable_mlflow=True)
   context.start_run()
   context.log_param("learning_rate", 0.001)  # No-op if mlflow disabled
   context.log_metric("loss", loss_value, step=epoch)
   context.end_run()
   ```
   - Eliminates `if use_mlflow:` conditionals throughout code
   - Auto-configures matplotlib backend (Agg when MLflow enabled)
   - Detects IPython environment
   - Context manager support: `with context:` or manual calls

2. **Configuration dataclasses** - Reflection-based auto-logging
   ```python
   from model_tarka.applications.sine_config import SineModelConfig

   config = SineModelConfig(hidden_units=20, learning_rate=0.001)
   config.log_to_context(context)  # Logs all fields automatically
   ```
   - Single source of truth for hyperparameters
   - Display names mapping for human-readable MLflow UI
   - No string/variable name mismatches

3. **Runtime modes** - Flexible workflow execution
   ```bash
   python sine_fitting.py                     # Full (train + test)
   python sine_fitting.py --train-only        # Train + checkpoint
   python sine_fitting.py --test-only --run-id <id>  # Test from checkpoint
   ```
   - Train-only: Save checkpoint without testing (for long runs)
   - Test-only: Load checkpoint and evaluate (for re-evaluation)
   - Full: Complete workflow (default)

**Design principles**:
- **Visibility over convenience**: All abstractions are explicit wrappers
- **Applications-first**: Driver imports from applications/, not workflow/
- **No premature abstraction**: TrainingLoop deferred until proven across multiple problems

See `documentation/workflow.md` and `documentation/workflow_phase2.md` for full design details.

### Metrics System
1. **Define metrics externally**: Create `MetricsDefinition` subclass specifying:
   - Streaming metrics (computed per-batch)
   - Sampled fields (for visualization)
   - Sampling policy (last k samples, extreme values, etc.)

2. **Inject into accumulator**: Pass metrics definition to `MetricsAccumulator` on init

3. **Example**:
   ```python
   # Training: no sampling, streaming only
   metrics_def = SineTrainingMetrics()  # sample_fields=[]
   tracker = SineTrainingMetricsTracker()

   # Testing: with sampling for visualization
   metrics_def = SineTestingMetrics()  # sample_fields=['x', 'y_true', 'y_pred']
   tracker = SineTestingMetricsTracker(sample_size=5)
   ```

### API Conventions
- Training scripts convert PyTorch tensors to NumPy explicitly: `x.numpy()`, `out.detach().numpy()`
- Metric functions accept NumPy arrays (framework-agnostic)
- Sine-specific trackers use signature: `add_batch(x, y_true, y_pred, loss)`
  - Note: Incompatible override from parent (uses `# pyright: ignore` - see streaming_analytics.md)
