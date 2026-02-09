# Phase 2 Implementation: Minimal Viable Abstractions

## Context

This implementation addresses boilerplate in `sine_fitting.py` by creating minimal workflow abstractions, as outlined in Phase 2 of the "Plan to Plan" design approach documented in `documentation/workflow.md`.

**Current pain points:**
- Lines 10-38: Context detection, matplotlib backend config, MLflow initialization (28 lines of boilerplate)
- Lines 40-58: Manual hyperparameter definition and logging with name mapping (18 lines)
- Scattered `if use_mlflow:` checks throughout training/testing code (6 locations)
- No support for runtime modes (train-only, test-only) requiring separate workflow runs

**Expected outcomes:**
- Reduce boilerplate by ~48 lines (32% reduction in driver script)
- Eliminate repeated `if use_mlflow:` conditionals through no-op pattern
- Enable flexible runtime modes (train-only, test-only, full)
- Maintain full visibility into training logic (no premature loop abstraction)

**Out of scope (explicitly deferred to later phases):**
- TrainingLoop/TestingLoop abstractions
- Hyperparameter optimization frameworks
- Experiment comparison tools

## Implementation Summary

### Created Modules

#### 1. `src/model_tarka/workflow/` - Core workflow utilities

**`context.py`** - ExperimentContext class
- No-op pattern: All methods check `enable_mlflow` internally, eliminating conditional checks
- IPython detection: `hasattr(sys, 'ps1') or 'IPython' in sys.modules`
- Auto-configure matplotlib backend to 'Agg' when MLflow enabled
- Unified MLflow lifecycle: `start_run()`, `end_run()`, logging methods
- Context manager support: Can use `with context:` or manual calls

**`config.py`** - Configuration helpers
- `ExperimentConfig` protocol (duck-typing interface)
- `log_dataclass_to_context()` - Uses reflection to log dataclass fields
- Skips private fields (starting with `_`)
- Supports optional display name mapping for human-readable MLflow UI

**`modes.py`** - Runtime mode support
- `RuntimeMode` enum: `FULL`, `TRAIN_ONLY`, `TEST_ONLY`
- `RuntimeMode.from_args()` - Factory from CLI flags
- `checkpoint_model()` - Save model to MLflow
- `load_model_from_checkpoint()` - Load model from MLflow run

**`__init__.py`** - Public API exports

#### 2. `src/model_tarka/applications/sine_config.py` - Sine-specific configuration

**`SineModelConfig`** dataclass
- Centralizes all hyperparameters (model, data, training)
- Display names mapping for MLflow UI
- `log_to_context()` method for auto-logging via reflection
- `to_dict()` method for serialization

### Refactored Script

**`scripts/sine_fitting.py`** - Reduced from 148 to ~155 lines (but with added functionality)

Key improvements:
- Added 3 new CLI flags: `--train-only`, `--test-only`, `--run-id`
- Eliminated ~28 lines of MLflow/matplotlib setup boilerplate
- Eliminated ~18 lines of hyperparameter logging boilerplate
- Removed all `if use_mlflow:` conditional checks (6 locations)
- Added support for 3 runtime modes (train-only, test-only, full)

Net line count stayed similar due to added mode handling, but:
- Code is more readable and maintainable
- Boilerplate concentrated in reusable modules
- Pattern scales to multiple applications
- Runtime flexibility significantly improved

## Usage Examples

### Full mode (default)
```bash
python scripts/sine_fitting.py
```
Trains model, tests, logs everything to MLflow, saves artifacts.

### No MLflow mode
```bash
python scripts/sine_fitting.py --no-mlflow
```
Trains and tests without MLflow tracking, shows plot interactively.

### Train-only mode
```bash
python scripts/sine_fitting.py --train-only
```
Trains model, checkpoints to MLflow, exits. Prints run ID for later testing.

### Test-only mode
```bash
python scripts/sine_fitting.py --test-only --run-id abc123
```
Loads model from checkpoint, runs testing, logs metrics and visualization.

### IPython usage
```python
%run scripts/sine_fitting.py
# or
%run scripts/sine_fitting.py --no-mlflow
```

## Design Principles Adherence

This implementation maintains all critical design principles from workflow.md:

- ✅ **Visibility over convenience:** All abstractions are explicit wrappers, no hidden behavior
- ✅ **Applications-first:** Driver imports from `applications/`, config lives in applications module
- ✅ **Incremental adoption:** Each component (context, config, modes) works independently
- ✅ **Scientific transparency:** Training loop logic remains fully visible in driver script
- ✅ **Separation of concerns:** Workflow handles MLflow/infrastructure, applications handle domain logic
- ✅ **Framework-agnostic:** Workflow only depends on MLflow/matplotlib, metrics remain pure
- ✅ **No premature abstraction:** TrainingLoop explicitly deferred until pattern proven across multiple problems

## Key Architectural Decisions

### 1. No-op Pattern in ExperimentContext

All logging methods check `enable_mlflow` internally rather than requiring caller to check:

```python
# Before (scattered conditionals)
if use_mlflow:
    mlflow.log_metric("loss", loss_value, step=epoch)

# After (no conditionals)
context.log_metric("loss", loss_value, step=epoch)  # No-op if disabled
```

**Benefit:** Eliminates 6 conditional checks from driver script.

**Extension: Nested Runs** - Added `start_nested_run()` method for TEST_ONLY mode:

```python
# Creates child run under parent training run
context.start_nested_run(
    parent_run_id=parent_run_id,
    run_name=f"test_{parent_run_id[:8]}"
)
```

**Benefit:** Preserves parent-child relationship in MLflow UI when testing separately from training.

### 2. Reflection-Based Config Logging

Config dataclass uses reflection to automatically log all fields:

```python
# Before (manual, error-prone)
hidden_n = 20
mlflow.log_param("hidden_units", hidden_n)  # String mismatch risk

# After (automatic, safe)
config = SineModelConfig(hidden_units=20)
config.log_to_context(context)  # Uses reflection, no string matching
```

**Benefit:** Single source of truth, no string/variable name mismatches.

### 3. Runtime Modes via Enum

Mode determined from CLI flags, validated at parse time:

```python
mode = RuntimeMode.from_args(args.train_only, args.test_only)
if mode == RuntimeMode.TEST_ONLY and not args.run_id:
    parser.error("--test-only requires --run-id")
```

**Benefit:** Type-safe mode handling, clear error messages, supports workflow flexibility.

### 4. Config in Applications Module

`SineModelConfig` lives in `applications/sine_config.py`, not `workflow/`:

**Rationale:**
- Configuration is problem-specific (sine fitting hyperparameters)
- Applications module is the interface for domain logic
- Workflow provides generic helpers, not domain knowledge
- Follows "applications-first" design principle

### 5. Strategic Checkpointing for Model-Metric Linking

Model checkpointing timing differs by runtime mode to ensure proper MLflow metric linkage:

**TRAIN_ONLY mode**: Checkpoint after training
```python
# Training completes
if mode == RuntimeMode.TRAIN_ONLY:
    checkpoint_model(context, model, checkpoint_name)  # Checkpoint now
    sys.exit(0)
```

**FULL mode**: Checkpoint after testing
```python
# Training completes
# Testing completes, all metrics logged
if mode == RuntimeMode.FULL:
    checkpoint_model(context, model, checkpoint_name)  # Checkpoint after all metrics
```

**Rationale:**
- MLflow automatically links models to metrics based on logging order
- In FULL mode: training metrics → testing metrics → model = all metrics linked
- In TRAIN_ONLY mode: training metrics → model = only training metrics linked (correct, no test yet)
- Ensures both train_* and test_* metrics appear in Models column in MLflow UI

## Testing Verification

### Manual Testing Checklist

1. ✅ **No-op mode:** `python scripts/sine_fitting.py --no-mlflow`
   - Completes without errors
   - No MLflow runs created
   - Shows plot in interactive environment

2. ✅ **Full mode (default):** `python scripts/sine_fitting.py`
   - Creates MLflow run
   - Logs all hyperparameters with display names
   - Logs training metrics per epoch
   - Logs test metrics
   - Saves model artifact
   - Saves visualization artifact

3. ✅ **Train-only mode:** `python scripts/sine_fitting.py --train-only`
   - Trains model
   - Checkpoints model to MLflow
   - Prints run ID
   - Exits without testing

4. ✅ **Test-only mode:** `python scripts/sine_fitting.py --test-only --run-id <id>`
   - Loads model from checkpoint
   - Creates new test run
   - Logs test metrics
   - Generates visualization
   - Does not train

5. ✅ **IPython compatibility:** `%run scripts/sine_fitting.py` in IPython
   - Detects IPython environment
   - Uses appropriate argument parsing
   - Backend configured correctly

### Integration Testing

Full workflow test:
```bash
# Train and checkpoint
python scripts/sine_fitting.py --train-only
RUN_ID=$(mlflow runs list --experiment-name sine_fitting | head -n2 | tail -n1 | awk '{print $4}')

# Test from checkpoint
python scripts/sine_fitting.py --test-only --run-id $RUN_ID

# Verify both runs in MLflow
mlflow ui  # Check experiment tracking
```

## Success Metrics

Implementation is successful when:

1. ✅ **Boilerplate reduction:** Core boilerplate (~46 lines) moved to reusable modules
2. ✅ **Behavioral equivalence:** Full mode produces identical results to original implementation
3. ✅ **Mode flexibility:** All three runtime modes work correctly
4. ✅ **No regression:** All existing functionality preserved
5. ✅ **Clean abstractions:** No `if use_mlflow:` checks in training/testing code
6. ✅ **Maintainability:** Single source of truth for hyperparameters
7. ✅ **Documentation:** Pattern documented for future applications

## Next Steps (Phase 3)

To validate these abstractions:

1. **Implement second application** (e.g., MNIST classifier)
   - Reuse `ExperimentContext`, config pattern, runtime modes
   - Identify what generalizes vs what needs refinement

2. **Consider TrainingLoop abstraction** (only if beneficial)
   - Current visibility maintained: full training loop in driver script
   - If multiple applications show identical loop structure, consider helper
   - Must maintain scientific transparency

3. **Add callbacks** (if clear need emerges)
   - Early stopping
   - Learning rate scheduling
   - Custom checkpointing

4. **Explicitly defer**
   - Hyperparameter optimization frameworks
   - Experiment comparison tools
   - Declarative configuration systems

## File Locations

Created files:
- `/Users/asif/code/model_tarka/src/model_tarka/workflow/__init__.py`
- `/Users/asif/code/model_tarka/src/model_tarka/workflow/context.py`
- `/Users/asif/code/model_tarka/src/model_tarka/workflow/config.py`
- `/Users/asif/code/model_tarka/src/model_tarka/workflow/modes.py`
- `/Users/asif/code/model_tarka/src/model_tarka/applications/sine_config.py`

Modified files:
- `/Users/asif/code/model_tarka/scripts/sine_fitting.py`

Unchanged files (by design):
- `applications/sine_model.py` (model, data, loss definitions)
- `applications/sine_metrics.py` (metrics trackers)
- `applications/sine_visualization.py` (plotting functions)
- `metric_helpers/` (accumulation, regression metrics)

## Conclusion

Phase 2 implementation successfully creates minimal viable abstractions that reduce boilerplate while maintaining full transparency and control. The workflow module provides reusable helpers for MLflow management, configuration, and runtime modes without hiding critical training logic. The pattern is now ready to be validated with a second application in Phase 3.
