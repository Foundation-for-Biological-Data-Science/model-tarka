# Module Dependency Map

**Document Version:** 1.0
**Last Updated:** 2026-02-08

## Overview

This document describes the dependency relationships among modules within the `model_tarka` package. Understanding these dependencies is crucial for maintaining clean architecture, avoiding circular dependencies, and creating new applications that follow established patterns.

## Purpose

This dependency map helps developers:
- Understand how modules are organized and relate to each other
- Know which modules depend on which (dependency direction)
- Verify the architecture follows clean dependency principles
- Identify coupling points between modules
- Create new applications following the established pattern

---

## Package Structure

The `model_tarka` package consists of three main modules:

1. **workflow/** - Generic workflow abstractions (MLflow, checkpointing, runtime modes, runner)
2. **metric_helpers/** - Generic metrics infrastructure (framework-agnostic)
3. **applications/** - Problem-specific implementations (e.g., sine_lookup)

---

## High-Level Dependency Structure

```
┌─────────────────────────────────────────────┐
│         model_tarka Package                 │
└─────────────────────────────────────────────┘
                    │
      ┌─────────────┼─────────────┐
      ▼             ▼             ▼
  workflow/   metric_helpers/   applications/
  (generic)     (generic)      (specific)
      ↑             ↑              │
      └─────────────┴──────────────┘
        Applications use both
```

**Key Architectural Principle:**
Applications depend on generic modules (`workflow` and `metric_helpers`), but generic modules are independent of each other and of applications. This creates a clean layered architecture.

### Dependency Direction

✅ **Allowed:**
- `applications` → `workflow` (applications use workflow for orchestration)
- `applications` → `metric_helpers` (applications use metrics for tracking)

❌ **Not Allowed:**
- `workflow` → `applications` (no reverse dependency)
- `metric_helpers` → `applications` (no reverse dependency)
- `workflow` ↔ `metric_helpers` (independent of each other)

---

## Module Overview

| Module | Purpose | Depends On | External Deps | Exports |
|--------|---------|------------|---------------|---------|
| **workflow/** | Generic workflow orchestration (MLflow, checkpointing, runtime modes) | None (self-contained) | mlflow, torch, matplotlib | ExperimentContext, RuntimeMode, SupervisedWorkflowRunner, checkpoint utilities |
| **metric_helpers/** | Framework-agnostic metrics computation and accumulation | None (self-contained) | numpy | Currently empty (trackers imported directly) |
| **applications/sine_lookup/** | Sine wave fitting implementation | workflow, metric_helpers | torch, numpy, matplotlib | setup_sine_workflow |

---

## Detailed Module Dependencies

### 1. workflow/ (Generic Workflow Abstractions)

**Purpose:** Provides reusable components for experiment tracking, checkpointing, and workflow orchestration.

**Files and Dependencies:**

| File | Internal Dependencies | Provides | External Dependencies |
|------|----------------------|----------|----------------------|
| `context.py` | None | ExperimentContext | mlflow, torch, matplotlib, sys |
| `config.py` | None | ExperimentConfig, log_dataclass_to_context | dataclasses, typing |
| `modes.py` | None | RuntimeMode, checkpoint_model, load_model_from_checkpoint | mlflow, torch, enum |
| `runner.py` | context.py, modes.py | SupervisedWorkflowRunner | typing, pathlib, sys |

**Exports (via `__init__.py`):**
```python
from .context import ExperimentContext
from .modes import RuntimeMode, checkpoint_model, load_model_from_checkpoint
from .config import ExperimentConfig, log_dataclass_to_context
from .runner import SupervisedWorkflowRunner
```

**Dependency Graph (within workflow/):**
```
context.py → (no deps)
config.py → (no deps)
modes.py → (no deps)
runner.py → context.py, modes.py
```

---

### 2. metric_helpers/ (Generic Metrics Infrastructure)

**Purpose:** Provides framework-agnostic metrics computation and accumulation. Only depends on numpy for maximum portability.

**Files and Dependencies:**

| File | Internal Dependencies | Provides | External Dependencies |
|------|----------------------|----------|----------------------|
| `metric_specs.py` | None | MetricsDefinition, StreamingMetricSpec | typing, dataclasses, numpy |
| `regression_metrics.py` | metric_specs.py | RegressionMetricsDefinition, compute_mae, compute_mse, compute_rmse, compute_max_error | numpy, typing, dataclasses |
| `accumulation.py` | metric_specs.py | MetricsAccumulator, TrainingMetricsTracker, TestingMetricsTracker | typing, numpy |

**Exports (via `__init__.py`):**
Currently empty. Consider adding:
```python
# Potential future exports for cleaner API
from .metric_specs import MetricsDefinition, StreamingMetricSpec
from .regression_metrics import RegressionMetricsDefinition
from .accumulation import MetricsAccumulator, TrainingMetricsTracker, TestingMetricsTracker
```

**Dependency Graph (within metric_helpers/):**
```
metric_specs.py → (no deps)
regression_metrics.py → metric_specs.py
accumulation.py → metric_specs.py
```

---

### 3. applications/sine_lookup/ (Application-Specific Implementation)

**Purpose:** Implements sine wave fitting using PyTorch, demonstrating how to build an application using the generic workflow and metrics modules.

**Files and Dependencies:**

| File | Internal Dependencies | Provides | External Dependencies |
|------|----------------------|----------|----------------------|
| `model.py` | config.py (local) | SineModel, sineLoss | torch |
| `data.py` | None | SineData | torch, numpy |
| `config.py` | workflow.config | SineModelConfig | dataclasses, workflow |
| `metrics.py` | metric_helpers.* | SineTrainingMetricsTracker, SineTestingMetricsTracker | metric_helpers |
| `visualization.py` | None | create_sine_prediction_plot | matplotlib, numpy |
| `generate_runner.py` | workflow.runner, local modules | setup_sine_workflow | torch, workflow, local modules |

**Exports (via `__init__.py`):**
```python
from .generate_runner import setup_sine_workflow

__all__ = ['setup_sine_workflow']
```

**Dependency Graph (within sine_lookup/):**
```
model.py → config.py (local)
data.py → (no internal deps)
config.py → workflow.config
metrics.py → metric_helpers.accumulation, metric_helpers.regression_metrics
visualization.py → (no internal deps)
generate_runner.py → workflow.runner + all local modules
```

**Cross-Module Dependencies:**
```
sine_lookup/config.py → workflow.config
sine_lookup/metrics.py → metric_helpers.accumulation
sine_lookup/metrics.py → metric_helpers.regression_metrics
sine_lookup/generate_runner.py → workflow.runner
```

---

## Design Principles

The module dependency structure follows these architectural principles:

### 1. ✅ Clean Layered Architecture

Generic modules (`workflow`, `metric_helpers`) provide reusable infrastructure. Applications build on top of these generic modules without creating reverse dependencies.

**Benefit:** Generic modules can evolve independently and be reused across multiple applications.

### 2. ✅ No Circular Dependencies

The dependency graph is strictly acyclic. No module depends on modules that depend on it.

**Benefit:** Eliminates import cycles, makes the codebase easier to understand, and simplifies testing.

### 3. ✅ Separation of Concerns

Each module has a clear, focused responsibility:
- **workflow**: Orchestration and experiment tracking
- **metric_helpers**: Computation and accumulation of metrics
- **applications**: Domain-specific problem solving

**Benefit:** Changes to one concern don't ripple through unrelated modules.

### 4. ✅ Minimal Coupling

The two generic modules (`workflow` and `metric_helpers`) are independent of each other. They can be used together or separately.

**Benefit:** Maximum flexibility and reusability.

### 5. ✅ Framework Independence

The `metric_helpers` module only depends on numpy, making it framework-agnostic. It could be used with PyTorch, TensorFlow, JAX, or any other ML framework.

**Benefit:** Broader applicability and easier testing.

---

## Creating New Applications

When creating a new application (e.g., `applications/mnist/`), follow these dependency guidelines:

### ✅ Do:

1. **Import from generic modules**
   ```python
   from model_tarka.workflow import SupervisedWorkflowRunner, RuntimeMode
   from model_tarka.metric_helpers.accumulation import MetricsAccumulator
   ```

2. **Follow the established pattern**
   - Study `applications/sine_lookup/` as a reference
   - Create the same file structure: model.py, data.py, config.py, metrics.py, visualization.py, generate_runner.py
   - Export `setup_*_workflow` from `__init__.py`

3. **Depend on generic modules**
   ```python
   # applications/mnist/config.py
   from model_tarka.workflow.config import log_dataclass_to_context

   # applications/mnist/metrics.py
   from model_tarka.metric_helpers.accumulation import TrainingMetricsTracker

   # applications/mnist/generate_runner.py
   from model_tarka.workflow import SupervisedWorkflowRunner
   ```

### ❌ Don't:

1. **Create reverse dependencies**
   ```python
   # WRONG: workflow importing from applications
   # workflow/runner.py
   from model_tarka.applications.mnist import MnistModel  # ❌ NO!
   ```

2. **Make generic modules depend on each other**
   ```python
   # WRONG: workflow importing from metric_helpers
   # workflow/context.py
   from model_tarka.metric_helpers.accumulation import MetricsAccumulator  # ❌ NO!
   ```

3. **Bypass the public API**
   ```python
   # WRONG: importing internal implementation details
   from model_tarka.workflow.context import _configure_matplotlib_backend  # ❌ NO!

   # RIGHT: use public API
   from model_tarka.workflow import ExperimentContext  # ✅ YES!
   ```

---

## Verification Checklist

Use this checklist to verify new code follows the dependency principles:

- [ ] Applications only import from `workflow` and `metric_helpers`
- [ ] Generic modules (`workflow`, `metric_helpers`) don't import from `applications`
- [ ] `workflow` and `metric_helpers` don't import from each other
- [ ] All imports use public APIs (from `__init__.py` exports)
- [ ] No circular dependencies introduced
- [ ] New application follows the pattern in `sine_lookup/`

---

## Dependency Visualization Tools

To visualize the current dependency structure, you can use:

### Python Import Graph
```bash
# Install pydeps
pip install pydeps

# Generate dependency graph
pydeps src/model_tarka --max-bacon=2 -o dependency_graph.png
```

### Manual Verification
```bash
# Find all imports within model_tarka
cd src/model_tarka
grep -r "from model_tarka" . | grep -v "__pycache__"
```

---

## Related Documentation

- **Architecture Overview**: See CLAUDE.md → Architecture Overview
- **Streaming Analytics**: See `documentation/streaming_analytics.md`
- **Workflow System**: See CLAUDE.md → Key Design Patterns → Workflow System
- **Creating Applications**: See CLAUDE.md → Creating a new application

---

## Maintenance Notes

This document should be updated when:
- New modules are added to the package
- Dependency relationships change
- New architectural patterns are established
- Public APIs are modified

**Last Reviewed:** 2026-02-08
**Reviewer:** Claude Code (automated documentation generation)
