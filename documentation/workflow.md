# Model Development Workflow Design

## Overview

This document analyzes the current workflow in `sine_fitting.py` and proposes patterns for structuring model development scripts across different phases of the ML lifecycle.

**Key insight**: The driver script is where complexity naturally lives, but strategic abstractions can reduce boilerplate while maintaining flexibility for different development phases.

## Current Workflow: Sine Fitting Example

### Concrete Flow (scripts/sine_fitting.py)

The current script implements a complete train-test workflow with MLflow integration:

```
┌─────────────────────────────────────────────────────────────┐
│ Phase 1: Context Detection & Configuration                  │
├─────────────────────────────────────────────────────────────┤
│ 1. Parse command-line args (--no-mlflow)                   │
│ 2. Detect launch context (IPython vs shell)                │
│ 3. Configure matplotlib backend (Agg for MLflow, default    │
│    for interactive)                                         │
│ 4. Initialize MLflow connection (file-based tracking)       │
│ 5. Start MLflow run (if enabled)                           │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Phase 2: Experiment Setup                                   │
├─────────────────────────────────────────────────────────────┤
│ 6. Define hyperparameters (hidden_n, lr, batch_size, etc.) │
│ 7. Log hyperparameters to MLflow                           │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Phase 3: Model & Data Initialization                        │
├─────────────────────────────────────────────────────────────┤
│ 8. Instantiate model (from application module)             │
│ 9. Create datasets (train & test)                          │
│ 10. Define loss function                                    │
│ 11. Create optimizer                                        │
│ 12. Create data loader                                      │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Phase 4: Training Loop                                      │
├─────────────────────────────────────────────────────────────┤
│ 13. Create training metrics tracker                         │
│ 14. For each epoch:                                         │
│     a. For each batch:                                      │
│        - Forward pass                                       │
│        - Compute loss                                       │
│        - Track metrics (x, y_true, y_pred, loss)           │
│        - Backward pass & optimize                           │
│     b. Get epoch summary                                    │
│     c. Log metrics to MLflow (if enabled)                  │
│     d. Reset tracker                                        │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Phase 5: Testing & Evaluation                               │
├─────────────────────────────────────────────────────────────┤
│ 15. Create testing metrics tracker (with sampling)          │
│ 16. Run test batches                                        │
│ 17. Get test summary                                        │
│ 18. Log test metrics to MLflow (if enabled)                │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│ Phase 6: Visualization & Artifacts                          │
├─────────────────────────────────────────────────────────────┤
│ 19. Extract visualization data (sampled features)           │
│ 20. Create debug plot                                       │
│ 21. If MLflow: save to PNG, log artifact, cleanup          │
│     Else: display interactively via plt.show()             │
│ 22. Save model to MLflow (if enabled)                      │
│ 23. End MLflow run                                          │
└─────────────────────────────────────────────────────────────┘
```

### Lines of Code Breakdown

| Section | Lines | Purpose | Boilerplate? |
|---------|-------|---------|--------------|
| Context detection | 10-38 | Parse args, detect IPython, configure matplotlib, MLflow | ✅ High |
| Hyperparameters | 40-58 | Define params, log to MLflow | ⚠️ Medium |
| Model setup | 60-67 | Create model, data, optimizer | ❌ Low (app-specific) |
| Training loop | 69-94 | Core training logic | ⚠️ Medium |
| Testing loop | 96-111 | Evaluation logic | ⚠️ Medium |
| Visualization | 113-142 | Create & log plots | ✅ High |

**Observation**: ~40% of the code is reusable boilerplate (context detection, MLflow logging, visualization handling)

---

## Critical Design Considerations (Revised Analysis)

The initial proposal provides useful patterns, but several critical considerations demand deeper analysis before implementation. This section examines fundamental design questions and proposes a more nuanced "plan to plan" approach.

### 1. Scalability vs Modularization: What to Solve First

**A common first instinct**: Focus on hyperparameter sweeps, grid search, parameter optimization frameworks

**Critical insight**: This is the *wrong* problem to solve first.

#### Why Scalability Should Wait

The problem of deciding how to update model definitions and parameters from run to run is **squarely in the realm where users want full control**. Abstraction here doesn't help—it hinders:

1. **Users prefer visibility**: Someone building a model wants the full logic of an ablation study on display in one location, not hidden behind framework abstractions.

2. **Historical precedent warns us**: Recent ML frameworks have pushed toward declarative configuration languages to encode "all the steps" of model training for easy serialization into MLOps repos. These efforts consistently encounter:
   - **Fragile dependencies**: Rapidly evolving codebases break configs
   - **Reproducibility compromises**: Tension between idempotency (exact reproduction) and auditability (understanding what happened)
   - **Slippery slope of "best-effort"**: Starts with perfect tracking, ends with "mostly works"
   - **Unrecoverable tech debt**: Scientists prefer complex configs over system design work (which distracts from science), leading to maintenance nightmares

3. **Toy problem advantage**: We're working with sine fitting—**now** is when we should explore simplification, before pragmatic compromises become necessary.

#### What to Solve Instead

**Focus on modularizing aspects orthogonal to run-to-run decisions**:
- Context detection and MLflow setup (reusable, problem-independent)
- Hyperparameter definition and logging (reduce maintenance burden)
- Visualization and artifact management (same logic everywhere)
- Training/testing loop structure (pattern is clear)

**Defer solutions for**:
- Parameter sweep frameworks
- Hyperparameter optimization integrations
- Ablation study templates
- Experiment comparison queries

Build a framework that **doesn't preclude** these solutions, but doesn't try to provide them prematurely.

---

### 2. Runtime Modes: Flexible Workflow Execution

**Current**: Script always runs train → test in sequence

**Need**: Support different runtime modes without separate scripts

#### Required Modes

**Mode A: Train then Test** (current behavior)
```python
# Full pipeline
train_model()
test_model()
generate_visualizations()
```

**Mode B: Train Only with Checkpointing**
```python
# Training session
train_model()
save_checkpoint_to_mlflow()
# Exit - testing can happen later
```

**Use cases**:
- Long training runs (want to checkpoint without waiting for test)
- Separate training and evaluation phases
- Training on GPU cluster, evaluation locally

**Mode C: Test Only from Checkpoint**
```python
# Evaluation session
model = load_from_mlflow(run_id)
test_model(model)
generate_visualizations()
```

**Use cases**:
- Re-evaluate on different test sets
- Generate new visualizations without re-training
- Hyperparameter search (train many, evaluate best)

#### Design Question

How to specify mode?

**Option 1**: Command-line flags
```bash
python sine_fitting.py --train-only
python sine_fitting.py --test-only --run-id abc123
python sine_fitting.py  # Both (default)
```

**Option 2**: Separate scripts
```python
sine_train.py
sine_test.py
sine_full.py  # Or keep as sine_fitting.py
```

**Option 3**: Function-based (programmatic)
```python
# In sine_fitting.py
if __name__ == "__main__":
    mode = parse_mode()
    if mode in ['train', 'full']:
        train_workflow()
    if mode in ['test', 'full']:
        test_workflow()
```

**Recommendation**: Option 1 (flags) for now. Simple, keeps single script, supports interactive use.

---

### 3. Hyperparameter Taxonomy and Maintenance Pain Points

**Current pain point**:
```python
hidden_n = 20
learning_rate = 0.001
batch_size = 32
n_epochs = 2000
n_train_samples = 500
n_test_samples = 200

# Later... manual logging (maintenance nightmare)
mlflow.log_param("hidden_units", hidden_n)  # Wait, was it hidden_n or hidden_units?
mlflow.log_param("learning_rate", learning_rate)
mlflow.log_param("batch_size", batch_size)
# ... repeat for all params
```

**Problem 1: Separation of concerns violation**
The real issue isn't the mismatch between `"hidden_units"` (human-readable) and `hidden_n` (variable name)—that's actually justified since MLflow UI benefits from readable names.

The deeper problem: **This pattern mixes defining what to log with logging it**:

```python
# These lines mix two responsibilities:
hidden_n = 20                           # Define hyperparameter (application concern)
mlflow.log_param("hidden_units", hidden_n)  # Log it (MLflow concern)
```

MLflow's responsibility is checkpointing and logging, not deciding what constitutes an observable hyperparameter. Even though this code lives in the driver script (reviewable by scientists), it **couples application semantics to logging implementation**.

**Better approach**: Use reflection to programmatically log whatever the application module declares as relevant:

```python
# Application defines what's observable
config = SineModelConfig(hidden_units=20, learning_rate=0.001)

# Logging uses reflection - no manual coupling
config.log_to_mlflow(context)  # Introspects fields, logs automatically
```

This maintains separation: Application module decides **what** to expose, workflow/MLflow handles **how** to log it.

**Problem 2: Fragmentation**
Hyperparameters naturally fall into different categories but get mixed together:

| Category | Examples | Natural Home |
|----------|----------|--------------|
| **Model-specific** | `hidden_units`, `n_layers`, `dropout` | Model architecture definition |
| **Data-specific** | `n_train_samples`, `n_test_samples`, `n_epochs` | Dataset/training procedure |
| **Hardware/optimization** | `learning_rate`, `batch_size`, `device` | Training configuration |

Fragmentation across modules is annoying. Where should `n_epochs` live? With model? With data? In driver script?

**Problem 3: Scientists vs Engineers**
Scientists tend to prefer complex (even redundant) configuration over the hard work of system design and architecture. This pragmatism makes sense (architecture work distracts from scientific goals) but leads to tech debt.

Since we have a **toy problem**, this is the time to explore clean solutions before pragmatic compromises become necessary.

#### Proposed Approach: Application-Defined Namespace

**Core idea**: Hyperparameters should be defined as part of the application definition, and logging/checkpointing should **inherit** from that definition/namespace automatically.

**Pattern**:
```python
# In applications/sine_model.py
from dataclasses import dataclass

@dataclass
class SineModelConfig:
    """Configuration for sine fitting experiment.

    Grouped by concern for clarity.
    """
    # Model architecture
    hidden_units: int = 20
    activation: str = 'relu'

    # Data
    n_train_samples: int = 500
    n_test_samples: int = 200

    # Training procedure
    n_epochs: int = 2000
    learning_rate: float = 0.001
    batch_size: int = 32

    # Optional: translation table for human-readable MLflow UI names
    _display_names = {
        'hidden_units': 'Hidden Units',
        'learning_rate': 'Learning Rate',
        'batch_size': 'Batch Size',
        'n_epochs': 'Epochs',
        'n_train_samples': 'Training Samples',
        'n_test_samples': 'Test Samples',
        'activation': 'Activation Function'
    }

    def log_to_mlflow(self, mlflow_context):
        """Auto-log all parameters using reflection.

        Uses display names for MLflow UI if available, falls back to field names.
        """
        for field, value in self.__dict__.items():
            if field.startswith('_'):  # Skip private fields like _display_names
                continue
            display_name = self._display_names.get(field, field)
            mlflow_context.log_param(display_name, value)
```

**Usage in sine_fitting.py**:
```python
from model_tarka.applications.sine_model import SineModelConfig

# Create config (supports overrides, config files, etc.)
config = SineModelConfig(hidden_units=50, learning_rate=0.01)

# Auto-log to MLflow - no manual string matching!
config.log_to_mlflow(context)

# Use config throughout
model = smod.sinmodel(config.hidden_units)
train_data = smod.sindata(config.n_train_samples)
optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
```

**Benefits**:
- ✅ No string/variable name mismatches
- ✅ Parameters defined once, logged automatically
- ✅ Grouped by concern (model, data, training)
- ✅ Sits with application definition (portable)
- ✅ Easy to serialize (dataclass → dict → JSON/YAML)

**Open question**: Should config live in `applications/sine_model.py` or separate `applications/sine_config.py`? Depends on size/complexity.

---

### 4. Training/Testing Loops: Workflow vs Model Definition

**A natural approach**: Put loops in `workflow` module (generic, reusable)

**Critical question**: Should training/testing logic live in workflow or model definition?

#### Arguments for Model Definition

**Pro: Encapsulation**
Training logic is often model-specific:
- Different models need different forward passes
- Some models need custom backward passes (e.g., GANs)
- Metrics depend on model output format

Putting this in model definition keeps critical logic accessible for scientific analysis.

**Pro: Application portability**
If someone wants to reuse the sine model in another project, they need:
- Model architecture ✓
- Training procedure ✓
- Loss function ✓

Having these together makes the application module self-contained.

#### Arguments for Workflow Module

**Pro: Reduces duplication**
Many models share the same training pattern:
```python
for epoch in range(n_epochs):
    for batch in data_loader:
        forward()
        loss()
        backward()
        update()
```

**Pro: Separation of concerns**
Logging, checkpointing, progress bars are workflow concerns, not model concerns.

#### Proposed Compromise: Standardized API + Helpers

**Pattern**: Model defines the core logic, workflow provides the scaffolding

```python
# In applications/sine_model.py
class SineModel(nn.Module):
    """Sine fitting model with integrated training logic."""

    def training_step(self, batch, optimizer):
        """Defines what happens in one training step.

        Application-specific logic, visible in model definition.
        """
        x, y = batch
        out = self(x)
        loss = self.loss_fn(out, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return {
            'x': x.numpy(),
            'y_true': y.numpy(),
            'y_pred': out.detach().numpy(),
            'loss': loss.item()
        }

    def testing_step(self, batch):
        """Defines what happens in one testing step."""
        x, y = batch
        with torch.no_grad():
            out = self(x)
            loss = self.loss_fn(out, y)

        return {
            'x': x.numpy(),
            'y_true': y.numpy(),
            'y_pred': out.detach().numpy(),
            'loss': loss.item()
        }
```

```python
# In workflow/loops.py (generic helpers)
def run_training_loop(model, data_loader, optimizer, n_epochs, tracker, context):
    """Generic training loop using model's training_step."""
    for epoch in range(n_epochs):
        for batch in data_loader:
            # Model defines the logic
            step_result = model.training_step(batch, optimizer)

            # Workflow handles metrics and logging
            tracker.add_batch(**step_result)

        metrics = tracker.get_epoch_summary()
        for name, value in metrics.items():
            context.log_metric(f"train_{name}", value, step=epoch)

        tracker.reset_epoch()
```

**Benefits**:
- ✅ Core logic visible in model definition (scientific transparency)
- ✅ Workflow handles boilerplate (metrics, logging, progress)
- ✅ Model is portable (contains complete training procedure)
- ✅ Workflow is reusable (works with any model implementing the API)

**Separation of concerns maintained**:
- Model: forward/backward, loss computation
- Metrics: streaming analytics, sampling
- Visualization: plots, artifacts
- Workflow: orchestration, logging

---

### 5. Module Dependency Pattern: Applications-First Design

**A straightforward approach**: Driver script imports from both `workflow` and `applications`

**Refined insight**: Design coherence through careful include patterns

#### Proposed Pattern

**Driver script** (`sine_fitting.py`):
```python
# ONLY imports from applications
from model_tarka.applications.sine_model import SineModel, SineModelConfig
from model_tarka.applications.sine_metrics import SineTrainingMetricsTracker
from model_tarka.applications.sine_visualization import create_sine_prediction_plot

# NO direct imports from workflow
# NO imports from metric_helpers
```

**Applications module** (`applications/sine_*.py`):
```python
# Imports from workflow (generic helpers)
from model_tarka.workflow import ExperimentContext, run_training_loop

# Imports from metric_helpers (generic metrics)
from model_tarka.metric_helpers.regression_metrics import RegressionMetricsDefinition

# Subclasses and specializes
class SineTrainingMetricsTracker(TrainingMetricsTracker):
    """Sine-specific metrics tracker."""
    def __init__(self):
        metrics_def = SineRegressionMetrics()  # Defined here in applications
        super().__init__(metrics_def)
```

**Workflow module** (`workflow/*.py`):
```python
# Problem-independent code
# Contains MLflow internals
# No application-specific knowledge

# Imports only from stdlib, PyTorch, MLflow
import mlflow
import torch
```

#### Dependency Graph

```
sine_fitting.py (driver)
    ↓
applications/sine_* (application-specific)
    ↓
workflow/* (problem-independent, MLflow-aware)
    ↓
metric_helpers/* (problem-independent, framework-agnostic)
```

**Benefits of this pattern**:
- ✅ Driver script stays clean (only application concerns)
- ✅ Applications module is self-contained interface
- ✅ Workflow contains MLflow complexity
- ✅ Metrics remain framework-agnostic
- ✅ Clear separation of concerns

#### Current Pain Point: PyTorch in Driver

**Current** (`sine_fitting.py`, lines 66-67):
```python
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
batches = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
```

Driver script directly imports PyTorch for optimizer and data loader.

**Proposed**: Move to applications module

```python
# In applications/sine_model.py
class SineModel(nn.Module):
    # ...

    def create_optimizer(self, learning_rate):
        """Create optimizer for this model."""
        return torch.optim.Adam(self.parameters(), lr=learning_rate)

    @staticmethod
    def create_data_loader(dataset, batch_size, shuffle=True):
        """Create data loader for this model."""
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
```

**Driver script becomes**:
```python
optimizer = model.create_optimizer(config.learning_rate)
batches = SineModel.create_data_loader(train_data, config.batch_size, shuffle=True)
```

Or even simpler:
```python
# In applications/sine_model.py
class SineExperiment:
    """Complete experiment setup for sine fitting."""

    def __init__(self, config: SineModelConfig):
        self.config = config
        self.model = SineModel(config.hidden_units)
        self.train_data = sindata(config.n_train_samples)
        self.test_data = sindata(config.n_test_samples)
        self.optimizer = self.model.create_optimizer(config.learning_rate)
        self.data_loader = self.model.create_data_loader(
            self.train_data, config.batch_size
        )
```

**Driver script becomes**:
```python
from model_tarka.applications.sine_model import SineExperiment, SineModelConfig

config = SineModelConfig()
experiment = SineExperiment(config)

# Now everything is in experiment object
run_training_loop(experiment.model, experiment.data_loader, ...)
```

---

### 6. Applications Module: Factoring for Flexibility and Portability

**Question**: How should we structure `applications/` to support:
- Different use cases (exploratory, tuning, deployment)
- Portability during development (not just deployment)
- Version control and reproducibility

#### Current Structure

```
applications/
├── sine_model.py      # Model, dataset, loss (mixed concerns)
├── sine_metrics.py    # Metrics trackers
└── sine_visualization.py  # Plotting functions
```

**Works well for**: Small, exploratory examples

**Limitations**:
- Configuration mixed with model code
- Training logic not captured
- No clear "experiment" abstraction
- **Model and data mixed in single file** - `sine_model.py` contains both `sinmodel` (architecture) and `sindata` (dataset), breaking encapsulation

**Note on current mixing**: While convenient for initial development, mixing model and data in `sine_model.py` violates the encapsulation pattern established by PyTorch itself (separate `torch.nn` and `torch.utils.data`). This becomes less legible as complexity grows and is inconsistent with the factoring proposed in section 6.

#### Proposed Structure

```
applications/sine/
├── __init__.py           # Export public API
├── config.py             # SineModelConfig dataclass
├── model.py              # SineModel (architecture + training logic)
├── data.py               # sindata, data loading utilities
├── metrics.py            # SineTrainingMetricsTracker, etc.
├── visualization.py      # Plotting functions
└── experiment.py         # SineExperiment (ties it all together)
```

**Benefits**:
- Clear separation of concerns within application
- Each file focused on one aspect
- Easy to find/modify specific components
- Scales to more complex applications

#### Justification via Serialization Standards

**Question**: Can this breakdown be justified by existing standards like ONNX or TorchScript?

**Answer**: Partially, with extensions needed for development workflow.

**What ONNX/TorchScript provide** (deployment-focused):
- **`model.py`**: ✅ Directly maps to model serialization
  - ONNX: Serializes computation graph + weights
  - TorchScript: Serializes PyTorch model to portable format
  - Both focus on **architecture + forward pass**

**What they DON'T provide** (development gaps):
- **`config.py`**: ❌ No standard for hyperparameter schemas
  - Standards serialize trained models, not training configuration
  - Development needs: Hyperparameter definitions, valid ranges, relationships
- **`data.py`**: ❌ No standard for dataset definitions
  - Standards assume data is already prepared
  - Development needs: Data loading, preprocessing, augmentation pipelines
- **`metrics.py`**: ❌ No standard for evaluation metrics
  - Standards don't define how to measure model quality
  - Development needs: Problem-specific metrics, streaming computation, sampling policies
- **`visualization.py`**: ❌ No standard for interpretability
  - Standards focused on inference, not analysis
  - Development needs: Debug plots, error analysis, attention visualization
- **`experiment.py`**: ❌ No standard for experiment orchestration
  - Standards don't address training workflow
  - Development needs: Connecting model, data, metrics, training loops

**Proposed view**: Our structure **extends** serialization standards to cover the full development lifecycle:

```
ONNX/TorchScript Scope:        Development Workflow Extension:
┌──────────────┐                ┌──────────────────────────────┐
│  model.py    │ ←─ Covers      │ config.py     (hyperparam)   │
│  (forward)   │                │ data.py       (preprocessing) │
└──────────────┘                │ metrics.py    (evaluation)    │
                                │ visualization.py (interpret)  │
                                │ experiment.py (orchestrate)   │
                                └──────────────────────────────┘
```

**Alignment with PyTorch conventions**:
- `model.py` ↔ `torch.nn.Module` (architecture)
- `data.py` ↔ `torch.utils.data.Dataset` (data loading)
- `experiment.py` ↔ PyTorch Lightning's `LightningModule` (but lighter-weight)

**Key insight**: Deployment standards (ONNX/TorchScript) define **what to serialize for inference**. We need complementary structure for **what to version control for development**. The breakdown respects serialization boundaries while adding development-critical components.

#### Portability Considerations

**Deployment portability** (current focus):
Serialize PyTorch model → ONNX/TorchScript → deploy

**Development portability** (our focus):
Question: What object model allows portability *during* development?

**Key insight**: Some things live in version control (code), others in MLflow (metrics, artifacts). The boundary matters.

**Belongs in version control**:
- Model architecture (code)
- Training procedure (code)
- Configuration schema (code)
- Tests (code)

**Belongs in MLflow**:
- Specific hyperparameter values (params)
- Training curves (metrics)
- Evaluation results (metrics)
- Trained model weights (artifacts)
- Visualizations (artifacts)

**Belongs in both**:
- Configuration: Schema in code, values in MLflow
- Model: Architecture in code, weights in MLflow

**Design principle**: Applications module should be **serializable to version control** as a complete unit. Someone checking out the code should be able to:

```bash
git clone repo
cd applications/sine
python ../../scripts/sine_fitting.py  # Works!
```

No dependency on MLflow for running (though may need it for comparing to past runs).

#### The "Matter of Taste" Problem

**User observation**: "It's a matter of taste on what metrics and facts should be on hand vs in version control archives."

**True**. But we can provide structure:

**Principle 1**: Configuration schema in code, values in MLflow
```python
# In code (version control)
@dataclass
class SineModelConfig:
    hidden_units: int = 20
    learning_rate: float = 0.001

# In MLflow (experiment tracking)
run_id: abc123
params:
  hidden_units: 50
  learning_rate: 0.01
```

**Principle 2**: Metrics definitions in code, values in MLflow
```python
# In code
class SineMetrics(MetricsDefinition):
    def get_streaming_metrics(self):
        return [MAE, MSE, RMSE, max_error]

# In MLflow
run_id: abc123
metrics:
  train_mae: [0.5, 0.3, 0.2, ...]
  train_mse: [0.25, 0.09, 0.04, ...]
```

**Principle 3**: Model architecture in code, weights in MLflow
```python
# In code
class SineModel(nn.Module):
    def __init__(self, hidden_units):
        self.layer1 = nn.Linear(1, hidden_units)
        self.layer2 = nn.Linear(hidden_units, 1)

# In MLflow
run_id: abc123
artifacts:
  sine_model_abc12345/  # Trained weights
```

This provides a **layer of thinking** about what belongs where, even if individual projects may adjust the boundaries.

---

## Plan to Plan: Phased Design Approach

Given these considerations, here's a structured approach to designing the workflow helpers:

### Phase 1: Establish Patterns (Current)

**Goal**: Document current workflow, identify patterns, articulate design tensions

**Deliverable**: This document

**Key questions addressed**:
- What are we actually trying to solve?
- What should we solve now vs later?
- Where do different concerns naturally live?

### Phase 2: Minimal Viable Abstractions (Next)

**Goal**: Implement the *smallest* set of helpers that provide value without premature abstraction

**Scope**:
1. ✅ `ExperimentContext` - MLflow setup, context detection (clear value, low risk)
2. ✅ Hyperparameter config pattern - Application-defined, auto-logging (addresses pain point)
3. ✅ Runtime mode support - Train-only, test-only, full (flexible workflow)
4. ❌ TrainingLoop abstraction - Too early, pattern not yet proven
5. ❌ Hyperparameter optimization - Explicitly deferred

**Success criteria**:
- Driver script becomes simpler
- Application module becomes more cohesive
- No loss of visibility or control
- Easy to adopt incrementally

### Phase 3: Validate with Second Application (Later)

**Goal**: Test abstraction boundaries with a different problem (e.g., classification)

**Scope**:
- Implement MNIST or similar classifier
- Reuse workflow helpers from Phase 2
- Identify what works vs what needs refinement

**Key questions**:
- Do the abstractions generalize?
- What application-specific patterns emerge?
- Where did we abstract too much/little?

### Phase 4: Refine and Extend (Later)

**Goal**: Based on Phase 3 learnings, refine abstractions and add capabilities

**Scope**:
- Refactor based on multi-application experience
- Add callbacks (checkpointing, early stopping)
- Consider training loop helpers (only if proven beneficial)

**Explicitly not in scope** (unless clear need emerges):
- Hyperparameter optimization frameworks
- Experiment comparison tools
- Declarative configuration systems

### Design Principles to Maintain

Throughout all phases:

1. **Visibility over convenience**: Don't hide what's happening
2. **Application-first**: Driver imports from applications, not workflow
3. **Incremental adoption**: Each helper works independently
4. **Scientific transparency**: Critical logic (training, model arch) stays visible
5. **Separation of concerns**: Model, metrics, visualization, workflow stay separate
6. **Framework-agnostic where possible**: Metrics already are, keep this property
7. **Portability in version control**: Applications module is self-contained
8. **No premature optimization**: Solve current problems, not hypothetical ones
