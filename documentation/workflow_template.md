# Driver Script Template Pattern

## Overview

Following Phase 2 implementation, the driver script has been restructured into a **template pattern** that clearly separates generic workflow orchestration from application-specific configuration.

**Template file**: `scripts/fitting.py` - The canonical template to copy for new applications
**Example runner**: `scripts/sine_fitting.py` - Working sine application runner

**Goal**: Make it trivial to create new applications by copying the template and modifying only a clearly marked configuration section.

## Script Structure

```
┌─────────────────────────────────────────────────────────────┐
│  GENERIC TOP MATTER (Lines 1-40)                            │
│  - Import workflow utilities                                 │
│  - CLI argument parsing (--no-mlflow, --train-only, etc.)   │
│  - Runtime mode validation                                   │
│  - Context setup                                             │
│                                                              │
│  Status: DO NOT MODIFY - identical for all applications     │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│  APPLICATION CONFIGURATION (Lines 42-109)                    │
│  - Import application modules                                │
│  - Define config and experiment name                         │
│  - Define creation functions (9 total)                       │
│                                                              │
│  Status: MODIFY THIS SECTION for your application           │
└─────────────────────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────┐
│  WORKFLOW EXECUTION (Lines 111-219)                          │
│  - Training block (mode handling, loop, logging)            │
│  - Testing block (mode handling, evaluation)                │
│  - Visualization and artifact management                     │
│                                                              │
│  Status: SHOULD NOT NEED MODIFICATION - generic for all     │
└─────────────────────────────────────────────────────────────┘
```

## Application Configuration Section

This section defines **9 creation functions** that specify how to build your application:

### Required Functions

#### 1. `create_model(config) -> nn.Module`
Creates the neural network model.

**Example (sine fitting):**
```python
def create_model(config):
    """Create the model for training/testing."""
    return smod.SineModel(config)  # Model takes full config object
```

#### 2. `create_train_data(config) -> Dataset`
Creates the training dataset.

**Example:**
```python
def create_train_data(config):
    """Create training dataset."""
    return sdat.SineData(config.n_train_samples)
```

#### 3. `create_test_data(config) -> Dataset`
Creates the test/validation dataset.

**Example:**
```python
def create_test_data(config):
    """Create test dataset."""
    return sdat.SineData(config.n_test_samples)
```

#### 4. `create_loss_fn() -> Callable`
Creates the loss function.

**Example:**
```python
def create_loss_fn():
    """Create loss function."""
    return smod.sineLoss()  # Reference to torch.nn.MSELoss
```

#### 5. `create_optimizer(model, config) -> Optimizer`
Creates the optimizer for training.

**Example:**
```python
def create_optimizer(model, config):
    """Create optimizer for the model."""
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate)
```

#### 6. `create_data_loader(dataset, config, shuffle=True) -> DataLoader`
Creates the data loader for batching.

**Example:**
```python
def create_data_loader(dataset, config, shuffle=True):
    """Create data loader for batching."""
    return torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=shuffle
    )
```

#### 7. `create_train_tracker() -> MetricsTracker`
Creates the metrics tracker for training.

**Example:**
```python
def create_train_tracker():
    """Create metrics tracker for training."""
    return sine_metrics.SineTrainingMetricsTracker()
```

#### 8. `create_test_tracker() -> MetricsTracker`
Creates the metrics tracker for testing.

**Example:**
```python
def create_test_tracker():
    """Create metrics tracker for testing."""
    return sine_metrics.SineTestingMetricsTracker(sample_size=2)
```

#### 9. `create_visualization(viz_data) -> Figure`
Creates visualization from test results.

**Example:**
```python
def create_visualization(viz_data):
    """Create visualization figure from test results."""
    return sine_viz.create_sine_prediction_plot(viz_data, figsize=(5, 4))
```

#### 10. `get_checkpoint_name(run_id) -> str`
Generates checkpoint name for model artifacts.

**Example:**
```python
def get_checkpoint_name(run_id):
    """Generate checkpoint name for this application."""
    return f"sine_model_{run_id[:8]}" if run_id else "sine_model"
```

### Configuration Setup

Also define in this section:

```python
# Import your application modules
import model_tarka.applications.your_app_model as model_module
import model_tarka.applications.your_app_metrics as metrics
import model_tarka.applications.your_app_viz as viz
from model_tarka.applications.your_app_config import YourAppConfig

# Set configuration and experiment name
config = YourAppConfig()
experiment_name = "your_experiment_name"
```

## How to Create a New Application

### Step 1: Prepare Application Modules

Create your application-specific modules in `src/model_tarka/applications/` as a **single directory** (not scattered files):

```
applications/your_app/
├── __init__.py             # Public API exports (optional but recommended)
├── model.py                # Model architecture and loss function
├── data.py                 # Dataset definitions
├── config.py               # Config dataclass with hyperparameters
├── metrics.py              # Metrics trackers
└── visualization.py        # Visualization functions
```

**Example** (sine_lookup):
```
applications/sine_lookup/
├── __init__.py             # SPDX header only
├── model.py                # SineModel class, sineLoss
├── data.py                 # SineData class
├── config.py               # SineModelConfig dataclass
├── metrics.py              # SineTrainingMetricsTracker, SineTestingMetricsTracker
└── visualization.py        # create_sine_prediction_plot()
```

**Key naming conventions**:
- Use PascalCase for classes: `SineModel`, `SineData`, `SineModelConfig`
- Use snake_case for functions: `create_sine_prediction_plot()`
- Separate model and data into different files for clarity

### Step 2: Copy Template

```bash
cp scripts/fitting.py scripts/your_app_fitting.py
```

**Note**: Use `fitting.py` (the pristine template) not `sine_fitting.py` (the sine-specific runner). The template file has clear documentation headers to guide you.

### Step 3: Modify APPLICATION CONFIGURATION Section

1. **Update imports** (lines 49-54)
   ```python
   import model_tarka.applications.your_app.model as model_module
   import model_tarka.applications.your_app.data as data_module
   import model_tarka.applications.your_app.metrics as metrics
   import model_tarka.applications.your_app.visualization as viz
   from model_tarka.applications.your_app.config import YourAppConfig
   ```

   **Example** (sine_lookup):
   ```python
   import model_tarka.applications.sine_lookup.data as sdat
   import model_tarka.applications.sine_lookup.model as smod
   import model_tarka.applications.sine_lookup.metrics as sine_metrics
   import model_tarka.applications.sine_lookup.visualization as sine_viz
   from model_tarka.applications.sine_lookup.config import SineModelConfig
   ```

2. **Update config and experiment name** (lines 54-56)
   ```python
   config = YourAppConfig()
   experiment_name = "your_experiment"
   ```

3. **Update creation functions** (lines 59-109)
   - Modify each function to call your application's creation logic
   - Keep function signatures identical

### Step 4: Leave Everything Else Unchanged

- Generic top matter: No changes needed
- Workflow execution: No changes needed (it calls the creation functions you defined)

### Step 5: Run

```bash
python scripts/your_app_fitting.py
```

## Design Rationale

### Why This Structure?

1. **Clear Mental Model**: Developer knows exactly where to focus
   - "Everything I need to change is in one section"
   - No hunting through the script for scattered app-specific code

2. **Minimal Cognitive Load**:
   - Top matter is boilerplate (can ignore)
   - Bottom is generic orchestration (can trust)
   - Middle is where you work

3. **Easy Template Evolution**:
   - If we improve workflow orchestration, all apps benefit
   - Changes to top/bottom sections propagate easily
   - Application-specific code is isolated

4. **Maintains Visibility**:
   - Training/testing loops still visible in workflow section
   - No hidden behavior behind deep abstractions
   - Scientific transparency preserved

### What's Generic vs What Changes?

**Generic (never changes):**
- CLI parsing and mode validation
- Runtime mode handling (FULL, TRAIN_ONLY, TEST_ONLY)
- MLflow lifecycle management
- Training loop structure (for supervised learning)
- Testing loop structure
- Checkpoint timing logic
- Artifact management

**Application-specific (always changes):**
- Import statements
- Config class
- Experiment name
- All 9 creation functions

**May vary by application:**
- Optimizer choice (Adam vs SGD vs AdamW)
- DataLoader parameters (batch size, workers, etc.)
- Which metrics to log
- Checkpoint naming convention

## Current Limitations

### Scope: Supervised Learning Only

This template works for standard supervised learning:
- Forward pass → loss → backward pass → optimize
- Epoch-based training with batch iteration
- Single model, single optimizer

### What This Template Cannot Handle (Yet)

1. **GANs**: Require two models, two optimizers, alternating training
2. **Reinforcement Learning**: Episode-based, not epoch-based
3. **Multi-task Learning**: Multiple loss functions, complex optimization
4. **Curriculum Learning**: Dynamic data scheduling
5. **Gradient Accumulation**: Batch subdivision for memory constraints

### Future Extensions

If we encounter these patterns in new applications, we can:
1. Create specialized templates (e.g., `gan_fitting_template.py`)
2. Add optional hooks in workflow execution section
3. Provide callback mechanisms for custom training logic

**Principle**: Start simple, extend when needed based on real use cases.

## Validation Strategy (Phase 3)

To validate this template pattern:

1. **Create a second application** (e.g., MNIST classifier)
   - Copy `sine_fitting.py` → `mnist_fitting.py`
   - Modify only APPLICATION CONFIGURATION section
   - Verify workflow execution requires no changes

2. **Identify friction points**:
   - What was hard to adapt?
   - What required changes outside the APPLICATION CONFIGURATION section?
   - What was tedious or repetitive?

3. **Refine the template**:
   - If common patterns emerge, extract them
   - If workflow execution needed changes, make it more generic
   - If creation functions are awkward, redesign the interface

4. **Document patterns**:
   - What makes a "good" application module structure?
   - Common pitfalls when adapting the template
   - Best practices for config, metrics, visualization

## Comparison to Original Design Proposal

The original `workflow.md` proposed:

**Option A: Standardized API + Helpers**
- Model defines `training_step()` and `testing_step()` methods
- Workflow provides `run_training_loop()` and `run_testing_loop()` helpers

**Our Template Pattern** is a variant that:
- Keeps training/testing loops visible (not abstracted)
- Extracts component creation instead of training steps
- Provides clear section boundaries in the script

**Advantages of our approach**:
- ✅ More visibility (loops are explicit)
- ✅ Easier to understand (less indirection)
- ✅ Simpler to adapt (just update creation functions)
- ✅ Clear focus area (one marked section)

**Trade-offs**:
- Training loop code is duplicated across scripts (acceptable for now)
- Custom training logic requires modifying workflow section (rare)

## Next Steps

1. **Validate** with a second application (MNIST or similar)
2. **Document** any needed refinements
3. **Consider** extracting top matter and workflow execution into library functions if pattern proves stable
4. **Extend** template if we encounter new training paradigms (GANs, RL, etc.)

## Summary

The template pattern provides a clear, maintainable structure for driver scripts that:
- Makes application swapping trivial (modify one section)
- Maintains full visibility into training logic
- Reduces cognitive load for developers
- Enables easy evolution of workflow orchestration

**For model developers**: Focus on the APPLICATION CONFIGURATION section. Everything else is handled.
