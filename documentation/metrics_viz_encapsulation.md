# Plan: Encapsulate Metrics and Visualization (Simplified Inheritance Architecture)

## Context

This refactoring addresses the need to separate concerns in the sine wave fitting demo project. Currently, `scripts/sine_fitting.py` contains inline metrics calculation and visualization code mixed with training logic.

### Key Insight

**Some code is problem-independent while other parts (especially visualization) are problem-specific.** For this demo project, we prioritize pragmatic simplicity over architectural purity, using inheritance where it provides clearer, more maintainable code.


---

## Revised Layer Architecture

### Layer 1: Generic Accumulation (Problem-Agnostic)
**Module:** `src/model_tarka/metric_helpers/accumulation.py`

Contains batch accumulation logic and base tracker classes that work for ANY deep learning problem:
- Batch storage and concatenation
- Epoch boundary management
- Loss tracking
- Basic statistics (count, sum, mean)

**Key Classes:**
- `MetricsAccumulator` - Pure accumulation logic
- `TrainingMetricsTracker` - Generic training tracker (uses MetricsAccumulator via composition)
- `TestingMetricsTracker` - Generic testing tracker (uses MetricsAccumulator via composition)

### Layer 2: Regression Metrics (Task-Generic, NOT Sine-Specific)
**Module:** `src/model_tarka/metric_helpers/regression_metrics.py`

**IMPORTANT:** MAE, RMSE, MSE, max_error are NOT sine-specific - they apply to ANY regression problem (house prices, temperature forecasting, stock prediction, etc.). Only sine-specific aspects are:
- Retaining x-values for plotting against sine curves
- Visualization data formatting

**Key Functions:**
- `compute_mae()` - Mean Absolute Error
- `compute_rmse()` - Root Mean Squared Error
- `compute_mse()` - Mean Squared Error
- `compute_max_error()` - Maximum Absolute Error

### Layer 3: Problem-Specific Extensions (Sine-Specific)
**Module:** `src/model_tarka/applications/sine_metrics.py`

Sine-specific concerns:
- Retaining input x-values for visualization
- Providing data formatted for sine curve plotting
- Random example sampling for sine visualization

**Key Classes (using inheritance):**
- `SineTrainingMetricsTracker(TrainingMetricsTracker)` - Extends base with x-value tracking
- `SineTestingMetricsTracker(TestingMetricsTracker)` - Extends base with x-value tracking

### Layer 4: Problem-Specific Visualization (Sine-Specific)
**Module:** `src/model_tarka/applications/sine_visualization.py`

Sine-specific visualization functions that accept data dictionaries, not tracker objects.

### Layer 5: Problem-Specific Model Definition (Sine-Specific)
**Module:** `src/model_tarka/applications/sine_model.py`

Contains sine-specific model, dataset, and loss function definitions.


---

## Detailed Module Specifications

### Module 1: `metric_helpers/accumulation.py`

```python
"""Generic metrics accumulation patterns (problem-agnostic)."""
from typing import List, Tuple, Dict
import numpy as np
from model_tarka.metric_helpers.regression_metrics import compute_mae, compute_rmse, compute_mse, compute_max_error


class MetricsAccumulator:
    """Accumulates batches for metric computation.

    Works for any deep learning problem - no domain-specific logic.
    """

    def __init__(self):
        self.y_true_batches: List[np.ndarray] = []
        self.y_pred_batches: List[np.ndarray] = []
        self.losses: List[float] = []

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Add a batch of predictions."""
        self.y_true_batches.append(y_true.copy())
        self.y_pred_batches.append(y_pred.copy())
        self.losses.append(loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Concatenate all batches."""
        return (
            np.concatenate(self.y_true_batches),
            np.concatenate(self.y_pred_batches)
        )

    def get_average_loss(self) -> float:
        """Compute average loss across batches."""
        return np.mean(self.losses)

    def reset(self) -> None:
        """Clear accumulated data."""
        self.y_true_batches.clear()
        self.y_pred_batches.clear()
        self.losses.clear()

    def __len__(self) -> int:
        """Number of accumulated batches."""
        return len(self.y_true_batches)


class TrainingMetricsTracker:
    """Generic training metrics tracker.

    Works for any regression problem.
    """

    def __init__(self):
        self.accumulator = MetricsAccumulator()  # Composition

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Record a training batch."""
        self.accumulator.add_batch(y_true, y_pred, loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get all accumulated predictions."""
        return self.accumulator.get_all_predictions()

    def get_epoch_summary(self) -> Dict[str, float]:
        """Compute metrics for the epoch."""
        y_true, y_pred = self.accumulator.get_all_predictions()
        return {
            'mae': compute_mae(y_true, y_pred),
            'rmse': compute_rmse(y_true, y_pred),
            'mse': compute_mse(y_true, y_pred),
            'max_error': compute_max_error(y_true, y_pred),
            'avg_loss': self.accumulator.get_average_loss(),
            'num_samples': len(y_true)
        }

    def reset_epoch(self) -> None:
        """Clear data for next epoch."""
        self.accumulator.reset()


class TestingMetricsTracker:
    """Generic testing metrics tracker."""

    def __init__(self):
        self.accumulator = MetricsAccumulator()  # Composition

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float) -> None:
        """Record a test batch."""
        self.accumulator.add_batch(y_true, y_pred, loss)

    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get all accumulated predictions."""
        return self.accumulator.get_all_predictions()

    def get_test_summary(self) -> Dict[str, float]:
        """Compute final test metrics."""
        y_true, y_pred = self.accumulator.get_all_predictions()
        return {
            'mae': compute_mae(y_true, y_pred),
            'rmse': compute_rmse(y_true, y_pred),
            'mse': compute_mse(y_true, y_pred),
            'max_error': compute_max_error(y_true, y_pred),
            'avg_loss': self.accumulator.get_average_loss(),
            'num_samples': len(y_true)
        }
```

**Purpose:** Pure accumulation logic and base tracker classes with no domain-specific knowledge.

---

### Module 2: `metric_helpers/regression_metrics.py`

```python
"""Regression metrics computation (task-generic, not sine-specific)."""
import numpy as np


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error.

    Applies to ANY regression problem, not just sine fitting.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        Mean absolute error as a float
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        Root mean squared error as a float
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        Mean squared error as a float
    """
    return float(np.mean((y_true - y_pred) ** 2))


def compute_max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Maximum Absolute Error.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        Maximum absolute error as a float
    """
    return float(np.max(np.abs(y_true - y_pred)))
```

**Purpose:** Pure functions for regression metrics. Reusable for any regression problem.

---

### Module 3: `applications/sine_metrics.py`

```python
"""Sine problem-specific metrics extensions using inheritance."""
from typing import List, Dict
import numpy as np
from model_tarka.metric_helpers.accumulation import TrainingMetricsTracker, TestingMetricsTracker


class SineTrainingMetricsTracker(TrainingMetricsTracker):
    """Training tracker with sine-specific visualization data.

    Extends TrainingMetricsTracker via inheritance.
    """

    def __init__(self):
        super().__init__()  # Call base class init
        self.x_batches: List[np.ndarray] = []  # Sine-specific addition

    def add_batch(
        self,
        x: np.ndarray,           # Sine-specific: input x values
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss: float
    ) -> None:
        """Record training batch with input x values."""
        # Call parent class method
        super().add_batch(y_true, y_pred, loss)
        # Add sine-specific data
        self.x_batches.append(x.copy())

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get data for sine-specific visualizations.

        Returns:
            Dictionary with x, y_true, y_pred, residuals arrays
        """
        y_true, y_pred = self.get_all_predictions()
        x_all = np.concatenate(self.x_batches)
        return {
            "x": x_all,
            "y_true": y_true,
            "y_pred": y_pred,
            "residuals": y_true - y_pred
        }

    def get_random_example(self, n: int = 100) -> Dict[str, np.ndarray]:
        """Sample random points for visualization."""
        viz_data = self.get_visualization_data()
        total_points = len(viz_data["x"])
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}

    def reset_epoch(self) -> None:
        """Clear all accumulated data."""
        super().reset_epoch()
        self.x_batches.clear()


class SineTestingMetricsTracker(TestingMetricsTracker):
    """Testing tracker with sine-specific visualization data.

    Extends TestingMetricsTracker via inheritance.
    """

    def __init__(self):
        super().__init__()  # Call base class init
        self.x_batches: List[np.ndarray] = []  # Sine-specific addition

    def add_batch(
        self,
        x: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss: float
    ) -> None:
        """Record test batch with input x values."""
        super().add_batch(y_true, y_pred, loss)
        self.x_batches.append(x.copy())

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get data for sine-specific visualizations."""
        y_true, y_pred = self.get_all_predictions()
        x_all = np.concatenate(self.x_batches)
        return {
            "x": x_all,
            "y_true": y_true,
            "y_pred": y_pred,
            "residuals": y_true - y_pred
        }

    def get_random_example(self, n: int = 100) -> Dict[str, np.ndarray]:
        """Sample random points for visualization."""
        viz_data = self.get_visualization_data()
        total_points = len(viz_data["x"])
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}
```

**Purpose:** Sine-specific extensions that add visualization data collection using inheritance.

---

### Module 4: `applications/sine_visualization.py`

```python
"""Sine-specific visualization functions.

All functions accept data dictionaries, not tracker objects.
This maintains separation and testability.
"""

def create_sine_prediction_plot(
    viz_data: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (10, 8),
    dpi: int = 150
) -> plt.Figure:
    """Create 2-panel figure: predictions + residuals.

    Args:
        viz_data: Dictionary with 'x', 'y_true', 'y_pred', 'residuals' keys
        figsize: Figure size in inches
        dpi: Resolution for saving

    Returns:
        Matplotlib Figure object
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # Panel 1: Predictions vs Ground Truth
    plot_predictions_vs_truth(
        axes[0],
        viz_data['x'],
        viz_data['y_true'],
        viz_data['y_pred']
    )

    # Panel 2: Residuals
    plot_residuals(axes[1], viz_data['x'], viz_data['residuals'])

    plt.tight_layout()
    return fig


def plot_predictions_vs_truth(
    ax: plt.Axes,
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> None:
    """Plot sine predictions vs ground truth."""
    # Sort by x for smooth curves
    sort_idx = np.argsort(x)

    ax.plot(
        x[sort_idx] * np.pi,
        y_true[sort_idx],
        'r-',
        label='Ground Truth',
        linewidth=2
    )
    ax.scatter(
        x * np.pi,
        y_pred,
        c='green',
        alpha=0.5,
        s=20,
        label='Model Predictions'
    )
    ax.set_xlabel('x (radians)')
    ax.set_ylabel('sin(x)')
    ax.set_title('Model Predictions vs Ground Truth')
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_residuals(
    ax: plt.Axes,
    x: np.ndarray,
    residuals: np.ndarray
) -> None:
    """Plot residuals as function of x position."""
    ax.scatter(x * np.pi, residuals, c='blue', alpha=0.5, s=20)
    ax.axhline(y=0, color='r', linestyle='--', linewidth=1)
    ax.set_xlabel('x (radians)')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Residuals (Prediction - Truth)')
    ax.grid(True, alpha=0.3)


def plot_training_loss_curve(
    batch_losses: List[Tuple[int, float]],
    save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot training loss curve over batches."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if len(batch_losses) > 0:
        batches, losses = zip(*batch_losses)
        ax.plot(batches, losses, alpha=0.6)
        ax.set_xlabel('Batch Number')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss Over Time')
        ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig
```

**Purpose:** Pure visualization functions that accept data, not objects.

---

## Refactored Training Script Structure

```python
from model_tarka.applications import sine_metrics
from model_tarka.applications import sine_visualization as sine_viz

# ... [setup code remains unchanged] ...

# TRAINING PHASE
train_tracker = sine_metrics.SineTrainingMetricsTracker()

for epoch in range(n_epochs):
    for x, y in batches:
        # Training code
        out = model(x)
        loss = loss_fn(out, y)

        # Track metrics (note: now passes x values)
        train_tracker.add_batch(x, y, out, loss.item())

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Log epoch metrics
    epoch_metrics = train_tracker.get_epoch_summary()
    if use_mlflow:
        mlflow.log_metric("train_loss", epoch_metrics['avg_loss'], step=epoch)
        mlflow.log_metric("train_mae", epoch_metrics['mae'], step=epoch)

    train_tracker.reset_epoch()


# TESTING PHASE
test_tracker = sine_metrics.SineTestingMetricsTracker()

for x, y in test_data:
    out = model(x)
    loss = loss_fn(out, y)
    test_tracker.add_batch(x, out, y, loss.item())

# Compute metrics
test_metrics = test_tracker.get_test_summary()
print(f"Test MAE: {test_metrics['mae']:.6f}")
print(f"Test RMSE: {test_metrics['rmse']:.6f}")

if use_mlflow:
    for metric_name, metric_value in test_metrics.items():
        mlflow.log_metric(f"test_{metric_name}", metric_value)


# VISUALIZATION
viz_data = test_tracker.get_visualization_data()
fig = sine_viz.create_sine_prediction_plot(viz_data)

if use_mlflow:
    fig_path = Path("test_predictions.png")
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    mlflow.log_artifact(fig_path)
    fig_path.unlink()

    # Log random example
    example = test_tracker.get_random_example(n=1)
    mlflow.log_param("example_x", float(example['x'][0]))
    mlflow.log_metric("example_truth", float(example['y_true'][0]))
    mlflow.log_metric("example_prediction", float(example['y_pred'][0]))
    mlflow.log_metric("example_error", float(abs(example['residuals'][0])))

    mlflow.pytorch.log_model(model, "model")
    mlflow.end_run()
    print("\nMLFlow run completed. View results with: mlflow ui")
else:
    plt.show()

plt.close(fig)
```

---

## Key Design Principles

### 1. Pragmatic Inheritance
- `SineTrainingMetricsTracker` **extends** `TrainingMetricsTracker`
- For this small, controlled codebase, inheritance provides simplicity
- User controls both base and derived classes
- Simple extension pattern (adding x-values) with no deep hierarchies

### 2. Correct Layer Identification
- **Generic**: Batch accumulation logic and base trackers
- **Regression-Generic**: Pure metric functions (MAE, RMSE, MSE) - NOT sine-specific!
- **Sine-Specific**: X-value retention, visualization data formatting

### 3. Data-Oriented Visualization
- Functions accept dictionaries/DataFrames
- No direct dependency on tracker objects
- Testable with mocked data

### 4. Pure Functions for Computation
- `compute_mae()`, `compute_rmse()`, etc. are stateless functions
- Easy to test independently
- Reusable in different contexts
- Action verb naming convention

---

## Why Inheritance Works Here

For this demo project, inheritance is the pragmatic choice because:

### 1. **Small, Controlled Scope**
   - Single user controls both base and derived classes
   - No external consumers to break with changes
   - Easy to refactor if needed

### 2. **Simple Extension Pattern**
   - Derived classes only add x-value tracking
   - No complex override behaviors
   - Clear "is-a" relationship: a SineTrainingMetricsTracker *is* a TrainingMetricsTracker

### 3. **No Deep Hierarchies**
   - Only two levels: base tracker → sine tracker
   - No fragile base class problem with shallow inheritance

### 4. **Cleaner Code**
   - Direct method calls via `super()` instead of delegation chains
   - No manual method forwarding required
   - Straightforward for readers to understand

---

## Critical Files to Create

### New Directory Structure
```
src/model_tarka/
├── __init__.py
├── metric_helpers/                        # Generic framework
│   ├── __init__.py
│   ├── accumulation.py (~150 lines)       # MetricsAccumulator,
│   │                                      # TrainingMetricsTracker,
│   │                                      # TestingMetricsTracker
│   └── regression_metrics.py (~60 lines)  # compute_mae(), compute_rmse(),
│                                          # compute_mse(), compute_max_error()
│
└── applications/                           # Problem-specific code
    ├── __init__.py
    ├── sine_model.py                      # sindata, sinmodel, sinLoss
    ├── sine_metrics.py (~120 lines)       # SineTrainingMetricsTracker(TrainingMetricsTracker),
    │                                      # SineTestingMetricsTracker(TestingMetricsTracker)
    └── sine_visualization.py (~150 lines) # create_sine_prediction_plot(),
                                           # plot_predictions_vs_truth(),
                                           # plot_residuals()
```

### Files to Create

1. **`src/model_tarka/metric_helpers/accumulation.py`** (~150 lines)
2. **`src/model_tarka/metric_helpers/regression_metrics.py`** (~60 lines)
3. **`src/model_tarka/applications/sine_metrics.py`** (~120 lines)
4. **`src/model_tarka/applications/sine_visualization.py`** (~150 lines)

### Files to Modify

5. **`scripts/sine_fitting.py`** (reduce from 204 to ~120 lines)

---

## Success Criteria

- [ ] Sine metric trackers properly extend base classes via inheritance
- [ ] MAE/RMSE/MSE implemented as pure functions with `compute_*` naming
- [ ] Pure functions live in `metric_helpers/regression_metrics.py`, not sine module
- [ ] Base trackers (Training/Testing) live in `metric_helpers/accumulation.py`
- [ ] Visualization functions accept data dicts, not objects
- [ ] All sine-specific code in `applications/` directory with `sine_` prefix
- [ ] `sine_fitting.py` reduced to ~120 lines
- [ ] All metrics match previous implementation
- [ ] Script runs with and without MLFlow
- [ ] Clear separation of generic → regression → sine-specific layers

---

## Design Review Comments

### Strengths

1. **Pragmatic architecture choice** - Using inheritance for this small, controlled project provides simpler, more readable code without the overhead of composition patterns.

2. **Correct abstraction boundaries** - Properly identifying that MAE/RMSE/MSE are regression-generic, not sine-specific, is a key insight that makes the code truly reusable.

3. **Data-oriented visualization** - Having viz functions accept dictionaries rather than tracker objects is great for testability and separation of concerns.

4. **Clear layering** - The progression from generic accumulation → regression metrics → sine-specific is logical and maintainable.

5. **Pure functions for metrics** - Using `compute_*` functions instead of static methods provides cleaner, more Pythonic code.

### Issues to Address

#### 1. **Proper Method Exposure** (Resolved via Inheritance)
With inheritance, sine trackers can directly call `self.get_all_predictions()` since they extend the base class. No encapsulation violation occurs.

#### 2. **Data Copying Overhead**
The `.copy()` calls on numpy arrays in `add_batch()` methods are safe but could impact performance with large batches.

**Recommendation:** Document this trade-off in docstrings or consider making it configurable if batch sizes become large.

#### 3. **TestingMetricsTracker Reset Method**
Testing typically happens once, so `reset()` might not be needed on `TestingMetricsTracker`.

**Question:** Is this method actually needed or is it copy-paste from the training tracker?

#### 4. **Directory Naming: `applications/`** ✓
Using `applications/` emphasizes specific applications of the framework, which is more descriptive than alternatives like `problems/` or `templates/`.

**Decision:** User selected `applications/` with flat `sine_*` file naming.

### Minor Notes

- Ensure imports from `typing` module: `List`, `Dict`, `Tuple`, `Optional`
- Add comprehensive docstrings to all classes/methods (as shown in examples)
- `get_random_example()` uses `np.random.choice` - consider accepting a random seed parameter for reproducibility in tests

### Overall Assessment

This is a pragmatic, simplified architecture that prioritizes clarity and maintainability for a demo project. The inheritance approach works well given the controlled scope and shallow hierarchies. The use of pure functions for metrics computation (`compute_*` naming) provides clean, testable code. The `applications/` directory with flat `sine_*` naming keeps all problem-specific code together and easily identifiable.

### Key Architectural Decisions

- ✅ **Inheritance over composition** - Simpler for small, controlled codebase
- ✅ **Pure functions for metrics** - `compute_mae()`, `compute_rmse()`, etc.
- ✅ **Directory structure** - `metric_helpers/` and `applications/`
- ✅ **Flat naming** - `sine_model.py`, `sine_metrics.py`, `sine_visualization.py`

### Updated Success Criteria

- [ ] Base trackers properly expose `get_all_predictions()` method
- [ ] Document data copying trade-off in docstrings
- [ ] Decide whether `TestingMetricsTracker.reset()` is needed
- [ ] Add comprehensive type hints with proper imports
- [ ] Consider random seed parameter for `get_random_example()`
- [ ] Ensure all sine-specific code uses inheritance pattern
- [ ] Verify all paths use `metric_helpers/` and `applications/`

---

## Implementation Task Checklist

This section provides a detailed, ordered checklist for manual implementation of the refactor.

### Phase 1: Generic Infrastructure

#### Task 1: Create metric_helpers directory structure
- [ ] Create `src/model_tarka/metric_helpers/` directory
- [ ] Create `src/model_tarka/metric_helpers/__init__.py`

#### Task 2: Implement regression_metrics.py module (~60 lines)
- [ ] Create `src/model_tarka/metric_helpers/regression_metrics.py`
- [ ] Implement `compute_mae(y_true, y_pred)` - Mean Absolute Error
- [ ] Implement `compute_rmse(y_true, y_pred)` - Root Mean Squared Error
- [ ] Implement `compute_mse(y_true, y_pred)` - Mean Squared Error
- [ ] Implement `compute_max_error(y_true, y_pred)` - Maximum Absolute Error
- [ ] Add docstrings explaining these apply to ANY regression problem
- [ ] Use action verb naming convention

#### Task 3: Implement accumulation.py module (~150 lines)
- [ ] Create `src/model_tarka/metric_helpers/accumulation.py`
- [ ] Implement `MetricsAccumulator` class
  - [ ] `add_batch()` method
  - [ ] `get_all_predictions()` method
  - [ ] `get_average_loss()` method
  - [ ] `reset()` method
  - [ ] `__len__()` method
- [ ] Implement `TrainingMetricsTracker` class (uses MetricsAccumulator via composition)
  - [ ] `add_batch()` method
  - [ ] `get_all_predictions()` method
  - [ ] `get_epoch_summary()` method (calls regression metric functions)
  - [ ] `reset_epoch()` method
- [ ] Implement `TestingMetricsTracker` class (uses MetricsAccumulator via composition)
  - [ ] `add_batch()` method
  - [ ] `get_all_predictions()` method
  - [ ] `get_test_summary()` method
- [ ] Import regression metric functions from regression_metrics.py
- [ ] Add comprehensive docstrings
- [ ] Document data copying trade-off

### Phase 2: Sine-Specific Code

#### Task 4: Create applications directory structure
- [ ] Create `src/model_tarka/applications/` directory
- [ ] Create `src/model_tarka/applications/__init__.py`

#### Task 5: Implement sine_metrics.py module (~120 lines)
- [ ] Create `src/model_tarka/applications/sine_metrics.py`
- [ ] Implement `SineTrainingMetricsTracker(TrainingMetricsTracker)`
  - [ ] Initialize with `super().__init__()`
  - [ ] Add `x_batches` list attribute
  - [ ] Override `add_batch(x, y_true, y_pred, loss)` to accept x parameter
  - [ ] Implement `get_visualization_data()` method
  - [ ] Implement `get_random_example(n=100)` method
  - [ ] Override `reset_epoch()` to clear x_batches
- [ ] Implement `SineTestingMetricsTracker(TestingMetricsTracker)` (same pattern)
  - [ ] Initialize with `super().__init__()`
  - [ ] Add `x_batches` list attribute
  - [ ] Override `add_batch(x, y_true, y_pred, loss)`
  - [ ] Implement `get_visualization_data()` method
  - [ ] Implement `get_random_example(n=100)` method
- [ ] Import from `model_tarka.metric_helpers.accumulation`
- [ ] Add comprehensive docstrings

#### Task 6: Implement sine_visualization.py module (~150 lines)
- [ ] Create `src/model_tarka/applications/sine_visualization.py`
- [ ] Implement `create_sine_prediction_plot(viz_data, figsize=(10,8), dpi=150)`
  - [ ] Create 2-panel figure
  - [ ] Call plot_predictions_vs_truth for top panel
  - [ ] Call plot_residuals for bottom panel
  - [ ] Apply tight_layout
  - [ ] Return figure
- [ ] Implement `plot_predictions_vs_truth(ax, x, y_true, y_pred)`
  - [ ] Sort by x for smooth curves
  - [ ] Plot ground truth as red line
  - [ ] Plot predictions as green scatter
  - [ ] Add labels, title, legend, grid
- [ ] Implement `plot_residuals(ax, x, residuals)`
  - [ ] Scatter plot of residuals
  - [ ] Add zero reference line
  - [ ] Add labels, title, grid
- [ ] Implement `plot_training_loss_curve(batch_losses, save_path=None)`
  - [ ] Create figure
  - [ ] Plot loss over batches
  - [ ] Save if path provided
  - [ ] Return figure
- [ ] Add proper type hints (Dict, Tuple, Optional, Path)
- [ ] Add comprehensive docstrings
- [ ] Ensure all functions accept data, NOT tracker objects

### Phase 3: Refactor Main Script

#### Task 7: Read current sine_fitting.py implementation
- [ ] Read `scripts/sine_fitting.py`
- [ ] Identify where metrics are computed inline
- [ ] Identify where visualization code is embedded
- [ ] Note current data flow and tracking patterns
- [ ] Note MLFlow integration points
- [ ] Note command-line argument handling

#### Task 8: Refactor sine_fitting.py training phase
- [ ] Add import: `from model_tarka.applications import sine_metrics`
- [ ] Replace inline metrics tracking with `train_tracker = sine_metrics.SineTrainingMetricsTracker()`
- [ ] Update training loop to call `train_tracker.add_batch(x, y, out, loss.item())`
- [ ] Update epoch end to call `train_tracker.get_epoch_summary()`
- [ ] Update epoch end to call `train_tracker.reset_epoch()`
- [ ] Remove inline metrics computation code
- [ ] Keep MLFlow logging but use metrics from tracker

#### Task 9: Refactor sine_fitting.py testing phase
- [ ] Replace inline testing metrics with `test_tracker = sine_metrics.SineTestingMetricsTracker()`
- [ ] Update testing loop to call `test_tracker.add_batch(x, y, out, loss.item())`
- [ ] Replace inline metrics with `test_tracker.get_test_summary()`
- [ ] Remove inline test metrics computation code
- [ ] Update MLFlow logging to use metrics from tracker

#### Task 10: Refactor sine_fitting.py visualization
- [ ] Add import: `from model_tarka.applications import sine_visualization as sine_viz`
- [ ] Replace inline plotting with:
  - [ ] `viz_data = test_tracker.get_visualization_data()`
  - [ ] `fig = sine_viz.create_sine_prediction_plot(viz_data)`
- [ ] Update random example logging:
  - [ ] `example = test_tracker.get_random_example(n=1)`
  - [ ] Keep MLFlow logging as before
- [ ] Remove all inline matplotlib code
- [ ] Verify MLFlow artifact saving still works
- [ ] Check line count (target: ~120 lines, down from 204)

### Phase 4: Testing & Verification

#### Task 11: Test refactored script without MLFlow
- [ ] Run: `python scripts/sine_fitting.py --no-mlflow`
- [ ] Verify script runs without errors
- [ ] Verify training completes successfully
- [ ] Verify metrics are printed correctly (MAE, RMSE, MSE, max_error)
- [ ] Verify visualization displays properly (matplotlib show)
- [ ] Compare metrics with previous implementation values
- [ ] Debug and fix any issues before proceeding

#### Task 12: Test refactored script with MLFlow
- [ ] Run: `python scripts/sine_fitting.py` (default with MLFlow)
- [ ] Verify script runs without errors
- [ ] Verify MLFlow run completes successfully
- [ ] Verify training/test metrics logged correctly
- [ ] Verify visualization artifacts saved and logged
- [ ] Verify random example metrics logged
- [ ] Verify model saved via mlflow.pytorch.log_model()
- [ ] Run `mlflow ui` and verify results are viewable
- [ ] Compare metrics with previous runs for consistency

#### Task 13: Verify success criteria and document
- [ ] Sine metric trackers properly extend base classes via inheritance
- [ ] MAE/RMSE/MSE implemented as pure functions with `compute_*` naming
- [ ] Pure functions live in `metric_helpers/regression_metrics.py`
- [ ] Base trackers live in `metric_helpers/accumulation.py`
- [ ] Visualization functions accept data dicts, not objects
- [ ] All sine-specific code in `applications/` with `sine_` prefix
- [ ] `sine_fitting.py` reduced to ~120 lines
- [ ] All metrics match previous implementation
- [ ] Script runs with and without MLFlow
- [ ] Clear separation of generic → regression → sine-specific layers
- [ ] Document any deviations or insights in plan document

### Implementation Notes

- Estimated total line counts:
  - `regression_metrics.py`: ~60 lines
  - `accumulation.py`: ~150 lines
  - `sine_metrics.py`: ~120 lines
  - `sine_visualization.py`: ~150 lines
  - `sine_fitting.py`: ~120 lines (reduced from 204)

- Remember to use `super()` for inheritance properly
- Keep docstrings comprehensive
- Consider random seed parameter for `get_random_example()` for test reproducibility
- Document data copying trade-off if performance becomes an issue
