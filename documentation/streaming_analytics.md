# Streaming Analytics Design

## Problem Statement

The current metrics system stores all predictions from every batch and then computes metrics by concatenating arrays at the end of each epoch. This creates significant overhead:

- **Memory**: Storing all predictions for all batches
- **Computation**: Concatenating arrays and computing metrics on full dataset every epoch
- **Performance**: 4x slowdown compared to baseline (35s vs 8.5s for 2000 epochs)

## Core Design Principles

### 1. Separation of Concerns

**Metrics Definition** vs **Metrics Accumulation**:
- **MetricsDefinition**: Defines WHAT metrics to compute and HOW to sample
- **MetricsAccumulator**: Executes the definitions and accumulates results

Key insight: `MetricsAccumulator` should be a generic accumulation engine that knows nothing about specific metrics. All metric logic lives in `MetricsDefinition`.

### 2. Two Types of Metrics

#### (a) Streaming Metrics
Computed with a **pointer to data** - no copying or retention required.

**Examples:**
- Average loss per sample
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Max error (running maximum)

**Characteristics:**
- Computed on each batch during `add_batch()`
- Accumulated as weighted sums or running aggregates
- No data storage needed
- Fast and memory-efficient

#### (b) Sampled Metrics
Require **copying raw data** for later use.

**Examples:**
- Visualization data (x, y_true, y_pred, residuals)
- Example predictions for logging
- Data for detailed post-hoc analysis

**Characteristics:**
- Only sample a subset (not all batches/samples)
- Store actual array data
- Sampling policy defined in MetricsDefinition
- Different policies for training vs testing

### 3. Sampling Policies

**Initial Implementation:**
- Sample the **last k samples** from each batch where k is configurable (default k=1)
- Training: Minimal sampling (e.g., k=1, only last batch)
- Testing: More sampling (e.g., k=5, all batches)

**Future Flexibility:**
- Non-random sampling (extreme values, outliers)
- Stratified sampling
- Time-based sampling
- **Key**: Sampling criterion lives in `MetricsDefinition`, not `MetricsAccumulator`

## Proposed Architecture

### Class Structure

```
MetricsDefinition (new)
├── Defines streaming metrics (name, compute_fn, aggregator)
├── Defines sampled metrics (what to store)
└── Defines sampling policy (how many samples, from where)

MetricsAccumulator (refactored)
├── Takes MetricsDefinition as __init__ parameter
├── Executes streaming metrics per batch
├── Applies sampling policy per batch
└── Returns accumulated results

TrainingMetricsTracker
├── Creates appropriate MetricsDefinition
└── Wraps MetricsAccumulator

SineTrainingMetricsTracker
├── Creates sine-specific MetricsDefinition
└── Inherits from TrainingMetricsTracker
```

### Key Design Decision: Dependency Injection

```python
# OLD (accumulator knows about metrics)
accumulator = MetricsAccumulator()
accumulator.register_metric('mae', compute_mae)  # Circular dependency

# NEW (metrics injected into accumulator)
metrics_def = SineRegressionMetrics()
accumulator = MetricsAccumulator(metrics_def)  # Clean dependency
```

## Detailed Design

### 1. MetricsDefinition Base Class

```python
# In metric_helpers/definitions.py
from typing import List, Dict, Callable, Tuple, Optional
import numpy as np
from dataclasses import dataclass

@dataclass
class StreamingMetricSpec:
    """Specification for a metric computed on-the-fly."""
    name: str
    compute_fn: Callable[[np.ndarray, np.ndarray], float]
    aggregator: str  # 'weighted_avg' or 'max'


class MetricsDefinition:
    """Base class defining what metrics to compute and how to sample data.

    Subclasses specify application-specific metrics (e.g., regression, classification).
    """

    def get_streaming_metrics(self) -> List[StreamingMetricSpec]:
        """Return list of streaming metrics to compute per batch.

        Returns:
            List of (name, compute_fn, aggregator) tuples
        """
        raise NotImplementedError

    def get_sampled_fields(self) -> List[str]:
        """Return list of field names to sample and store.

        Examples: ['y_true', 'y_pred', 'x', 'residuals']
        """
        raise NotImplementedError

    def sample_batch(self, batch_data: Dict[str, np.ndarray],
                     k: int) -> Dict[str, np.ndarray]:
        """Apply sampling policy to extract k samples from batch.

        Args:
            batch_data: Dictionary with fields like 'y_true', 'y_pred', 'x'
            k: Number of samples to extract

        Returns:
            Dictionary with same keys but sampled arrays
        """
        # Default: take last k samples
        sampled = {}
        for field in self.get_sampled_fields():
            if field in batch_data:
                sampled[field] = batch_data[field][-k:].copy()
        return sampled

    def compute_derived_metrics(self, base_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compute metrics derived from streaming metrics.

        Example: RMSE = sqrt(MSE)

        Args:
            base_metrics: Results from streaming metrics

        Returns:
            Additional derived metrics to include
        """
        return {}  # No derived metrics by default
```

### 2. Regression Metrics Definition

```python
# In metric_helpers/regression_metrics.py (refactored)
import numpy as np
from .definitions import MetricsDefinition, StreamingMetricSpec

# Pure functions (unchanged)
def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAE for a single batch."""
    return float(np.mean(np.abs(y_true - y_pred)))

def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MSE for a single batch."""
    return float(np.mean((y_true - y_pred) ** 2))

def compute_max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute max absolute error for a single batch."""
    return float(np.max(np.abs(y_true - y_pred)))


class RegressionMetricsDefinition(MetricsDefinition):
    """Standard regression metrics (MAE, MSE, RMSE, max error)."""

    def __init__(self, sample_fields: List[str] = None):
        """
        Args:
            sample_fields: Fields to sample for visualization (e.g., ['y_true', 'y_pred'])
        """
        self.sample_fields = sample_fields or []

    def get_streaming_metrics(self) -> List[StreamingMetricSpec]:
        return [
            StreamingMetricSpec('mae', compute_mae, 'weighted_avg'),
            StreamingMetricSpec('mse', compute_mse, 'weighted_avg'),
            StreamingMetricSpec('max_error', compute_max_error, 'max'),
        ]

    def get_sampled_fields(self) -> List[str]:
        return self.sample_fields

    def compute_derived_metrics(self, base_metrics: Dict[str, float]) -> Dict[str, float]:
        """Compute RMSE from MSE."""
        derived = {}
        if 'mse' in base_metrics:
            derived['rmse'] = np.sqrt(base_metrics['mse'])
        return derived
```

### 3. Sine-Specific Metrics Definition

```python
# In applications/sine_metrics.py (partially refactored)
from model_tarka.metric_helpers.regression_metrics import RegressionMetricsDefinition
import numpy as np

class SineRegressionMetrics(RegressionMetricsDefinition):
    """Regression metrics with sine-specific sampling (includes x values)."""

    def __init__(self, sample_fields: List[str] = None):
        # Default: sample y_true, y_pred, AND x for sine visualization
        if sample_fields is None:
            sample_fields = ['x', 'y_true', 'y_pred']
        super().__init__(sample_fields)

    def sample_batch(self, batch_data: Dict[str, np.ndarray],
                     k: int) -> Dict[str, np.ndarray]:
        """Sample and compute residuals."""
        sampled = super().sample_batch(batch_data, k)

        # Compute residuals if we have both y_true and y_pred
        if 'y_true' in sampled and 'y_pred' in sampled:
            sampled['residuals'] = sampled['y_true'] - sampled['y_pred']

        return sampled


class SineTrainingMetrics(SineRegressionMetrics):
    """Metrics for training: streaming only, no sampling."""
    def __init__(self):
        # No sampling for training - only streaming metrics
        super().__init__([])


class SineTestingMetrics(SineRegressionMetrics):
    """Metrics for testing: streaming + sampling for visualization."""
    def __init__(self):
        # Sample x, y_true, y_pred for testing visualization
        super().__init__(['x', 'y_true', 'y_pred'])
```

### 4. Refactored MetricsAccumulator

```python
# In metric_helpers/accumulation.py (refactored)
from typing import Dict, List
import numpy as np
from .definitions import MetricsDefinition

class MetricsAccumulator:
    """Generic accumulation engine - knows nothing about specific metrics.

    All metric logic delegated to MetricsDefinition.
    """

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 1):
        """
        Args:
            metrics_def: Defines what metrics to compute and how to sample
            sample_size: Number of samples to extract per batch (k)
        """
        self.metrics_def = metrics_def
        self.sample_size = sample_size

        # Loss tracking (always present)
        self.loss_sum = 0.0
        self.num_samples = 0

        # Streaming metric accumulators
        self._metric_accumulators = {}
        for spec in metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name] = {'sum': 0.0, 'count': 0}
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name] = {'max': float('-inf')}

        # Sampled data storage
        self._sampled_data = {field: [] for field in metrics_def.get_sampled_fields()}

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        """Process a batch: compute streaming metrics and apply sampling.

        Args:
            y_true: Ground truth (always needed for metrics)
            y_pred: Predictions (always needed for metrics)
            loss: Pre-computed loss value
            batch_data: Optional additional data for sampling (e.g., {'x': x_values})
        """
        batch_size = len(y_true)

        # Track loss
        self.loss_sum += loss * batch_size
        self.num_samples += batch_size

        # Compute streaming metrics
        for spec in self.metrics_def.get_streaming_metrics():
            value = spec.compute_fn(y_true, y_pred)

            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name]['sum'] += value * batch_size
                self._metric_accumulators[spec.name]['count'] += batch_size
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name]['max'] = max(
                    self._metric_accumulators[spec.name]['max'], value
                )

        # Apply sampling if fields are defined
        if self.metrics_def.get_sampled_fields() and self.sample_size > 0:
            # Prepare batch data for sampling
            if batch_data is None:
                batch_data = {}
            batch_data['y_true'] = y_true
            batch_data['y_pred'] = y_pred

            # Let metrics_def apply its sampling policy
            sampled = self.metrics_def.sample_batch(batch_data, self.sample_size)

            # Store sampled data
            for field, data in sampled.items():
                if field in self._sampled_data:
                    self._sampled_data[field].append(data)

    def get_metrics(self) -> Dict[str, float]:
        """Get all accumulated streaming metrics."""
        metrics = {
            'avg_loss': self.loss_sum / self.num_samples if self.num_samples > 0 else 0.0,
            'num_samples': self.num_samples
        }

        # Aggregate streaming metrics
        for spec in self.metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                acc = self._metric_accumulators[spec.name]
                metrics[spec.name] = acc['sum'] / acc['count'] if acc['count'] > 0 else 0.0
            elif spec.aggregator == 'max':
                metrics[spec.name] = self._metric_accumulators[spec.name]['max']

        # Add derived metrics
        derived = self.metrics_def.compute_derived_metrics(metrics)
        metrics.update(derived)

        return metrics

    def get_sampled_data(self) -> Dict[str, np.ndarray]:
        """Get concatenated sampled data (for visualization)."""
        result = {}
        for field, batches in self._sampled_data.items():
            if batches:
                result[field] = np.concatenate(batches)
        return result

    def reset(self) -> None:
        """Clear all accumulated data."""
        self.loss_sum = 0.0
        self.num_samples = 0

        for spec in self.metrics_def.get_streaming_metrics():
            if spec.aggregator == 'weighted_avg':
                self._metric_accumulators[spec.name] = {'sum': 0.0, 'count': 0}
            elif spec.aggregator == 'max':
                self._metric_accumulators[spec.name] = {'max': float('-inf')}

        for field in self._sampled_data:
            self._sampled_data[field].clear()
```

### 5. Updated Tracker Classes

```python
# In metric_helpers/accumulation.py (continued)

class TrainingMetricsTracker:
    """Generic training tracker.

    Sampling behavior determined by metrics_def.sample_fields.
    Use sample_size=1 by default for when sampling is enabled.
    """

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 1):
        self.accumulator = MetricsAccumulator(metrics_def, sample_size)

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        self.accumulator.add_batch(y_true, y_pred, loss, batch_data)

    def get_epoch_summary(self) -> Dict[str, float]:
        return self.accumulator.get_metrics()

    def reset_epoch(self) -> None:
        self.accumulator.reset()


class TestingMetricsTracker:
    """Generic testing tracker - more sampling for analysis."""

    def __init__(self, metrics_def: MetricsDefinition, sample_size: int = 5):
        self.accumulator = MetricsAccumulator(metrics_def, sample_size)

    def add_batch(self, y_true: np.ndarray, y_pred: np.ndarray, loss: float,
                  batch_data: Dict[str, np.ndarray] = None) -> None:
        self.accumulator.add_batch(y_true, y_pred, loss, batch_data)

    def get_test_summary(self) -> Dict[str, float]:
        return self.accumulator.get_metrics()

    def get_sampled_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for visualization."""
        return self.accumulator.get_sampled_data()
```

### 6. Sine-Specific Trackers

```python
# In applications/sine_metrics.py (refactored)

class SineTrainingMetricsTracker(TrainingMetricsTracker):
    """Sine training tracker with regression metrics."""

    def __init__(self, sample_size: int = 1):
        metrics_def = SineTrainingMetrics()
        super().__init__(metrics_def, sample_size)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray,
                  y_pred: np.ndarray, loss: float) -> None:
        """Sine-specific signature includes x values."""
        batch_data = {'x': x}
        super().add_batch(y_true, y_pred, loss, batch_data)

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for visualization."""
        return self.accumulator.get_sampled_data()

    def get_random_example(self, n: int = 1) -> Dict[str, np.ndarray]:
        """Sample random points from stored data."""
        viz_data = self.get_visualization_data()
        if not viz_data:
            return {}

        total_points = len(next(iter(viz_data.values())))
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}


class SineTestingMetricsTracker(TestingMetricsTracker):
    """Sine testing tracker with more comprehensive sampling."""

    def __init__(self, sample_size: int = 5):
        metrics_def = SineTestingMetrics()
        super().__init__(metrics_def, sample_size)

    def add_batch(self, x: np.ndarray, y_true: np.ndarray,
                  y_pred: np.ndarray, loss: float) -> None:
        """Sine-specific signature includes x values."""
        batch_data = {'x': x}
        super().add_batch(y_true, y_pred, loss, batch_data)

    def get_visualization_data(self) -> Dict[str, np.ndarray]:
        """Get sampled data for visualization."""
        return self.accumulator.get_sampled_data()

    def get_random_example(self, n: int = 1) -> Dict[str, np.ndarray]:
        """Sample random points from stored data."""
        viz_data = self.get_visualization_data()
        if not viz_data:
            return {}

        total_points = len(next(iter(viz_data.values())))
        sample_size = min(n, total_points)
        indices = np.random.choice(total_points, size=sample_size, replace=False)
        return {k: v[indices] for k, v in viz_data.items()}
```

## Usage Example

```python
# In scripts/sine_fitting.py (minimal changes)

# Training
train_tracker = SineTrainingMetricsTracker()  # No sampling - streaming metrics only

for epoch in range(n_epochs):
    for x, y in batches:
        out = model(x)
        loss = loss_fn(out, y)

        # Clean interface - x, y, pred, loss
        train_tracker.add_batch(x.numpy(), y.numpy(),
                               out.detach().numpy(), loss.item())

        # ... backprop ...

    # Fast - streaming metrics only, no data storage
    metrics = train_tracker.get_epoch_summary()
    mlflow.log_metric("train_mae", metrics['mae'], step=epoch)

    train_tracker.reset_epoch()


# Testing
test_tracker = SineTestingMetricsTracker(sample_size=5)  # Sample last 5 per batch for viz

for x, y in test_data:
    out = model(x)
    loss = loss_fn(out, y)
    test_tracker.add_batch(x.numpy(), y.numpy(), out.detach().numpy(), loss.item())

# Get both metrics and visualization data
metrics = test_tracker.get_test_summary()
viz_data = test_tracker.get_visualization_data()  # Has x, y_true, y_pred, residuals
```

## Benefits of This Architecture

1. **Clean Separation**: MetricsDefinition encapsulates all metric logic
2. **No Circularity**: Accumulator depends on definition (one-way dependency)
3. **Reusable**: RegressionMetricsDefinition works for any regression problem
4. **Extensible**: Easy to add new sampling policies or metric types
5. **Testable**: Can test definitions independently of accumulators
6. **Performant**: Streaming metrics computed once per batch, minimal data copying
7. **Zero-overhead training**: Training uses empty sample_fields (no data storage/copying at all!)
8. **Type-Safe**: Clear interfaces and contracts
9. **DRY**: Metric functions defined once, reused everywhere

## Migration Plan

1. Create `metric_helpers/definitions.py` with base classes
2. Refactor `regression_metrics.py` to include `RegressionMetricsDefinition`
3. Update `MetricsAccumulator` to accept `MetricsDefinition`
4. Create `SineTrainingMetrics` and `SineTestingMetrics` classes
5. Update tracker classes to use new architecture
6. Update `sine_fitting.py` training script (minimal changes)
7. Test performance - should be close to baseline!

## Future Extensions

### Non-Random Sampling
```python
class ExtremeValueSampler(MetricsDefinition):
    """Sample points with largest residuals."""

    def sample_batch(self, batch_data, k):
        residuals = np.abs(batch_data['y_true'] - batch_data['y_pred'])
        top_k_indices = np.argsort(residuals)[-k:]
        return {field: data[top_k_indices].copy()
                for field, data in batch_data.items()}
```

### Conditional Metrics
```python
class ConditionalMetrics(MetricsDefinition):
    """Compute metrics only on certain conditions."""

    def get_streaming_metrics(self):
        # Return different metrics based on data characteristics
        pass
```

### Time-Based Sampling
```python
class PeriodicSampler(MetricsDefinition):
    """Sample every Nth batch."""

    def __init__(self, period: int = 10):
        self.period = period
        self.batch_count = 0

    def sample_batch(self, batch_data, k):
        self.batch_count += 1
        if self.batch_count % self.period == 0:
            return super().sample_batch(batch_data, k)
        return {}  # No sampling this batch
```

---

## Implementation Task List

### Phase 1: Foundation Classes

#### Task 1.1: Create `metric_helpers/definitions.py`
- [ ] Create new file `src/model_tarka/metric_helpers/definitions.py`
- [ ] Import necessary types: `List, Dict, Callable, Tuple, Optional, dataclass`
- [ ] Define `StreamingMetricSpec` dataclass with fields:
  - `name: str`
  - `compute_fn: Callable[[np.ndarray, np.ndarray], float]`
  - `aggregator: str` (with options 'weighted_avg' or 'max')
- [ ] Define `MetricsDefinition` base class with abstract methods:
  - `get_streaming_metrics() -> List[StreamingMetricSpec]`
  - `get_sampled_fields() -> List[str]`
  - `sample_batch(batch_data: Dict, k: int) -> Dict` (with default "last k" implementation)
  - `compute_derived_metrics(base_metrics: Dict) -> Dict` (with empty default)
- [ ] Add comprehensive docstrings with examples

#### Task 1.2: Refactor `regression_metrics.py`
- [ ] Open `src/model_tarka/metric_helpers/regression_metrics.py`
- [ ] Import `MetricsDefinition` and `StreamingMetricSpec` from `.definitions`
- [ ] Keep existing pure functions unchanged: `compute_mae`, `compute_mse`, `compute_max_error`
- [ ] Add `RegressionMetricsDefinition` class that extends `MetricsDefinition`:
  - Constructor takes `sample_fields: List[str] = None`
  - Implement `get_streaming_metrics()` to return MAE, MSE, max_error specs
  - Implement `get_sampled_fields()` to return `self.sample_fields`
  - Implement `compute_derived_metrics()` to compute RMSE from MSE
- [ ] Add docstrings and type hints

### Phase 2: Refactor Core Accumulator

#### Task 2.1: Update `MetricsAccumulator` class
- [ ] Open `src/model_tarka/metric_helpers/accumulation.py`
- [ ] Import `MetricsDefinition` from `.definitions`
- [ ] **BREAKING CHANGE**: Update `__init__` signature:
  - Change from `__init__(self)` to `__init__(self, metrics_def: MetricsDefinition, sample_size: int = 1)`
- [ ] Replace existing implementation:
  - Remove hardcoded metric logic
  - Initialize `self.metrics_def` and `self.sample_size`
  - Keep `self.loss_sum` and `self.num_samples`
  - Initialize `self._metric_accumulators` dict by iterating over `metrics_def.get_streaming_metrics()`
  - Initialize `self._sampled_data` dict for fields from `metrics_def.get_sampled_fields()`
- [ ] Update `add_batch` signature:
  - Change to: `add_batch(y_true, y_pred, loss, batch_data: Dict = None)`
  - Remove old prediction storage logic
  - Add loop to compute streaming metrics using `metrics_def.get_streaming_metrics()`
  - Add sampling logic using `metrics_def.sample_batch()`
- [ ] Rename `get_all_predictions()` to `get_sampled_data()` and update implementation
- [ ] Rename internal method to `get_metrics()` (remove old `get_average_loss()`)
- [ ] Update `reset()` to clear new data structures
- [ ] Remove `__len__` method if no longer needed

#### Task 2.2: Update `TrainingMetricsTracker` class
- [ ] In same file (`accumulation.py`), update `TrainingMetricsTracker.__init__`:
  - Change signature to: `__init__(self, metrics_def: MetricsDefinition, sample_size: int = 1)`
  - Pass `metrics_def` and `sample_size` to `MetricsAccumulator`
- [ ] Update `add_batch` signature to accept `batch_data: Dict = None`
- [ ] Update `get_epoch_summary()` to call `self.accumulator.get_metrics()` (not `get_all_predictions()`)
- [ ] Verify `reset_epoch()` still works correctly

#### Task 2.3: Update `TestingMetricsTracker` class
- [ ] In same file (`accumulation.py`), update `TestingMetricsTracker.__init__`:
  - Change signature to: `__init__(self, metrics_def: MetricsDefinition, sample_size: int = 5)`
  - Pass `metrics_def` and larger `sample_size` to `MetricsAccumulator`
- [ ] Update `add_batch` signature to accept `batch_data: Dict = None`
- [ ] Update `get_test_summary()` to call `self.accumulator.get_metrics()`
- [ ] Add `get_sampled_data()` method that calls `self.accumulator.get_sampled_data()`

### Phase 3: Sine Application Refactoring

#### Task 3.1: Create sine-specific metrics definitions
- [ ] Open `src/model_tarka/applications/sine_metrics.py`
- [ ] Import `RegressionMetricsDefinition` from `model_tarka.metric_helpers.regression_metrics`
- [ ] Create `SineRegressionMetrics` class extending `RegressionMetricsDefinition`:
  - Default `sample_fields` to `['x', 'y_true', 'y_pred']`
  - Override `sample_batch()` to compute residuals after sampling
- [ ] Create `SineTrainingMetrics(SineRegressionMetrics)` class:
  - **Pass empty list `[]` for sample_fields** - no sampling during training!
  - Training only needs streaming metrics, not sampled data
- [ ] Create `SineTestingMetrics(SineRegressionMetrics)` class:
  - Pass `['x', 'y_true', 'y_pred']` for sample_fields
  - Testing needs sampled data for visualization

#### Task 3.2: Refactor `SineTrainingMetricsTracker`
- [ ] Update `__init__`:
  - Change to: `__init__(self, sample_size: int = 1)`
  - Create `metrics_def = SineTrainingMetrics()`
  - Call `super().__init__(metrics_def, sample_size)`
  - Remove old `self.x_batches` initialization
- [ ] Update `add_batch` signature:
  - Keep: `add_batch(self, x, y_true, y_pred, loss)`
  - Create `batch_data = {'x': x}` dict
  - Call `super().add_batch(y_true, y_pred, loss, batch_data)`
- [ ] Update `get_visualization_data()`:
  - Change to call `self.accumulator.get_sampled_data()`
  - Remove concatenation logic (already done in accumulator)
- [ ] Update `get_epoch_summary()`:
  - Change to call `self.accumulator.get_metrics()` directly
  - Remove manual metric computation (now handled by metrics definition)
- [ ] Update `get_random_example()`:
  - Use `self.get_visualization_data()` which now returns sampled data
- [ ] Remove `reset_epoch()` if it just calls super (inherit from parent)

#### Task 3.3: Refactor `SineTestingMetricsTracker`
- [ ] Update `__init__`:
  - Change to: `__init__(self, sample_size: int = 5)` (larger sample for testing)
  - Create `metrics_def = SineTestingMetrics()`
  - Call `super().__init__(metrics_def, sample_size)`
  - Remove old `self.x_batches` initialization
- [ ] Update `add_batch` (same pattern as training tracker)
- [ ] Update `get_visualization_data()` (same pattern as training tracker)
- [ ] Update `get_test_summary()` to call `self.accumulator.get_metrics()`
- [ ] Update `get_random_example()` (same pattern as training tracker)

### Phase 4: Update Training Script

#### Task 4.1: Minimal changes to `sine_fitting.py`
- [ ] Open `scripts/sine_fitting.py`
- [ ] Verify training tracker initialization (should work as-is with default `sample_size=1`)
- [ ] Verify test tracker initialization (should work as-is with default `sample_size=5`)
- [ ] Verify `add_batch` calls still match the signature (x, y_true, y_pred, loss)
- [ ] Verify `get_epoch_summary()` and `get_test_summary()` calls still work
- [ ] Verify visualization calls still work (`get_visualization_data()`, `get_random_example()`)
- [ ] **No changes should be needed if trackers are updated correctly!**

### Phase 5: Testing and Validation

#### Task 5.1: Functional testing
- [ ] Run `python scripts/sine_fitting.py --no-mlflow` to verify it works
- [ ] Check that output matches expected metrics (MAE, MSE, RMSE, max_error)
- [ ] Verify visualization is generated correctly
- [ ] Check that no errors occur during training loop

#### Task 5.2: Performance testing
- [ ] Run full training with MLflow: `python scripts/sine_fitting.py`
- [ ] Note the execution time
- [ ] Compare to baseline (target: close to 8.5s, currently at 35s)
- [ ] If still slow, profile to identify remaining bottlenecks

#### Task 5.3: Validation testing
- [ ] Verify metrics values are mathematically correct
- [ ] Spot-check that sampled data has correct shape (last k samples)
- [ ] Verify residuals are computed correctly in visualization data
- [ ] Check that epoch reset clears data properly

### Phase 6: Cleanup and Documentation

#### Task 6.1: Code cleanup
- [ ] Remove any commented-out old code
- [ ] Verify all type hints are present
- [ ] Verify all docstrings are comprehensive
- [ ] Run linter/formatter if available

#### Task 6.2: Update documentation
- [ ] Mark this design document as "Implemented" with date
- [ ] Add any lessons learned or deviations from plan
- [ ] Document actual performance improvement achieved

---

## Testing Checklist

After implementation, verify:

- [ ] **Correctness**: Metrics values match old system (within floating point precision)
- [ ] **Performance**: Training time reduced from 35s to ~10s or less
- [ ] **Memory**: Memory usage similar or lower than baseline
- [ ] **Functionality**: All visualization features still work
- [ ] **API**: Clean, intuitive interfaces for future extensions
- [ ] **No regressions**: Existing tests (if any) still pass

## Expected Outcomes

- **Performance**: 3-4x speedup compared to current (35s → 10s or less)
- **Memory**: Reduced memory footprint (only sampling, not storing all batches)
- **Code Quality**: Cleaner separation of concerns, more testable
- **Extensibility**: Easy to add new metrics or sampling policies
- **Maintainability**: Reduced code duplication, standardized interfaces
