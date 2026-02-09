# Workflow Refinements: Module Organization

## Overview

After implementing the template pattern in Phase 2, we identified an opportunity to improve the organization of application-specific code by consolidating scattered files into cohesive modules.

## Changes Made

### Before: Flat File Structure

```
applications/
├── sine_model.py           # Mixed: model architecture + dataset
├── sine_config.py          # Configuration
├── sine_metrics.py         # Metrics
└── sine_visualization.py   # Visualization
```

**Problems:**
- Files scattered at top level (doesn't scale with multiple applications)
- `sine_model.py` mixed concerns (model + data in same file)
- Function-based API: `sinmodel()`, `sindata()` (lowercase, inconsistent)
- Model creation required extracting specific config fields: `sinmodel(config.hidden_units)`

### After: Module-Based Structure

```
applications/
└── sine_lookup/            # One directory per application
    ├── __init__.py         # Public API (minimal)
    ├── model.py            # SineModel class + sineLoss
    ├── data.py             # SineData class
    ├── config.py           # SineModelConfig dataclass
    ├── metrics.py          # Metrics trackers
    └── visualization.py    # Plotting functions
```

**Improvements:**
- ✅ Clear namespace: Each application is a self-contained module
- ✅ Separation of concerns: Model and data in separate files
- ✅ Consistent naming: PascalCase classes (`SineModel`, `SineData`)
- ✅ Better encapsulation: Model takes full `config` object
- ✅ Scalability: Easy to add more applications without clutter

## API Changes

### Model Creation

**Before:**
```python
import model_tarka.applications.sine_model as smod

model = smod.sinmodel(config.hidden_units)  # Function, lowercase, extracts field
```

**After:**
```python
import model_tarka.applications.sine_lookup.model as smod

model = smod.SineModel(config)  # Class, PascalCase, takes full config
```

**Benefit:** Model constructor can access any config field it needs without modifying the creation function.

### Data Creation

**Before:**
```python
train_data = smod.sindata(config.n_train_samples)  # Function from model module
```

**After:**
```python
import model_tarka.applications.sine_lookup.data as sdat

train_data = sdat.SineData(config.n_train_samples)  # Class from data module
```

**Benefit:** Clear separation - data is in its own module, follows PyTorch conventions.

### Imports in Driver Script

**Before:**
```python
import model_tarka.applications.sine_model as smod
import model_tarka.applications.sine_metrics as sine_metrics
import model_tarka.applications.sine_visualization as sine_viz
from model_tarka.applications.sine_config import SineModelConfig
```

**After:**
```python
import model_tarka.applications.sine_lookup.data as sdat
import model_tarka.applications.sine_lookup.model as smod
import model_tarka.applications.sine_lookup.metrics as sine_metrics
import model_tarka.applications.sine_lookup.visualization as sine_viz
from model_tarka.applications.sine_lookup.config import SineModelConfig
```

**Benefit:** Clear hierarchical structure - all imports come from `sine_lookup` module.

## Design Rationale

### Alignment with PyTorch Conventions

PyTorch separates model and data:
- `torch.nn` - Neural network modules
- `torch.utils.data` - Dataset and DataLoader utilities

Our structure follows this pattern:
- `model.py` - Model architecture (analogous to `torch.nn`)
- `data.py` - Dataset class (analogous to `torch.utils.data`)

### Alignment with Original Design Proposal

From `workflow.md` (section 6):

> **Proposed Structure**
> ```
> applications/sine/
> ├── __init__.py
> ├── config.py
> ├── model.py              # SineModel (architecture + training logic)
> ├── data.py               # sindata, data loading utilities
> ├── metrics.py
> ├── visualization.py
> └── experiment.py
> ```

We implemented this (without `experiment.py` since we use the template pattern instead).

### Scalability for Multiple Applications

**Flat structure doesn't scale:**
```
applications/
├── sine_model.py
├── sine_config.py
├── mnist_model.py
├── mnist_config.py
├── transformer_model.py
├── transformer_config.py
└── ... (16+ files for 4 applications)
```

**Module structure scales cleanly:**
```
applications/
├── sine_lookup/
│   ├── model.py
│   ├── data.py
│   └── ...
├── mnist/
│   ├── model.py
│   ├── data.py
│   └── ...
└── transformer/
    ├── model.py
    ├── data.py
    └── ...
```

## Migration Path for New Applications

When creating a new application:

1. **Copy the template directory:**
   ```bash
   cp -r applications/sine_lookup applications/your_app
   ```

2. **Modify files in `applications/your_app/`:**
   - `model.py` - Define your model architecture
   - `data.py` - Define your dataset class
   - `config.py` - Define your hyperparameters
   - `metrics.py` - Define your metrics trackers
   - `visualization.py` - Define your plotting functions

3. **Copy and modify driver script:**
   ```bash
   cp scripts/fitting.py scripts/your_app_fitting.py
   ```

   **Note**: Use `fitting.py` (pristine template) not `sine_fitting.py` (sine runner).

   Update APPLICATION CONFIGURATION section:
   ```python
   import model_tarka.applications.your_app.data as data_module
   import model_tarka.applications.your_app.model as model_module
   # ... etc
   ```

## Naming Conventions Established

### Classes (PascalCase)
- `SineModel` - Model architecture
- `SineData` - Dataset class
- `SineModelConfig` - Configuration dataclass
- `SineTrainingMetricsTracker` - Metrics tracker
- `SineTestingMetricsTracker` - Metrics tracker

### Functions (snake_case)
- `create_sine_prediction_plot()` - Visualization function
- `create_model()` - Creation function in driver script
- `create_train_data()` - Creation function in driver script

### Module References (lowercase with underscore)
- `sineLoss` - Reference to loss function class (torch.nn.MSELoss)

## Benefits Summary

1. **Clarity**: One directory per application, easy to find related code
2. **Separation of Concerns**: Model and data are distinct files
3. **Consistency**: PascalCase for classes, snake_case for functions
4. **Encapsulation**: Model takes full config, not extracted fields
5. **Scalability**: Structure supports many applications without clutter
6. **Alignment**: Matches PyTorch conventions and original design proposal
7. **Template-Ready**: Easy to copy entire module for new applications

## Next Steps

With this refined structure in place, we're ready to:

1. **Validate the template** by creating a second application
2. **Test the scalability** - does copying `sine_lookup/` make it easy to create new apps?
3. **Refine further** based on real usage patterns
4. **Document best practices** for application module development

## Conclusion

This refinement moves from a flat, function-based approach to a structured, class-based organization that:
- Scales to multiple applications
- Follows Python and PyTorch conventions
- Makes the template pattern even more effective
- Provides clear boundaries for application-specific code

The combination of **module-based organization** + **template pattern driver script** creates a robust foundation for rapid application development.
