# model-tarka

A PyTorch framework for training supervised learning models with built-in experiment tracking and checkpointing. Get started quickly with included examples (sine wave regression, MNIST classification) or build your own applications.

**About the name**:
model‑tarka takes its name from tarka, the cooking technique of frying spices in hot oil to create a flavorful base for a dish. In the same way, model‑tarka provides a flavorful base to build your own deep learning “recipes”.

## Installation

**Prerequisites**: Python 3.13+ and [uv](https://github.com/astral-sh/uv)

```bash
# Clone and install
git clone <repository-url>
cd model_tarka

# Setup with uv
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .
```

## Quick Start: Train Your First Model

### Option 1: Interactive (IPython/Jupyter)

Start IPython:
```bash
.venv/bin/ipython
```

Train the MNIST classifier:
```python
from model_tarka.applications.mnist import setup_mnist_workflow
from model_tarka.applications.mnist.config import MNISTModelConfig
from model_tarka.workflow import RuntimeMode

# Configure your model
config = MNISTModelConfig(
    n_epochs=10,
    learning_rate=0.001,
    batch_size=64
)

# Setup and run
runner = setup_mnist_workflow(config, enable_mlflow=True)
runner.run(RuntimeMode.FULL)  # Trains and tests the model
```

After training completes:
- Model is automatically saved to MLflow
- Test metrics are displayed
- Run `mlflow ui` to view results at http://localhost:5000

### Option 2: Command Line Scripts

```bash
# Train MNIST
python scripts/mnist_classification.py

# Train sine wave model
python scripts/sine_fitting.py

# Quick experiment without MLflow tracking
python scripts/mnist_classification.py --no-mlflow
```

## Typical Workflow: Building a Model

### 1. Choose Your Approach

**Interactive (IPython/Jupyter)** - Best for:
- Experimenting with hyperparameters
- Iterative development
- Inspecting results immediately
- Working in notebooks

**Script-based (CLI)** - Best for:
- Production runs
- Batch processing multiple configs
- Running on remote servers
- Reproducible pipelines

### 2. Configure Your Model

All configuration happens through a config object:

```python
from model_tarka.applications.mnist.config import MNISTModelConfig

# Start with defaults
config = MNISTModelConfig()

# Or customize
config = MNISTModelConfig(
    # Training
    n_epochs=20,
    learning_rate=0.001,
    batch_size=128,

    # Architecture
    hidden_units_1=256,
    hidden_units_2=128,
    dropout_rate=0.3
)
```

### 3. Run Training

```python
from model_tarka.applications.mnist import setup_mnist_workflow
from model_tarka.workflow import RuntimeMode

# Create runner
runner = setup_mnist_workflow(config, enable_mlflow=True)

# Full training + testing
runner.run(RuntimeMode.FULL)
```

### 4. View Results in MLflow

By default, all runs are logged to MLflow (unless you set `enable_mlflow=False`):

```bash
mlflow ui
# Open http://localhost:5000
```

MLflow tracks:
- All hyperparameters
- Training loss per epoch
- Test metrics (accuracy, confusion matrix, etc.)
- Model checkpoints
- Visualization plots

## Working with Trained Models

### Test an Existing Model

Use a saved checkpoint to test without retraining:

```python
from model_tarka.applications.mnist import setup_mnist_workflow
from model_tarka.applications.mnist.config import MNISTModelConfig
from model_tarka.workflow import RuntimeMode

# Use same config as training
config = MNISTModelConfig()
runner = setup_mnist_workflow(config, enable_mlflow=True)

# Test only - loads checkpoint
runner.run(RuntimeMode.TEST_ONLY, run_id="your-run-id")
```

Or via command line:
```bash
python scripts/mnist_classification.py --test-only --run-id your-run-id
```

### Load Model for Deployment

Extract a trained model from MLflow:

```python
import torch
from model_tarka.applications.mnist.model import MNISTModel
from model_tarka.applications.mnist.config import MNISTModelConfig

# Load checkpoint
run_id = "your-run-id"
checkpoint_path = f"mlruns/0/{run_id}/artifacts/model_checkpoint.pth"

# Recreate model (use same config as training)
config = MNISTModelConfig()
model = MNISTModel(config)

# Load weights
checkpoint = torch.load(checkpoint_path)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Now use it for predictions
with torch.no_grad():
    predictions = model(your_data)
```

Once loaded, deploy however you like:
- Export to ONNX: `torch.onnx.export(model, ...)`
- Save as TorchScript: `torch.jit.save(...)`
- Serve with Flask/FastAPI
- Use with TorchServe

### Split Training and Testing

For long training runs, save the checkpoint and test later:

```python
# Step 1: Train and save
config = MNISTModelConfig(n_epochs=100)
runner = setup_mnist_workflow(config, enable_mlflow=True)
runner.run(RuntimeMode.TRAIN_ONLY)
# Note the run_id from output

# Step 2: Later, test the saved model
runner.run(RuntimeMode.TEST_ONLY, run_id="saved-run-id")
```

## Included Examples

### MNIST Digit Classification

10-class classifier for handwritten digits.

**Typical config:**
```python
config = MNISTModelConfig(
    n_epochs=10,
    hidden_units_1=128,
    hidden_units_2=32,
    dropout_rate=0.2,
    learning_rate=0.001,
    batch_size=64
)
```

**Expected results:** ~97-98% test accuracy

### Sine Wave Fitting (Regression)

Simple regression: fit a noisy sine wave.

**Typical config:**
```python
from model_tarka.applications.sine_lookup.config import SineModelConfig

config = SineModelConfig(
    n_epochs=50,
    hidden_units=64,
    learning_rate=0.001
)
```

**Expected results:** MAE < 0.1, MSE < 0.02

## Creating Your Own Application

Want to train a model on your own problem? Follow the structure of existing applications:

```
applications/your_app/
├── __init__.py           # Export setup function
├── config.py             # Hyperparameters dataclass
├── model.py              # PyTorch model definition
├── data.py               # Data loading
├── metrics.py            # Evaluation functions
├── visualization.py      # Plotting
└── generate_runner.py    # Workflow setup
```

### Minimal Example

**1. Define config (`config.py`):**
```python
from dataclasses import dataclass

@dataclass
class MyModelConfig:
    n_epochs: int = 10
    learning_rate: float = 0.001
```

**2. Define model (`model.py`):**
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Your architecture here

    def forward(self, x):
        # Your forward pass
        return x

myLoss = torch.nn.MSELoss  # Or your loss function
```

**3. Load data (`data.py`):**
```python
def load_data(config):
    # Your data loading logic
    return train_loader, test_loader
```

**4. Define metrics (`metrics.py`):**
```python
import numpy as np

def compute_accuracy(y_true, y_pred):
    # Accept NumPy arrays, return float
    return float(np.mean(y_true == y_pred))
```

**5. Create visualizations (`visualization.py`):**
```python
def plot_results(metrics, predictions):
    # Your plotting logic
    pass
```

**6. Wire it together (`generate_runner.py`):**
```python
from model_tarka.workflow import SupervisedWorkflowRunner
# ... import other components

def setup_my_workflow(config, enable_mlflow=True):
    # Connect all pieces
    return SupervisedWorkflowRunner(...)
```

See `applications/sine_lookup/` or `applications/mnist/` for complete working examples.

**Note:** You don't need to understand the workflow internals - just follow the template. The framework handles training loops, checkpointing, and MLflow logging automatically.

For more details, see `documentation/module_dependencies.md`.

## Advanced: Runtime Modes

The framework supports three execution modes:

```python
from model_tarka.workflow import RuntimeMode

# FULL: Train then test (default)
runner.run(RuntimeMode.FULL)

# TRAIN_ONLY: Just train and save checkpoint
runner.run(RuntimeMode.TRAIN_ONLY)

# TEST_ONLY: Load checkpoint and test
runner.run(RuntimeMode.TEST_ONLY, run_id="your-run-id")
```

## Tips for Model Development

1. **Start with MLflow disabled** for quick iterations:
   ```python
   runner = setup_mnist_workflow(config, enable_mlflow=False)
   ```

2. **Use small epochs first** to verify everything works:
   ```python
   config = MNISTModelConfig(n_epochs=2)
   ```

3. **Check your config before running**:
   ```python
   print(config.to_dict())
   ```

4. **Compare experiments in MLflow UI** to find best hyperparameters

5. **Save important run IDs** for later testing/deployment

## Testing

Run tests to verify installation:

```bash
.venv/bin/python -m pytest tests/ -v
```

## Documentation

- **`CLAUDE.md`** - Quick reference for framework conventions
- **`documentation/`** - Technical architecture details (for framework developers)

## Project Structure

```
model_tarka/
├── src/model_tarka/
│   ├── applications/      # Your models live here
│   │   ├── mnist/         # Example: MNIST classifier
│   │   └── sine_lookup/   # Example: Sine wave regression
│   ├── workflow/          # Training orchestration (you don't modify this)
│   └── metric_helpers/    # Metric computations (you don't modify this)
├── scripts/               # Optional CLI wrappers
└── tests/                 # Unit tests
```

**As a model developer**, you primarily work in `applications/` - the workflow and metrics modules handle the rest automatically.

## Need Help?

- Check example applications: `applications/sine_lookup/`, `applications/mnist/`
- Read interactive usage guide: `documentation/ipython_usage.md`
- Review configuration examples above
- Browse MLflow UI to see what's being tracked

## License

MIT License (see license.txt file)