# Labrotation: Enhancing Continual Learning with Rational Activations and EWC

This project investigates the trade-off between **stability** and **plasticity** in continual learning scenarios using the **MNIST** dataset. It implements and evaluates several model variants based on:

- **Elastic Weight Consolidation (EWC)** [Kirkpatrick et al., 2017]
- **Corrected EWC** [Huszár, 2018]
- **Rational Activation Functions** (Padé approximants)

## 📁 Figures Directory Structure

```
Labrotation/
│
├── figures/
│   └── mnist/
│       └── lambda_<λ>/
│            ├── average.png                  # Average accuracy over tasks
│            ├── heatmap.png                  # Task-by-task performance heatmap
│            └── difference_heatmaps/
│                └── <i>_<ModelA>-<ModelB>.png  # Pairwise model comparison heatmaps
```

## 🧪 Experiment Overview

### Goals
- Evaluate how EWC and rational activations influence **catastrophic forgetting**
- Visualize per-task performance and compare models using:
  - Accuracy heatmaps
  - Pairwise difference plots
  - Averaged accuracy curves

### Model Variants
| Model Name         | Description                                                                 |
|--------------------|-----------------------------------------------------------------------------|
| `LReLU`            | Leaky ReLU without regularization                                           |
| `LReLU+EWC`        | Standard EWC with Leaky ReLU                                                |
| `LReLU+EWC*`       | Corrected EWC (Bayesian formulation)                                        |
| `R-LReLU`          | Rational function initialized as Leaky ReLU                                 |
| `R+EWC`            | Rational function with standard EWC                                         |
| `R+EWC*`           | Rational function with corrected EWC                                        |
| `R+EWC-nonact`     | Rational with EWC, excluding activation weights from regularization         |
| `R+EWC*-nonact`    | Rational with corrected EWC, excluding activation weights                   |

### Datasets
- **Permuted MNIST**: Sequential learning on n tasks, each with a unique pixel permutation
- **Permuted fashion MNIST**: Sequential learning on 50 tasks, each with a unique pixel permutation
- **Combination of the previous two**: Sequential learning on 25 permuted MNIST tasks followed by 25 permuted fashion MNIST tasks, each with a unique pixel permutation

### Regularization & Hyperparameters
- `lambda`: EWC regularization strength (e.g., `10`, `100`)
- `lr`: Learning rate used during training (e.g., `5e-4`)

## 📊 Visualizations
Each model configuration is analyzed using:

- **Average Accuracy Curve (`average.png`)**: Shows model's average accuracy across all tasks as training progresses.
- **Task-wise Accuracy Heatmap (`heatmap.png`)**: Grid where rows = train tasks, columns = test tasks. Diagonals represent plasticity; bottom-left indicates stability.
- **Pairwise Difference Heatmaps**: Visual comparison between model pairs. Blue = better performance of first model; Red = worse.