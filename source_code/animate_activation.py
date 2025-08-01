import matplotlib.pyplot as plt
import constants

constants.CUDA = False

from utils.load_data import get_dataloaders, get_result_table
import models
import paths


def format_polynomial(coeffs):
    terms = []
    degree = len(coeffs) - 1
    for i, c in enumerate(coeffs):
        power = degree - i
        if abs(c) < 1e-4:
            continue
        c_str = f"\\mathbf{{{c:.2f}}}"  # Make coefficient bold
        if power == 0:
            terms.append(f"{c_str}")
        elif power == 1:
            terms.append(f"{c_str}x")
        else:
            terms.append(f"{c_str}x^{power}")
    return " + ".join(terms)


def save_rational_layer_plot(model, x_range, y_range, filename=None, title="", ax=None):
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from rational.torch import Rational

    x = np.linspace(*x_range, 500, dtype=np.float32)
    x_tensor = torch.from_numpy(x).unsqueeze(1).to(model.device)

    # Find first Rational activation
    rational = None
    for act in model.net.activations:
        if isinstance(act, Rational):
            rational = act
            break

    if rational is None:
        raise ValueError("No Rational activation function found in the model.")

    with torch.no_grad():
        y = rational(x_tensor).cpu().numpy()

    # Get numerator and denominator coefficients
    # Old (causing AttributeError)

    num = rational.numerator.detach().cpu().numpy().flatten()
    den = rational.denominator.detach().cpu().numpy().flatten()

    ratio_str = f"$\\frac{{{format_polynomial(num)}}}{{{format_polynomial(den)}}}$"

    # Create subplot if none passed
    own_fig = False
    if ax is None:
        fig, ax = plt.subplots()
        own_fig = True

    ax.plot(x, y)
    ax.set_title(title, fontsize=16)
    ax.set_ylim(*y_range)
    ax.set_xlim(*x_range)
    ax.set_xticks(np.linspace(*x_range, 5))
    ax.set_yticks(np.linspace(*y_range, 5))
    ax.tick_params(labelsize=8)
    ax.grid(False)

    ax.annotate(
        ratio_str,
        xy=(0.5, -0.2),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=12,
    )

    if filename and own_fig:
        fig.savefig(filename)
        plt.close(fig)


# --- Settings ---
lr = 5e-3
lambda_ewc = 100
x_range = (-6, 6)
y_range = (-6, 6)

# model = models.build_rational_ewc_corrected(lr=lr, lambda_ewc=lambda_ewc)
model = models.build_rational_mlp(lr=lr)

SAVE_DIR = (
    paths.RATIONAL_DIR
    / "combined"
    / f"epochs_{constants.EPOCHS}"
    / f"lambda_{lambda_ewc}"
    / "sgd"
    / f"lr_{lr:.0e}"
    / model.name
)
SAVE_DIR.mkdir(parents=True, exist_ok=True)

data = get_dataloaders(
    train_batchsize=constants.TRAIN_BATCHSIZE,
    test_batchsize=constants.TEST_BATCHSIZE,
    num_tasks=constants.NUM_TASKS,
    data_dir="combined",
)
results = get_result_table(constants.NUM_TASKS)
model.test_all_tasks(data, results, task_idx=0)

# Plot at checkpoints (e.g., before training and every 10 tasks)
# Define checkpoints and custom titles
plot_tasks = [0, 10, 20]
plot_titles = [
    "Before training",
    "After permuted MNIST",
    "After permuted Fashion MNIST",
]

fig, axes = plt.subplots(
    1,
    len(plot_tasks),
    figsize=(12, 4),  # taller figure
    constrained_layout=True,
)

# Initial plot (before training)
save_rational_layer_plot(
    model=model,
    x_range=x_range,
    y_range=y_range,
    filename=None,
    title=plot_titles[0],
    ax=axes[0],
)

# Training loop
for i, (train_loader, _, _) in enumerate(data.values()):
    model.reset_optimizer()

    for epoch in range(1, constants.EPOCHS + 1):
        print(
            f"Epoch {epoch:02d}/{constants.EPOCHS} | Task: {i + 1}",
            end="\r",
            flush=True,
        )
        model.train(train_loader)

    model.test_all_tasks(data, results, task_idx=i + 1)

    if isinstance(model, (models.EWC, models.EWC_CorrectedAnchor)):
        model.compute_fisher_and_store(train_loader)

    if (i + 1) in plot_tasks:
        idx = plot_tasks.index(i + 1)
        save_rational_layer_plot(
            model=model,
            x_range=x_range,
            y_range=y_range,
            filename=None,
            title=plot_titles[idx],
            ax=axes[idx],
        )

plt.savefig(SAVE_DIR / f"{model.name}.png", dpi=300)
plt.show()
