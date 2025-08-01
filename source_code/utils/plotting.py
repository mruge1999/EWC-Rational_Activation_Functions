import matplotlib.pyplot as plt
import seaborn as sns
import os
import ast
import pandas as pd
import math
import numpy as np

model_styles = {
    "LReLU": {"color": "#E69F00", "linestyle": "solid"},
    "LReLU+EWC": {"color": "#004D40", "linestyle": "dashed"},
    "LReLU+EWC*": {"color": "#D81B60", "linestyle": "dotted"},
    "R-LReLU": {"color": "#3A0808", "linestyle": "solid"},
    "R+EWC": {"color": "#F0E442", "linestyle": "dashed"},
    "R+EWC*": {"color": "#0072B2", "linestyle": "dotted"},
    "R+EWC-nonact": {"color": "#D55E00", "linestyle": "dashdot"},
    "R+EWC*-nonact": {"color": "#CC79A7", "linestyle": "dashdot"},
}
lambda_model_styles = {
    "lam = 1": {"color": "#E69F00", "linestyle": "solid"},
    "lam = 10": {"color": "#004D40", "linestyle": "dashed"},
    "lam = 100": {"color": "#D81B60", "linestyle": "dotted"},
    "lam = 500": {"color": "#3A0808", "linestyle": "solid"},
    "lam = 1000": {"color": "#F0E442", "linestyle": "dashed"},
    "lam = 5000": {"color": "#0072B2", "linestyle": "dotted"},
    "lam = 10000": {"color": "#D55E00", "linestyle": "dashdot"},
    "lam = 100000": {"color": "#CC79A7", "linestyle": "dashdot"},
}
task_model_styles = {
    "mnist": {"color": "#E69F00", "linestyle": "solid"},
    "fashion": {"color": "#F0E442", "linestyle": "dashed"},
    "combined": {"color": "#0072B2", "linestyle": "dotted"},
}


def plot_taskwise_learning_average(
    average_results,
    save_path,
    lam,
    dpi=300,
    datadir="combined",
    lambda_compare=False,
    task_compare=False,
):

    os.makedirs(save_path, exist_ok=True)
    plt.figure(figsize=(9, 6))

    max_tasks = max(len(performances) for performances in average_results.values())
    # x_ticks = list(range(1, max_tasks + 1))
    x_ticks = list(range(0, max_tasks + 1, 5))

    for model_name, performances in average_results.items():
        tasks = list(range(1, len(performances) + 1))
        auc = np.trapezoid(performances, x=tasks)
        max_auc = 100 * (tasks[-1] - tasks[0])
        norm_auc = auc / max_auc if max_auc > 0 else 0
        label = f"{model_name} (AUC = {norm_auc:.3f})"
        if lambda_compare:
            style = lambda_model_styles.get(
                model_name, {"color": "gray", "linestyle": "solid"}
            )
        elif task_compare:
            style = task_model_styles.get(
                model_name, {"color": "gray", "linestyle": "solid"}
            )
        else:
            style = model_styles.get(
                model_name, {"color": "gray", "linestyle": "solid"}
            )

        plt.plot(
            tasks,
            performances,
            linewidth=2,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
        )

    plt.xlabel("Number of Tasks Learned", fontsize=14)
    plt.ylabel("Average Accuracy on Learned Tasks (%)", fontsize=14)
    if lam:
        title = f"λ = {lam}"
        plt.title(title, fontsize=20, weight="bold")
    plt.legend(title="Model (AUC)", fontsize=12)
    plt.grid(False)
    plt.xticks(ticks=x_ticks, fontsize=14)
    plt.yticks(fontsize=14)

    if datadir == "combined":
        plt.axvline(x=25, color="red", linestyle="--", linewidth=2)

        # plt.subplots_adjust(bottom=0.25)

        plt.text(
            0.98,
            0.98,
            "Red dashed line: MNIST → Fashion MNIST",
            transform=plt.gca().transAxes,
            fontsize=14,
            color="red",
            ha="right",
            va="top",
            bbox=dict(
                facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.3"
            ),
        )

    plt.tight_layout()

    plt.savefig(os.path.join(save_path, "average.png"), dpi=dpi)
    plt.close()
    print(f"Plot saved to {save_path}")


def plot_model_heatmaps_subplots(
    results, save_path, dpi=200, stability=False, annotate=True, datadir="combined"
):
    os.makedirs(save_path, exist_ok=True)
    cmap = sns.color_palette("Blues", as_cmap=True)

    num_models = len(results)
    if num_models > 4:
        rows = 2
    else:
        rows = 1
    cols = math.ceil(num_models / rows)

    fig, axes = plt.subplots(
        rows, cols, figsize=(10 * cols, 10 * rows + 5), constrained_layout=True
    )
    axes = axes.flatten() if num_models > 1 else [axes]

    for idx, (model_name, df) in enumerate(results.items()):
        df = df.copy()
        df.index = range(1, len(df) + 1)
        df.columns = range(1, len(df.columns) + 1)

        ax = axes[idx]
        im = ax.imshow(
            df.values,
            cmap=cmap,
            aspect="equal",
            # interpolation="nearest",
            origin="upper",
            vmin=df.values.min(),
            vmax=df.values.max(),
        )

        if datadir == "combined":
            ax.axvline(x=25, color="red", linestyle="-", linewidth=2)

            # Add footnote text in red
            fig.text(
                0.15,
                0.02,
                "*Red line: MNIST → Fashion MNIST",
                ha="center",
                va="bottom",
                fontsize=25,
                color="red",
                style="italic",
            )

        ax.set_title(model_name, fontsize=25, weight="bold")
        ax.set_xlabel("Eval Task", fontsize=20)
        ax.set_ylabel("Train Task", fontsize=20)

        max_tick = max(df.shape) + 1
        ticks = list(range(0, max_tick + 1, 5))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(ticks, fontsize=24)
        ax.set_yticklabels(ticks, fontsize=24)

    cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.04, pad=0.01)
    cbar.ax.tick_params(labelsize=20)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.savefig(os.path.join(save_path, "heatmap.png"), dpi=dpi)
    plt.close()
    print(f"Saved combined heatmap figure to {save_path}")


def plot_model_difference_heatmap(
    diff_df, title, save_path=".", fname="", dpi=200, annotate=True, datadir="combined"
):
    cmap = sns.color_palette("RdBu", as_cmap=True)

    diff_df = diff_df.copy()
    diff_df.index = range(1, len(diff_df) + 1)
    diff_df.columns = range(1, len(diff_df.columns) + 1)

    mask = np.triu(np.ones_like(diff_df, dtype=bool), k=1)

    max_tick = max(diff_df.shape) + 1
    ticks = list(range(0, max_tick + 1, 5))

    plt.figure(figsize=(24, 20))
    ax = sns.heatmap(
        diff_df,
        cmap=cmap,
        mask=mask,
        annot=annotate,
        fmt=".1f",
        cbar=True,
        xticklabels=True,
        yticklabels=True,
        # linewidths=0.5,
        # linecolor="gray",
        center=0,
    )

    if datadir == "combined":
        plt.axvline(x=26, color="red", linestyle="-", linewidth=2)

        # plt.subplots_adjust(bottom=0.25)

        plt.text(
            0.98,
            0.98,
            "Red line: MNIST → Fashion MNIST",
            transform=plt.gca().transAxes,
            fontsize=24,
            color="red",
            ha="right",
            va="top",
            bbox=dict(
                facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.3"
            ),
        )

    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(labelsize=24)

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, fontsize=24)
    ax.set_yticklabels(ticks, fontsize=24)

    ax.set_xlabel("Evaluation Task", fontsize=30)
    ax.set_ylabel("Training Task", fontsize=30)
    if title:
        ax.set_title(title, fontsize=30, weight="bold")

    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, fname), dpi=dpi)
    plt.close()
    print(f"Saved heatmap for {title} to {save_path}")


def plot_loss_single_task(train_loss_path, valid_loss_path, task_idx):
    dpi = 200
    figsize = (8, 4)

    # Load CSV and skip header
    train_df = pd.read_csv(train_loss_path, header=None, skiprows=1)
    if valid_loss_path:
        valid_df = pd.read_csv(valid_loss_path, header=None, skiprows=1)

    # Extract and clean loss strings
    raw_train_loss_str = train_df.iloc[task_idx, 1]
    if valid_loss_path:
        raw_valid_loss_str = valid_df.iloc[task_idx, 1]

    train_cleaned_str = raw_train_loss_str.strip().strip('"')
    if valid_loss_path:
        valid_cleaned_str = raw_valid_loss_str.strip().strip('"')

    try:
        train_loss_list = ast.literal_eval(train_cleaned_str)
        if valid_loss_path:
            valid_loss_list = ast.literal_eval(valid_cleaned_str)
    except Exception as e:
        print(f"Error parsing task {task_idx}: {e}")
        return

    # Plot
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(train_loss_list, label="Train loss", linewidth=1)
    if valid_loss_path:
        plt.plot(valid_loss_list, label="Validation loss", linewidth=1)
    plt.title(f"Task {task_idx} Loss Curve", fontsize=12)
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Loss", fontsize=10)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
