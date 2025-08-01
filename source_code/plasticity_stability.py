import os
import pandas as pd
import matplotlib.pyplot as plt
import paths
import constants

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


def compute_scores(base_path):
    scores = {}
    model_files = [f for f in os.listdir(base_path) if f.endswith(".csv")]

    for file in model_files:
        file_path = os.path.join(base_path, file)
        df = pd.read_csv(file_path, index_col=0)

        plasticity_values = []
        stability_values = []

        for i in range(1, 51):
            row_label = f"training task {i}"
            col_label = f"task {i}"

            # Plasticity
            plasticity_values.append(df.loc[row_label, col_label])

            # Stability
            if i > 1:
                past_tasks = [f"task {j}" for j in range(1, i)]
                stability_values.append(df.loc[row_label, past_tasks].mean())

        plasticity = sum(plasticity_values) / len(plasticity_values)
        stability = sum(stability_values) / len(stability_values)

        scores[file.replace(".csv", "")] = {
            "Plasticity": plasticity,
            "Stability": stability,
        }

    return pd.DataFrame(scores).T.reset_index().rename(columns={"index": "Model"})


import numpy as np


def plot_scores(
    score_df,
    lam,
    lr,
    save_path,
    dpi=300,
    xlim=None,
    ylim=None,
    xtick_interval=None,
    ytick_interval=None,
):
    os.makedirs(save_path, exist_ok=True)
    score_df["score"] = score_df["Plasticity"] * score_df["Stability"]
    best_idx = score_df["score"].idxmax()

    plt.figure(figsize=(10, 5))

    for i, row in score_df.iterrows():
        model_name = row["Model"]
        style = model_styles.get(model_name, {"color": "gray"})
        marker = "*" if i == best_idx else "o"
        label = f"{model_name} (best tradeoff)" if i == best_idx else model_name

        plt.scatter(
            row["Stability"],
            row["Plasticity"],
            label=label,
            s=200 if i == best_idx else 100,
            color=style["color"],
            marker=marker,
        )

    plt.ylabel("Plasticity (avg accuracy on current task)")
    plt.xlabel("Stability (avg accuracy on previous tasks)")

    # Set axis ranges
    if xlim:
        plt.xlim(xlim)
    if ylim:
        plt.ylim(ylim)

    # Set axis tick intervals
    if xtick_interval and xlim:
        plt.xticks(np.arange(xlim[0], xlim[1] + xtick_interval, xtick_interval))
    if ytick_interval and ylim:
        plt.yticks(np.arange(ylim[0], ylim[1] + ytick_interval, ytick_interval))

    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"{lr}.png"), dpi=dpi)
    plt.close()


if __name__ == "__main__":
    datadirs = ["mnist", "fashion", "combined"]
    for data_dir in datadirs:
        for lr in constants.LRS:
            for lambda_ewc in constants.LAMBDAS:
                SAVE_PATH = (
                    paths.FIGURES_DIR
                    / data_dir
                    / "stability_plasticity"
                    / f"lambda_{lambda_ewc}"
                    / f"lr_{lr:.0e}"
                )
                root_dir = (
                    paths.CSV_DIR
                    / data_dir
                    / f"tasks_{constants.NUM_TASKS}"
                    / f"epochs_{constants.EPOCHS}"
                )

                base_path = os.path.join(
                    root_dir, f"lambda_{lambda_ewc}", "sgd", f"lr_{lr:.0e}"
                )

                if not os.path.exists(base_path):
                    raise FileNotFoundError(f"Path not found: {base_path}")

                scores_df = compute_scores(base_path)
                plot_scores(
                    scores_df,
                    lambda_ewc,
                    lr,
                    SAVE_PATH,
                    xlim=(65, 95),
                    ylim=(80, 95),
                    xtick_interval=5,
                    ytick_interval=5,
                )
