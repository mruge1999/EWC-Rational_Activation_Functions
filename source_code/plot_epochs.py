import pandas as pd
import paths
from utils.analysis import average_results
from utils.plotting import plot_taskwise_learning_average


def load_results_from_csv(model_paths):
    results_dict = {}
    for filepath, lam in model_paths:
        print(f"loading model from: {filepath}")
        print(f"loading {lam}")
        df = pd.read_csv(filepath, index_col=0)
        results_dict[lam] = df
    return results_dict


opt = "sgd"
lam = 100
epochs = 30
lr = 1e-3
base_p = paths.CSV_DIR / "with_fashion_correct" / "tasks_50"

fnames = [
    "leaky ReLU.csv",
    "EWC leaky ReLU.csv",
    "EWC corrected leaky ReLU.csv",
    "rational activation.csv",
    "EWC rational activation.csv",
    "EWC corrected rational activation.csv",
]

for fname in fnames:
    model_paths = [
        (
            base_p / "epochs_30" / f"lambda_{lam}" / opt / f"lr_{lr:.0e}" / f"{fname}",
            "epochs = 30",
        ),
        (
            base_p / "epochs_50" / f"lambda_{lam}" / opt / f"lr_{lr:.0e}" / f"{fname}",
            "epochs = 50",
        ),
        (
            base_p / "epochs_100" / f"lambda_{lam}" / opt / f"lr_{lr:.0e}" / f"{fname}",
            "epochs = 100",
        ),
    ]

    results = load_results_from_csv(model_paths)

    for model_name, results_df in results.items():
        results[model_name] = results_df.iloc[1:]

    SAVE_PATH = (
        paths.FIGURES_DIR
        / "with_fashion_correct"
        / "tasks_50"
        / "epochs_comparison"
        / opt
        / f"lambda_{lam}"
        / f"lr_{lr:.0e}"
        / fname[0:-4]
    )

    avg_results = average_results(results)

    plot_taskwise_learning_average(avg_results, SAVE_PATH, lam=lam, lr=lr)
