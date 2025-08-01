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
lams = [1, 10, 100, 500, 1000]
epochs = 30
num_tasks = 50
base_p = paths.CSV_DIR / "combined" / f"tasks_{num_tasks}" / f"epochs_{epochs}"

fnames = [
    "leaky ReLU.csv",
    "EWC leaky ReLU.csv",
    "EWC corrected leaky ReLU.csv",
    "rational activation.csv",
    "EWC rational activation.csv",
    "EWC corrected rational activation.csv",
]
for lam in lams:
    for fname in fnames:
        model_paths = [
            (base_p / f"lambda_{lam}" / opt / "lr_1e-03" / f"{fname}", "lr = 1e-03"),
            (base_p / f"lambda_{lam}" / opt / "lr_5e-04" / f"{fname}", "lr = 5e-04"),
            # (base_p / f"lambda_{lam}" / opt / "lr_1e-04" / f"{fname}", "lr = 1e-04"),
        ]

        results = load_results_from_csv(model_paths)

        for model_name, results_df in results.items():
            results[model_name] = results_df.iloc[1:]

        SAVE_PATH = (
            paths.FIGURES_DIR
            / "combined"
            / f"tasks_{num_tasks}"
            / f"epochs_{epochs}"
            / "lr_comparison"
            / opt
            / f"lambda_{lam}"
            / fname[0:-4]
        )

        avg_results = average_results(results)

        plot_taskwise_learning_average(avg_results, SAVE_PATH, lam=lam)
