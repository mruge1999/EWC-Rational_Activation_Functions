import pandas as pd
import paths
import constants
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


datadirs = ["mnist", "fashion", "combined"]
activations_ = ["rational_no_exclusion"]

lambda_ewc = 1000
lr = "5e-04"

fnames = [
    "LReLU.csv",
    "R-LReLU.csv",
    "LReLU+EWC.csv",
    "LReLU+EWC*.csv",
    "R+EWC.csv",
    "R+EWC-nonact.csv",
    "R+EWC*.csv",
    "R+EWC*-nonact.csv",
]


for fname in fnames:
    model_paths = [
        (
            paths.CSV_DIR
            / "mnist"
            / "tasks_50"
            / "epochs_30"
            / f"lambda_{lambda_ewc}"
            / "sgd"
            / "lr_5e-04"
            / f"{fname}",
            "mnist",
        ),
        (
            paths.CSV_DIR
            / "fashion"
            / "tasks_50"
            / "epochs_30"
            / f"lambda_{lambda_ewc}"
            / "sgd"
            / "lr_5e-04"
            / f"{fname}",
            "fashion",
        ),
        (
            paths.CSV_DIR
            / "combined"
            / "tasks_50"
            / "epochs_30"
            / f"lambda_{lambda_ewc}"
            / "sgd"
            / "lr_5e-04"
            / f"{fname}",
            "combined",
        ),
    ]

    results = load_results_from_csv(model_paths)

    for model_name, results_df in results.items():
        results[model_name] = results_df.iloc[1:]

    SAVE_PATH = (
        paths.FIGURES_DIR / "task_comparison" / f"lambda_{lambda_ewc}" / fname[0:-4]
    )

    avg_results = average_results(results)

    plot_taskwise_learning_average(
        avg_results,
        SAVE_PATH,
        lam=None,
        lambda_compare=False,
        task_compare=True,
        datadir=None,
    )
