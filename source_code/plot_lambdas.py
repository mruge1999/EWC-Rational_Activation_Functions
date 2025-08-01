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
activations_ = ["ewcstar-non-act"]


fnames = [
    # "LReLU+EWC.csv",
    # "LReLU+EWC*.csv",
    # "R+EWC.csv",
    # "R+EWC-nonact.csv",
    # "R+EWC*.csv",
    "R+EWC*-nonact.csv",
]

for datadir in datadirs:
    for activations in activations_:
        base_p = (
            paths.CSV_DIR
            / datadir
            / f"tasks_{constants.NUM_TASKS}"
            / f"epochs_{constants.EPOCHS}"
        )

        for lr in constants.LRS:
            for fname in fnames:
                model_paths = [
                    (
                        base_p / "lambda_1" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                        "lam = 1",
                    ),
                    (
                        base_p / "lambda_10" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                        "lam = 10",
                    ),
                    (
                        base_p / "lambda_100" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                        "lam = 100",
                    ),
                    (
                        base_p / "lambda_500" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                        "lam = 500",
                    ),
                    (
                        base_p / "lambda_1000" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                        "lam = 1000",
                    ),
                    # (
                    #     base_p / "lambda_5000" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                    #     "lam = 5000",
                    # ),
                    # (
                    #     base_p / "lambda_10000" / "sgd" / f"lr_{lr:.0e}" / f"{fname}",
                    #     "lam = 10000",
                    # ),
                ]

                results = load_results_from_csv(model_paths)

                for model_name, results_df in results.items():
                    results[model_name] = results_df.iloc[1:]

                SAVE_PATH = (
                    paths.FIGURES_DIR
                    / datadir
                    / activations
                    / f"epochs_{constants.EPOCHS}"
                    / "lambda_comparison"
                    / f"lr_{lr}"
                    / fname[0:-4]
                )

                avg_results = average_results(results)

                plot_taskwise_learning_average(
                    avg_results,
                    SAVE_PATH,
                    lam=None,
                    lambda_compare=True,
                    datadir=datadir,
                )
