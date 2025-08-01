import os
import pandas as pd
from utils.csv_utils import load_results_from_csv
from utils.analysis import average_results
from utils.plotting import (
    plot_model_heatmaps_subplots,
    plot_taskwise_learning_average,
    plot_model_difference_heatmap,
)
import constants
import paths

models_to_load_ = [
    "LReLU.csv",
    "LReLU+EWC.csv",
    "LReLU+EWC*.csv",
    "R-LReLU.csv",
    "R+EWC.csv",
    "R+EWC-nonact.csv",
    "R+EWC*.csv",
    "R+EWC*-nonact.csv",
]


comparisons = [
    ("R-LReLU", "LReLU"),
    ("R+EWC", "LReLU+EWC"),
    ("R+EWC*", "LReLU+EWC*"),
    ("LReLU+EWC", "LReLU"),
    ("LReLU+EWC*", "LReLU"),
    ("LReLU+EWC*", "LReLU+EWC"),
    ("R+EWC", "R-LReLU"),
    ("R+EWC*", "R-LReLU"),
    ("R+EWC*", "R+EWC"),
    ("R+EWC*-nonact", "R+EWC*"),
    ("R+EWC-nonact", "R+EWC"),
    ("R+EWC*-nonact", "R-LReLU"),
    ("R+EWC*-nonact", "LReLU+EWC*"),
    ("R+EWC*-nonact", "LReLU"),
]


data_dirs = [
    "mnist",
    "fashion",
    "combined",
]
activations_list = [
    "leaky",
    "rational",
    "rational_no_exclusion",
    "all_except_exclusion",
    "all",
]


epochs = constants.EPOCHS

for activations in activations_list:
    for data_dir in data_dirs:
        if activations == "leaky":
            DIFF_HEATMAP = False
            models_to_load = models_to_load_[0:3]

        elif activations == "rational":
            DIFF_HEATMAP = False
            models_to_load = models_to_load_[3:]
        elif activations == "rational_no_exclusion":
            DIFF_HEATMAP = False
            models_to_load = [
                models_to_load_[3],
                models_to_load_[4],
                models_to_load_[6],
            ]
        elif activations == "all_except_exclusion":
            DIFF_HEATMAP = False
            models_to_load = models_to_load_[0:5] + [models_to_load_[6]]
        elif activations == "all":
            models_to_load = models_to_load_
            DIFF_HEATMAP = True

        for lr in constants.LRS:
            for lam in constants.LAMBDAS:
                LOAD_PATH = os.path.join(
                    data_dir,
                    f"tasks_{constants.NUM_TASKS}",
                    f"epochs_{epochs}",
                    f"lambda_{lam}",
                    "sgd",
                    f"lr_{lr:.0e}",
                )

                SAVE_PATH = os.path.join(
                    "figures",
                    data_dir,
                    f"{activations}",
                    f"epochs_{epochs}",
                    f"lambda_{lam}",
                    f"lr_{lr:.0e}",
                )

                results = load_results_from_csv(
                    folder_path=LOAD_PATH,
                    models_to_load=models_to_load,
                )
                # if DIFF_HEATMAP:
                #     for i, comparison in enumerate(comparisons):
                #         model_1_fname, model_2_fname = comparison
                #         model_1 = model_1_fname.replace("_", " ")
                #         model_2 = model_2_fname.replace("_", " ")

                #         title = f"{model_1} vs {model_2}"

                #         # if "EWC" == model_1[0:3] or "EWC" == model_2[0:3]:
                #         #     title += f"\nλ = {lam}"

                #         CSV_PATH_1 = os.path.join(
                #             paths.CSV_DIR, LOAD_PATH, f"{model_1_fname}.csv"
                #         )
                #         CSV_PATH_2 = os.path.join(
                #             paths.CSV_DIR, LOAD_PATH, f"{model_2_fname}.csv"
                #         )

                #         FNAME = f"{i}_{model_1_fname}-{model_2_fname}.png"

                #         results_1 = pd.read_csv(CSV_PATH_1, index_col=0).iloc[1:]
                #         results_2 = pd.read_csv(CSV_PATH_2, index_col=0).iloc[1:]

                #         diff_results = results_1 - results_2

                #         plot_model_difference_heatmap(
                #             diff_df=diff_results,
                #             title=None,
                #             # title=title,
                #             save_path=os.path.join(SAVE_PATH, "difference_heatmaps"),
                #             fname=FNAME,
                #             annotate=False,
                #             datadir=data_dir,
                #         )

                for model_name, results_df in results.items():
                    results[model_name] = results_df.iloc[1:]

                plot_model_heatmaps_subplots(
                    results=results,
                    save_path=os.path.join(SAVE_PATH),
                    stability=False,
                    annotate=False,
                    datadir=data_dir,
                )

                avg_results = average_results(results)

                plot_taskwise_learning_average(
                    average_results=avg_results,
                    save_path=os.path.join(SAVE_PATH),
                    lam=None,
                    dpi=300,
                    datadir=data_dir,
                )
