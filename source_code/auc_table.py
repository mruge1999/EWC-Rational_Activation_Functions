import pandas as pd
import numpy as np
import paths
from utils.analysis import average_results


def compute_best_auc_table(fnames, lambda_values, lr="5e-04"):
    records = []

    for fname in fnames:
        model_name = fname.replace(".csv", "")

        for datadir in ["mnist", "fashion", "combined"]:
            best_auc = -np.inf
            best_lambda = None

            for lambda_ewc in lambda_values:
                filepath = (
                    paths.CSV_DIR
                    / datadir
                    / "tasks_50"
                    / "epochs_30"
                    / f"lambda_{lambda_ewc}"
                    / "sgd"
                    / f"lr_{lr}"
                    / fname
                )
                try:
                    df = pd.read_csv(filepath, index_col=0).iloc[1:]
                    avg = average_results({datadir: df})[datadir]
                    tasks = list(range(1, len(avg) + 1))
                    auc = np.trapezoid(avg, x=tasks)
                    max_auc = 100 * (tasks[-1] - tasks[0])
                    norm_auc = auc / max_auc if max_auc > 0 else 0

                    if norm_auc > best_auc:
                        best_auc = norm_auc
                        best_lambda = lambda_ewc
                except FileNotFoundError:
                    continue

            if best_auc > -np.inf:
                records.append(
                    {
                        "Model": model_name,
                        "Dataset": datadir,
                        "Best AUC": round(best_auc, 4),
                        "Lambda": best_lambda,
                    }
                )

    return pd.DataFrame.from_records(records)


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

lambda_values = [1, 10, 100, 1000, 5000]

best_auc_df = compute_best_auc_table(fnames, lambda_values)

print(
    best_auc_df.pivot(index="Model", columns="Dataset", values="Best AUC").to_latex(
        float_format="%.3f"
    )
)
