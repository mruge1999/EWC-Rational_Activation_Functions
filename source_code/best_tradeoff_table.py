import os
import pandas as pd
import numpy as np
import paths
import constants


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

            plasticity_values.append(df.loc[row_label, col_label])

            if i > 1:
                past_tasks = [f"task {j}" for j in range(1, i)]
                stability_values.append(df.loc[row_label, past_tasks].mean())

        plasticity = np.mean(plasticity_values)
        stability = np.mean(stability_values)
        tradeoff = plasticity * stability

        scores[file.replace(".csv", "")] = {
            "Plasticity": plasticity,
            "Stability": stability,
            "Tradeoff": tradeoff,
        }

    return pd.DataFrame(scores).T.reset_index().rename(columns={"index": "Model"})


def compute_best_tradeoff_table():
    records = {}
    for data_dir in ["mnist", "fashion", "combined"]:
        for lr in constants.LRS:
            for lambda_ewc in constants.LAMBDAS:
                base_path = (
                    paths.CSV_DIR
                    / data_dir
                    / f"tasks_{constants.NUM_TASKS}"
                    / f"epochs_{constants.EPOCHS}"
                    / f"lambda_{lambda_ewc}"
                    / "sgd"
                    / f"lr_{lr:.0e}"
                )

                if not os.path.exists(base_path):
                    continue

                scores_df = compute_scores(base_path)

                for _, row in scores_df.iterrows():
                    model = row["Model"]
                    score = row["Tradeoff"]

                    if (model, data_dir) not in records or score > records[
                        (model, data_dir)
                    ]["Tradeoff"]:
                        records[(model, data_dir)] = {
                            "Model": model,
                            "Dataset": data_dir,
                            "Plasticity": row["Plasticity"],
                            "Stability": row["Stability"],
                            "Tradeoff": score,
                            "Lambda": lambda_ewc,
                            "LR": lr,
                        }

    return pd.DataFrame.from_dict(records, orient="index").reset_index(drop=True)


if __name__ == "__main__":
    df = compute_best_tradeoff_table()
    print(
        df.pivot(index="Model", columns="Dataset", values="Tradeoff").to_latex(
            float_format="%.3f"
        )
    )
