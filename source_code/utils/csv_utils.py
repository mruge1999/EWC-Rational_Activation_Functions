import pandas as pd
import os
import paths


def load_results_from_csv(folder_path, models_to_load):
    folder_path = paths.CSV_DIR / folder_path
    print(f"loading models from: {folder_path}")
    results_dict = {}
    for filename in models_to_load:
        model_name = os.path.splitext(filename)[0]
        print(f"loading {model_name}")
        file_path = os.path.join(folder_path, filename)
        df = pd.read_csv(file_path, index_col=0)
        results_dict[model_name] = df
    return results_dict


def save_to_csv(results_dict, save_folder):
    os.makedirs(save_folder, exist_ok=True)
    for model_name, df in results_dict.items():
        file_path = os.path.join(save_folder, f"{model_name}.csv")
        df.to_csv(file_path)
