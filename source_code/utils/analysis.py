def average_results(results):
    average_results = {}

    for model_name, results_df in results.items():
        average_performances = [
            results_df.iloc[i, : i + 1].mean() for i in range(len(results_df))
        ]

        average_results[model_name] = average_performances
    return average_results
