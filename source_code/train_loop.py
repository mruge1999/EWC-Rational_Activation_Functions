import argparse
import os
import time
import random
import torch
import numpy as np
import pandas as pd

from utils.load_data import get_dataloaders
from utils.csv_utils import save_to_csv
import models
import constants
import paths


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_models(lr, lambda_ewc):
    models_to_compare = [
        # models.build_static_mlp(lr=lr),
        # models.build_rational_mlp(lr=lr),
        # models.build_static_ewc(lr=lr, lambda_ewc=lambda_ewc),
        # models.build_static_ewc_corrected(lr=lr, lambda_ewc=lambda_ewc),
        # models.build_rational_ewc(lr=lr, lambda_ewc=lambda_ewc),
        models.build_rational_ewc_without_anchoring_activation_function(
            lr=lr, lambda_ewc=lambda_ewc
        ),
        # models.build_rational_ewc_corrected(lr=lr, lambda_ewc=lambda_ewc),
        # models.build_rational_ewc_corrected_without_anchoring_activation_function(
        #     lr=lr, lambda_ewc=lambda_ewc
        # ),
    ]

    for m in models_to_compare:
        if hasattr(m, "task_params"):
            assert len(m.task_params) == 0, f"{m.name} has non-empty task_params!"
        if hasattr(m, "penalties"):
            assert len(m.penalties) == 0, f"{m.name} has non-empty penalties!"

    return models_to_compare


def evaluate_model(model, data, num_tasks, num_epochs):
    print(f"\nEvaluating model: {model.name}")
    train_losses, val_losses = [], []
    results = get_results_table(num_tasks)

    model.test_all_tasks(data, results, task_idx=0)

    for task_idx, (train_loader, val_loader, test_loader) in enumerate(data.values()):
        task_train, task_val = [], []
        model.reset_optimizer()

        for epoch in range(num_epochs):
            print(
                f"Epoch {(epoch + 1):02d}/{num_epochs} | Task: {task_idx + 1}", end="\r"
            )
            _, train_loss = model.train(train_loader)
            _, val_loss = model.validate(val_loader)
            task_train.append(train_loss)
            task_val.append(val_loss)

        train_losses.append(task_train)
        val_losses.append(task_val)
        model.test_all_tasks(data, results, task_idx=(task_idx + 1))

        if isinstance(model, (models.EWC, models.EWC_CorrectedAnchor)):
            model.compute_fisher_and_store(train_loader)

    print("\nDone.")
    return results, train_losses, val_losses


def get_results_table(num_tasks):
    from utils.load_data import get_result_table

    return get_result_table(num_tasks)


def run_training(data_dir):
    data = get_dataloaders(
        train_batchsize=constants.TRAIN_BATCHSIZE,
        test_batchsize=constants.TEST_BATCHSIZE,
        num_tasks=constants.NUM_TASKS,
        data_dir=data_dir,
    )
    for lr in constants.LRS:
        for lambda_ewc in constants.LAMBDAS:

            set_seed(42)

            save_path = os.path.join(
                data_dir,
                f"tasks_{constants.NUM_TASKS}",
                f"epochs_{constants.EPOCHS}",
                f"lambda_{lambda_ewc}",
                "sgd",
                f"lr_{lr:.0e}",
            )

            print(f"\n=== Training with lr={lr}, lambda={lambda_ewc} ===")
            start = time.time()

            models_to_compare = get_models(lr, lambda_ewc)

            results, train_losses, val_losses = {}, {}, {}

            for model in models_to_compare:
                r, tl, vl = evaluate_model(
                    model, data, constants.NUM_TASKS, constants.EPOCHS
                )
                results[model.name] = r
                train_losses[model.name] = tl
                val_losses[model.name] = vl

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            save_to_csv(results, paths.CSV_DIR / save_path)
            save_to_csv(pd.DataFrame(train_losses), paths.TRAIN_LOSS_DIR / save_path)
            save_to_csv(pd.DataFrame(val_losses), paths.VALID_LOSS_DIR / save_path)

            print(f"Saved results to: {save_path}")
            print(f"Elapsed time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train models with lr and penalty")
    parser.add_argument("--datadir", type=str, required=True)
    args = parser.parse_args()

    run_training(data_dir=args.datadir)
