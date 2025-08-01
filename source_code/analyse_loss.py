from utils.plotting import plot_loss_single_task

import paths


model = "EWC corrected rational activation"

TRAIN_LOSS_PATH = (
    paths.TRAIN_LOSS_DIR
    / "combined"
    / "tasks_50"
    / "epochs_30"
    / "lambda_100"
    / "sgd"
    / "lr_1e-03"
    / f"{model}.csv"
)

VALID_LOSS_PATH = (
    paths.VALID_LOSS_DIR
    / "combined"
    / "tasks_50"
    / "epochs_30"
    / "lambda_100"
    / "sgd"
    / "lr_1e-03"
    / f"{model}.csv"
)

for i in range(50):
    plot_loss_single_task(
        train_loss_path=TRAIN_LOSS_PATH,
        valid_loss_path=VALID_LOSS_PATH,
        task_idx=i,
    )
