import torch
import numpy as np
import os
import pandas as pd
import paths


def get_result_table(num_tasks):
    column_names = [f"task {i}" for i in range(1, num_tasks + 1)]
    row_names = [f"training task {i}" for i in range(1, num_tasks + 1)]
    row_names = ["initial"] + row_names

    rows, columns = num_tasks + 1, num_tasks

    results = pd.DataFrame(
        np.zeros((rows, columns)), columns=column_names, index=row_names
    )
    return results


def get_dataloader(task_idx, batchsize, fname, data_dir="combined"):
    if data_dir == "mnist":
        data_dir = os.path.join(paths.MNIST_DIR, f"task_{task_idx:02}/", fname)
    elif data_dir == "fashion":
        data_dir = os.path.join(paths.FASHION_DIR, f"task_{task_idx:02}/", fname)
    elif data_dir == "combined":
        data_dir = os.path.join(paths.COMBINED_DATA_DIR, f"task_{task_idx:02}/", fname)

    print(f"Loading data | task {task_idx:02} | Type={fname[:-3]}")
    data = torch.load(data_dir)

    return torch.utils.data.DataLoader(data, batch_size=batchsize)


def get_dataloaders(train_batchsize, test_batchsize, num_tasks, data_dir="combined"):
    loaders = {}
    for i in range(1, num_tasks + 1):
        loaders[f"task_{i:02}"] = (
            get_dataloader(i, train_batchsize, "train.pt", data_dir=data_dir),
            get_dataloader(i, test_batchsize, "valid.pt", data_dir=data_dir),
            get_dataloader(i, test_batchsize, "test.pt", data_dir=data_dir),
        )
    return loaders
