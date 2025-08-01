import torch
import numpy as np
import torchvision.transforms as T
import torchvision.datasets as datasets
import os
from paths import MNIST_DIR, FASHION_DIR, COMBINED_DATA_DIR
import random
import constants


def get_train_test_mnist(permutation_idxs=None, valid=False):
    if permutation_idxs is not None:
        flatten = T.Lambda(lambda x: torch.flatten(x)[permutation_idxs])
    else:
        flatten = T.Lambda(lambda x: torch.flatten(x))

    transform = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,)), flatten])

    train_df = datasets.MNIST(
        "../mnist_data", train=True, download=True, transform=transform
    )
    test_df = datasets.MNIST(
        "../mnist_data", train=False, download=True, transform=transform
    )

    train_data = [(x, y) for i, (x, y) in enumerate(train_df)]
    test_data = [(x, y) for i, (x, y) in enumerate(test_df)]

    if valid:
        seed = 42
        val_split = 0.2
        random.seed(seed)
        random.shuffle(train_data)
        split_idx = int((1 - val_split) * len(train_data))
        train_data_split = train_data[:split_idx]
        val_data_split = train_data[split_idx:]

        return train_data_split, val_data_split, test_data
    else:
        return train_data, test_data, None


def get_train_test_fashion(permutation_idxs=None, valid=False):
    if permutation_idxs is not None:
        flatten = T.Lambda(lambda x: torch.flatten(x)[permutation_idxs])
    else:
        flatten = T.Lambda(lambda x: torch.flatten(x))

    transform = T.Compose([T.ToTensor(), T.Normalize((0.2860,), (0.3530,)), flatten])

    train_df = datasets.FashionMNIST(
        "../fashion_mnist_data", train=True, download=True, transform=transform
    )
    test_df = datasets.FashionMNIST(
        "../fashion_mnist_data", train=False, download=True, transform=transform
    )

    train_data = [(x, y) for i, (x, y) in enumerate(train_df)]
    test_data = [(x, y) for i, (x, y) in enumerate(test_df)]

    if valid:
        seed = 42
        val_split = 0.2
        random.seed(seed)
        random.shuffle(train_data)
        split_idx = int((1 - val_split) * len(train_data))
        train_data_split = train_data[:split_idx]
        val_data_split = train_data[split_idx:]

        return train_data_split, val_data_split, test_data
    else:
        return train_data, test_data, None


def get_save_dir(permute=False, task_id=-1, save_dir="combined"):
    if save_dir == "fashion":
        if permute:
            save_dir = os.path.join(FASHION_DIR, f"task_{task_id:02}/")
        else:
            save_dir = os.path.join(FASHION_DIR, "task_01/")

    elif save_dir == "mnist":
        if permute:
            save_dir = os.path.join(MNIST_DIR, f"task_{task_id:02}/")
        else:
            save_dir = os.path.join(MNIST_DIR, "task_01/")

    else:
        save_dir = os.path.join(COMBINED_DATA_DIR, f"task_{task_id:02}/")

    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def save_task(
    permute=False,
    permutation_idxs=None,
    task_id=-1,
    valid=False,
    save_dir="combined",
    fashion=False,
):
    if fashion:
        train_data, valid_data, test_data = get_train_test_fashion(
            permutation_idxs=permutation_idxs, valid=valid
        )
    else:
        train_data, valid_data, test_data = get_train_test_mnist(
            permutation_idxs=permutation_idxs, valid=valid
        )

    save_dir = get_save_dir(permute=permute, task_id=task_id, save_dir=save_dir)

    torch.save(train_data, os.path.join(save_dir, "train.pt"))
    if valid:
        torch.save(valid_data, os.path.join(save_dir, "valid.pt"))
    torch.save(test_data, os.path.join(save_dir, "test.pt"))

    if permute:
        torch.save(permutation_idxs, os.path.join(save_dir, "permutation.pt"))

    print(f"Task saved to {save_dir}")


def main():
    NUM_TASKS = constants.NUM_TASKS
    half = NUM_TASKS // 2  # 25

    # Task 1: unpermuted MNIST
    save_task(
        permute=False,
        permutation_idxs=None,
        task_id=1,
        valid=True,
        save_dir="combined",
        fashion=False,
    )

    # Tasks 2–25: permuted MNIST
    for i in range(2, half + 1):
        rnd = np.random.RandomState(i)
        permutation_idxs = torch.from_numpy(rnd.permutation(28 * 28))

        save_task(
            permute=True,
            permutation_idxs=permutation_idxs,
            task_id=i,
            valid=True,
            save_dir="combined",
            fashion=False,
        )

    # Task 26: unpermuted Fashion MNIST
    save_task(
        permute=False,
        permutation_idxs=None,
        task_id=half + 1,
        valid=True,
        save_dir="combined",
        fashion=True,
    )

    # Tasks 27–50: permuted Fashion MNIST
    for i in range(half + 2, NUM_TASKS + 1):
        rnd = np.random.RandomState(i)
        permutation_idxs = torch.from_numpy(rnd.permutation(28 * 28))

        save_task(
            permute=True,
            permutation_idxs=permutation_idxs,
            task_id=i,
            valid=True,
            save_dir="combined",
            fashion=True,
        )


if __name__ == "__main__":
    main()
