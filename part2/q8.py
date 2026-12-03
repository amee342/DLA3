"""Question 8: tune hyperparameters on the validation set, then score the test set once.

Run:  python q8.py
1. Edit SETTINGS and compare validation accuracies.
2. Put the optimal settings in FINAL and set RUN_FINAL = True to get the test accuracy.
"""

import torch

from core import ConvNet, evaluate, get_device, load_mnist, train

SEED = 0

SETTINGS = [
    {"lr": 1e-4, "epochs": 5, "batch_size": 16},
    {"lr": 3e-4, "epochs": 5, "batch_size": 16},
    {"lr": 1e-3, "epochs": 5, "batch_size": 16},
    {"lr": 3e-3, "epochs": 5, "batch_size": 16},
    {"lr": 1e-3, "epochs": 10, "batch_size": 16},
]

RUN_FINAL = True  # only switch on once the hyperparameters are chosen
FINAL = {"lr": 1e-3, "epochs": 10, "batch_size": 16}


def run(setting, device, data):
    (xtrain, ytrain), (xval, yval), _ = data
    torch.manual_seed(SEED)  # same starting weights and batch order for every setting
    model = ConvNet().to(device)
    train(model, xtrain, ytrain, xval, yval, device, **setting)
    return model


if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = get_device()
    data = load_mnist()  # loaded once; every setting uses the same split

    if not RUN_FINAL:
        for setting in SETTINGS:
            print(f"\n=== {setting}")
            run(setting, device, data)
    else:
        print(f"\n=== final {FINAL}")
        model = run(FINAL, device, data)
        xtest, ytest = data[2]
        print(f"test acc {evaluate(model, xtest, ytest, device):.4f}")
