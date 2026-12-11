"""Question 12 (and the fixed-resolution side of Question 17).

mnist-varres images (32x32, 48x48 or 64x64) are resized to 28x28 and passed
through the ConvNet from Q8, unchanged.

Run:  python q12.py
1. Q12: the first setting is the Q8 baseline; report its validation accuracy.
2. Q17: edit SETTINGS to tune on the validation set.
3. Put the optimal settings in FINAL and set RUN_FINAL = True to get the test accuracy.
"""

import torch

from core import ConvNet, evaluate, get_device, load_varres_resized, train

SEED = 0

SETTINGS = [
    {"lr": 1e-3, "epochs": 10, "batch_size": 16},  # = Q8 setting (Q12); also Q17 tuning
    {"lr": 3e-4, "epochs": 10, "batch_size": 16},  # Q17 tuning
    {"lr": 3e-3, "epochs": 10, "batch_size": 16},  # Q17 tuning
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
    data = load_varres_resized(size=28, seed=SEED)  # loaded once, same split for all
    print(f"train {data[0][0].shape}, val {data[1][0].shape}, test {data[2][0].shape}")

    if not RUN_FINAL:
        for setting in SETTINGS:
            print(f"\n=== {setting}")
            run(setting, device, data)
    else:
        print(f"\n=== final {FINAL}")
        model = run(FINAL, device, data)
        xtest, ytest = data[2]
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"test acc {evaluate(model, xtest, ytest, device):.4f}, params {n_params}"
        )
