"""Question 9: data augmentation.

Run:  python q9.py
1. Edit AUGMENTATIONS and compare validation accuracies against "none" (the baseline).
2. Put the best one in FINAL and set RUN_FINAL = True: trains the baseline and the
   augmented model, and reports both test accuracies.

Only the 50 000 training images are augmented; validation and test stay untouched.
"""

import torch
from torchvision import transforms as T

from core import ConvNet, evaluate, get_device, load_mnist_augmented, train_loader

SEED = 0
LR, EPOCHS, BATCH_SIZE = 1e-3, 10, 16  # the baseline from Question 8

# No flips is applied
# A mirrored 2, 3 or 7 is no longer a valid digit.
AUGMENTATIONS = {
    "none": [],  # baseline
    "rotate 10": [T.RandomRotation(10)],
    "shift 2px": [T.RandomCrop(28, padding=2)],
    "affine": [T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))],
}

RUN_FINAL = True  # only switch on once the augmentation is chosen
FINAL = "affine"


def run(name, device):
    torch.manual_seed(
        SEED
    )  # same split, starting weights and batch order for every run
    trainloader, (xval, yval), test = load_mnist_augmented(
        AUGMENTATIONS[name], BATCH_SIZE, seed=SEED
    )
    model = ConvNet().to(device)
    train_loader(model, trainloader, xval, yval, device, lr=LR, epochs=EPOCHS)
    return model, test


if __name__ == "__main__":
    device = get_device()
    names = ["none", FINAL] if RUN_FINAL else list(AUGMENTATIONS)

    results = {}
    for name in names:
        print(f"\n=== {name}: {AUGMENTATIONS[name]}")
        model, (xtest, ytest) = run(name, device)
        if RUN_FINAL:
            results[name] = evaluate(model, xtest, ytest, device)
            print(f"test acc {results[name]:.4f}")

    if RUN_FINAL:
        print(
            f"\nbaseline test acc {results['none']:.4f}, "
            f"{FINAL} test acc {results[FINAL]:.4f}"
        )
