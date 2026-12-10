"""Questions 14-16: compare global pooling on native-resolution MNIST."""

from os import getpid

import torch

from core import DATA_DIR, VarResConvNet, get_device, load_varres_native, train_varres

SEED = 0
EPOCHS = 10
BATCH_SIZE = 16
BASE_LR = 1e-3
RUN_DIR = DATA_DIR / "varres-runs"


def run(pool, lr, data, device):
    # Q17 also uses the winning Q16 run, including the actual trained weights.
    path = RUN_DIR / f"{pool}-lr{lr}-e{EPOCHS}-b{BATCH_SIZE}-seed{SEED}.pt"
    if path.exists():
        print(f"using {path.name}")
        return torch.load(path, map_location="cpu", weights_only=True)

    print(f"training {pool} pooling, lr {lr} on {device}", flush=True)
    torch.manual_seed(SEED)
    model = VarResConvNet(pool).to(device, memory_format=torch.channels_last)
    history = train_varres(model, *data, device, lr, EPOCHS, BATCH_SIZE, SEED)
    result = dict(pool=pool, lr=lr, history=history, weights=model.cpu().state_dict())
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{getpid()}.tmp")
    torch.save(result, temp)
    temp.replace(path)
    return result


def compare_pooling(data, device):
    runs = [run(pool, BASE_LR, data, device) for pool in ("max", "mean")]
    for result in runs:
        row = result["history"][-1]
        print(f"{result['pool']}: validation {row['val_correct']}/{row['val_total']}")
    # max() keeps the first entry on a tie. Counts share the same denominator.
    best = max(runs, key=lambda r: r["history"][-1]["val_correct"])
    print(f"Q16 chose {best['pool']} pooling", flush=True)
    return best


if __name__ == "__main__":
    compare_pooling(load_varres_native(seed=SEED), get_device())
