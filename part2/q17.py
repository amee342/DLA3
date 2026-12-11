"""Question 17: tune the native-resolution network, then evaluate the winner."""

from core import VarResConvNet, evaluate_varres, get_device, load_varres_native
from q16 import SEED, compare_pooling, run


if __name__ == "__main__":
    device = get_device()
    data = load_varres_native(seed=SEED)
    baseline = compare_pooling(data, device)
    pool = baseline["pool"]
    # This order also gives the tie break: 0.001, then the smaller rate.
    runs = [baseline] + [run(pool, lr, data, device) for lr in (3e-4, 3e-3)]
    for result in runs:
        row = result["history"][-1]
        print(f"lr {result['lr']}: validation {row['val_correct']}/{row['val_total']}")
    best = max(runs, key=lambda r: r["history"][-1]["val_correct"])
    del data
    model = VarResConvNet(pool).to(device)
    model.load_state_dict(best["weights"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params} (Q15: N = {model.fc.in_features})")
    test = load_varres_native(test=True)
    correct, total = evaluate_varres(model, test, device)
    print(f"Q17 {pool} pooling, lr {best['lr']}: test {correct}/{total} "
          f"({correct / total:.2%})")
