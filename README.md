# Deep Learning — Assignment 3

## Setup

```bash
pip install -r requirements.txt
```

MNIST is downloaded automatically into `part2/data/` on the first run (not committed).

## Part 2: a simple convolutional classifier

Run from inside `part2/`:

```bash
cd part2
python q8.py
python q9.py
```

| File | Contents |
|---|---|
| `core.py` | data loading (Q7), the CNN (Q8), training and evaluation, augmented data loading (Q9) |
| `q8.py` | Q8: tune hyperparameters on the validation set; test accuracy of the chosen setting |
| `q9.py` | Q9: compare augmentations against the baseline; test accuracy of both |

**How the experiment files work**

- Edit `SETTINGS` (`q8.py`) or `AUGMENTATIONS` (`q9.py`) to choose what to try.
- With `RUN_FINAL = False`, only validation accuracy is reported.
- With `RUN_FINAL = True`, the setting in `FINAL` is trained and scored on the test set.
  Keep it off while tuning, so the test set plays no part in choosing.

**Details**

- Training data: 50 000 images; validation: the other 10 000 of the MNIST training set;
  test: the 10 000 MNIST test images.
- In Q9 only the training images are augmented; validation and test are not.
- `SEED = 0` makes runs reproducible (GPU runs may differ in the last digit).
- Uses CUDA, Apple MPS or the CPU, whichever is available.

## Part 3: variable-resolution MNIST

From `part2/`, download the course dataset once:

```bash
mkdir -p data
curl -fL https://dlvu.github.io/data/mnist-varres.tgz -o data/mnist-varres.tgz
tar -xzf data/mnist-varres.tgz -C data
```

- `python q12.py` runs the existing fixed-resolution baseline.
- `python q16.py` compares global max and global mean pooling at native resolution.
- `python q17.py` uses the Q16 winner, compares three learning rates, then scores
  the selected model on the test set. It will run Q16 first if needed.

The native runs use the Q12 split, seed 0, batch size 16 and 10 epochs.
Finished runs are cached in `part2/data/varres-runs/` so Q17 can reuse the
weights and validation history from Q16. To repeat training after editing the
model or the data, move that cache aside. On a Mac, prefix a run with
`caffeinate -i` to keep the computer awake until the script exits.

The recorded per-epoch loss, validation counts and final test count are in
[`part2/results/varres.csv`](part2/results/varres.csv).

## Where to find each answer

| Questions | Code or answer |
|---|---|
| Q1, Q4 | Pseudocode and derivation in the report. |
| Q6 | Run the cells in [the convolution notebook](part1/q6.ipynb) to check the forward pass and both gradients. |
| Q10–11 | The report gives the output dimensions and both one-line pooling operations. The same reductions are used in `VarResConvNet.forward`. |
| Q14 | [core.py](part2/core.py) groups and loads native images (`group_by_size`, `load_varres_native`), batches them by size (`resolution_batches`) and trains the model (`train_varres`). |
| Q15 | `VarResConvNet` in [core.py](part2/core.py) uses 81 final channels, giving 29,029 trainable parameters. |
| Q16 | [q16.py](part2/q16.py) compares the two pooling methods on validation data. |
| Q17 | [q17.py](part2/q17.py) calls the Q16 comparison, tunes the learning rate and evaluates the selected model on the test set. The fixed-resolution score comes from Tu’s run of [q12.py](part2/q12.py). |
