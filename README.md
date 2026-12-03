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
