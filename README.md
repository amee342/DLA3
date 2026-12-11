# Deep Learning — Assignment 3A

## Setup

```bash
pip install -r requirements.txt
```

MNIST is downloaded automatically into `part2_3/data/` on the first run. The Part 3 dataset must be downloaded by hand:

```bash
mkdir -p part2_3/data
curl -fL https://dlvu.github.io/data/mnist-varres.tgz -o part2_3/data/mnist-varres.tgz
tar -xzf part2_3/data/mnist-varres.tgz -C part2_3/data
```

Run the notebooks top to bottom and the scripts with `python part2_3/<file>.py`.
Shared code (data loading, networks, training, evaluation) is in [part2_3/core.py](part2_3/core.py).

## Code and output for each question

| Question | Code | Recorded output |
|---|---|---|
| Q2 | [part1/q2.ipynb](part1/q2.ipynb): output size checked against `F.conv2d`; unfold → multiply → reshape | in the notebook |
| Conv2D module | [part1/q3.ipynb](part1/q3.ipynb): `Conv2D` as an `nn.Module`, checked against `F.conv2d` | in the notebook |
| Q6 | [part1/q6.ipynb](part1/q6.ipynb): `Conv2DFunc` with a hand-written backward, checked with `gradcheck` | in the notebook |
| Q7 | `load_mnist` and `train` in [core.py](part2_3/core.py) | — |
| Q8 | [part2_3/q8.py](part2_3/q8.py): learning-rate tuning, then test accuracy | [q8.txt](part2_3/results/q8.txt) |
| Q9 | [part2_3/q9.py](part2_3/q9.py): augmentations vs. baseline, then test accuracy of both | [q9.txt](part2_3/results/q9.txt) |
| Q11 | `VarResConvNet.forward` in [core.py](part2_3/core.py) | — |
| Q12 | [part2_3/q12.py](part2_3/q12.py): Q8 network on mnist-varres resized to 28×28 | [q12.txt](part2_3/results/q12.txt) |
| Q14 | `group_by_size`, `load_varres_native`, `resolution_batches`, `train_varres` in [core.py](part2_3/core.py) | — |
| Q15 | `VarResConvNet` in [core.py](part2_3/core.py), N = 81: 29,029 parameters vs. 29,066 for the Q8 network | — |
| Q16 | [part2_3/q16.py](part2_3/q16.py): global max vs. global mean pooling | [varres.csv](part2_3/results/varres.csv) |
| Q17 | [part2_3/q17.py](part2_3/q17.py) (variable resolution) and [part2_3/q12.py](part2_3/q12.py) (fixed resolution): learning-rate tuning, then test accuracy | [varres.csv](part2_3/results/varres.csv), [q12.txt](part2_3/results/q12.txt) |

In `q8.py`, `q9.py` and `q12.py`, `RUN_FINAL = False` reports validation accuracy only;
`RUN_FINAL = True` (as submitted) also trains the setting in `FINAL` and scores it on the test set.
All runs use seed 0; results on other hardware may differ in the last digit.
