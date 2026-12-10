from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import Compose, Grayscale, Resize, ToTensor


DATA_DIR = Path(__file__).parent / "data"


def to_tensors(loader):
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    # Concatenate all batches into a single tensor for each of x and y.
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def load_mnist(data=DATA_DIR, batch=1000):
    """Question 7: load MNIST into large in-memory tensors via the dataloaders.

    `batch` is only the loading batch size; it does not affect training.
    """
    train = torchvision.datasets.MNIST(
        root=data, train=True, download=True, transform=ToTensor()
    )
    trainloader = torch.utils.data.DataLoader(
        train, batch_size=batch, shuffle=True, num_workers=2
    )

    test = torchvision.datasets.MNIST(
        root=data, train=False, download=True, transform=ToTensor()
    )
    testloader = torch.utils.data.DataLoader(
        test, batch_size=batch, shuffle=True, num_workers=2
    )

    # Kept on the CPU; batches are moved to the GPU inside the training loop.
    xtrain_full, ytrain_full = to_tensors(trainloader)  # (60000, 1, 28, 28), (60000,)
    xtest, ytest = to_tensors(testloader)  # (10000, 1, 28, 28), (10000,)

    # The trainloader already shuffled, so a plain slice gives a random split.
    xtrain, ytrain = xtrain_full[:50_000], ytrain_full[:50_000]
    xval, yval = xtrain_full[50_000:], ytrain_full[50_000:]

    return (xtrain, ytrain), (xval, yval), (xtest, ytest)


class ConvNet(nn.Module):
    """Question 8: the network from the assignment table."""

    def __init__(self, c1=16, c2=32, c3=64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(c3 * 3 * 3, 10)

    def forward(self, x):  # (B, 1, 28, 28)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # (B, 16, 14, 14)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # (B, 32, 7, 7)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)  # (B, 64, 3, 3)
        x = x.flatten(start_dim=1)  # (B, 576)
        return self.fc(x)  # (B, 10) logits


@torch.no_grad()
def evaluate(model, x, y, device, batch_size=1000):
    """Accuracy of the model on (x, y), computed in batches."""
    model.eval()
    correct = 0
    for i in range(0, x.size(0), batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        # The model outputs logits, so we use argmax to get the predicted class.
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
    model.train()
    return correct / x.size(0)


def get_device():
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


def train(model, xtrain, ytrain, xval, yval, device, lr, epochs, batch_size):
    """Train with Adam in batches, printing loss and validation accuracy per epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = xtrain.size(0)

    for epoch in range(epochs):
        # Reshuffle each epoch, then step through the data in batches of 16.
        perm = torch.randperm(n)
        xtrain, ytrain = xtrain[perm], ytrain[perm]

        running_loss = 0.0
        for i in range(0, n, batch_size):
            # Slicing past the end just returns the remaining instances.
            xb = xtrain[i : i + batch_size].to(device)
            yb = ytrain[i : i + batch_size].to(device)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)

        val_acc = evaluate(model, xval, yval, device)
        print(
            f"epoch {epoch + 1}: train loss {running_loss / n:.4f}, val acc {val_acc:.4f}"
        )


# ---------------------------------------------------------------------------
# Question 9: data augmentation
# ---------------------------------------------------------------------------


class DatasetFromSubset(Dataset):
    """Applies a transform to a Subset, so train and validation can differ.

    Based on https://stackoverflow.com/a/59615584/1384471
    """

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        return self.transform(x), y

    def __len__(self):
        return len(self.subset)


def load_mnist_augmented(augmentations, batch_size, seed=0, data=DATA_DIR):
    """Split 50 000 / 10 000 and augment only the training part.

    Returns a DataLoader for training (new random augmentations every epoch)
    and plain tensors for validation and test, as in Question 7.
    """
    full = torchvision.datasets.MNIST(root=data, train=True, download=True)
    idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(seed))

    train_set = DatasetFromSubset(
        Subset(full, idx[:50_000]), Compose([*augmentations, ToTensor()])
    )
    val_set = DatasetFromSubset(Subset(full, idx[50_000:]), ToTensor())
    test_set = torchvision.datasets.MNIST(
        root=data, train=False, download=True, transform=ToTensor()
    )

    trainloader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,  # keep workers alive between epochs
    )
    xval, yval = to_tensors(DataLoader(val_set, batch_size=1000))
    xtest, ytest = to_tensors(DataLoader(test_set, batch_size=1000))
    return trainloader, (xval, yval), (xtest, ytest)


def train_loader(model, trainloader, xval, yval, device, lr, epochs):
    """Same as train(), but batches come from a DataLoader instead of tensor slices."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(trainloader.dataset)

    for epoch in range(epochs):
        running_loss = 0.0
        for xb, yb in trainloader:  # shuffled and freshly augmented every epoch
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)

        val_acc = evaluate(model, xval, yval, device)
        print(
            f"epoch {epoch + 1}: train loss {running_loss / n:.4f}, val acc {val_acc:.4f}"
        )


# -----------------------------------------------------------------------------
# Question 12 / 17: Variable-resolution MNIST, resized to a fixed solution
# -----------------------------------------------------------------------------

VARRES_DIR = DATA_DIR / "mnist-varres"


def varres_split(n, val_size=10_000, seed=0):
    """Randomly split n instances inside mnist-varres/train into train/validation.

    Shared with the variable-resolution network (Part 3), so both models are tuned
    and compared on exactly the same split."""
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return idx[val_size:], idx[:val_size]


def load_varres_resized(size=28, val_size=10_000, batch=1000, seed=0, data=VARRES_DIR):
    """
    Question 12: load mnist-varres with every image resized to (size, size)

    Returns in-memory tensors for training, validation, and test, as in Question 7.
    """
    tf = Compose([Grayscale(), Resize((size, size)), ToTensor()])
    train_full = torchvision.datasets.ImageFolder(data / "train", transform=tf)
    test = torchvision.datasets.ImageFolder(data / "test", transform=tf)

    train_idx, val_idx = varres_split(len(train_full), val_size=val_size, seed=seed)
    xtrain, ytrain = to_tensors(
        DataLoader(Subset(train_full, train_idx), batch_size=batch, num_workers=2)
    )
    xval, yval = to_tensors(
        DataLoader(Subset(train_full, val_idx), batch_size=batch, num_workers=2)
    )
    xtest, ytest = to_tensors(DataLoader(test, batch_size=batch, num_workers=2))

    return (xtrain, ytrain), (xval, yval), (xtest, ytest)


# Questions 14-17: keep each digit at its original resolution.


def group_by_size(dataset, indices):
    images, labels = {}, {}
    for i in indices:
        x, y = dataset[int(i)]
        size = x.shape[-2:]
        images.setdefault(size, []).append(x)
        labels.setdefault(size, []).append(y)
    return {size: (torch.stack(images[size]), torch.tensor(labels[size]))
            for size in sorted(images)}


def load_varres_native(data=VARRES_DIR, val_size=10_000, seed=0, test=False):
    # Store grayscale bytes on the CPU. Convert just the current batch to [0, 1].
    tf = Compose([Grayscale(), torchvision.transforms.PILToTensor()])
    if test:
        dataset = torchvision.datasets.ImageFolder(data / "test", transform=tf)
        return group_by_size(dataset, range(len(dataset)))

    full = torchvision.datasets.ImageFolder(data / "train", transform=tf)
    train_idx, val_idx = varres_split(len(full), val_size, seed)
    return group_by_size(full, train_idx), group_by_size(full, val_idx)


def resolution_batches(groups, batch_size, generator):
    orders = {size: torch.randperm(len(y), generator=generator)
              for size, (_, y) in groups.items()}
    for start in range(0, max(map(len, orders.values())), batch_size):
        for size, (x, y) in groups.items():
            idx = orders[size][start:start + batch_size]
            if len(idx):
                yield x[idx], y[idx]


class VarResConvNet(nn.Module):
    def __init__(self, pool="max", n=81):
        super().__init__()
        if pool not in ("max", "mean"):
            raise ValueError(f"Unknown global pooling method: {pool}")
        self.pool = pool
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, n, 3, padding=1)
        self.fc = nn.Linear(n, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        if self.pool == "max":
            x = x.amax(dim=(-2, -1))
        else:
            x = x.mean(dim=(-2, -1))
        return self.fc(x)


def image_batch(x, device):
    return x.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255


@torch.no_grad()
def evaluate_varres(model, groups, device, batch_size=128):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    for x, y in groups.values():
        for start in range(0, len(y), batch_size):
            xb = image_batch(x[start:start + batch_size], device)
            yb = y[start:start + batch_size].to(device)
            correct += (model(xb).argmax(dim=1) == yb).sum()
            total += len(yb)
    return correct.item(), total


def train_varres(model, train_groups, val_groups, device, lr, epochs, batch_size, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        total = 0
        for xb, yb in resolution_batches(train_groups, batch_size, generator):
            optimizer.zero_grad()
            logits = model(image_batch(xb, device))
            loss = F.cross_entropy(logits, yb.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(yb)
            total += len(yb)

        correct, count = evaluate_varres(model, val_groups, device)
        train_loss = loss_sum.item() / total
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val acc {correct/count:.4f}",
              flush=True)
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            val_correct=correct, val_total=count))
    return history
