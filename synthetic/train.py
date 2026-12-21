"""Train on new simulations. Use manuscript equations or archived M5/M6 settings."""
import argparse
import csv
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from recognizer import FTTransformer, decide
from simulate import EPS, LABELS, ROOT, SETTINGS, dataset


def partitions(y, seed, protocol):
    """Return record indices. The three-way split is a repository convention."""
    ids = np.arange(len(y))
    if protocol == "archived":
        fit, calibration = train_test_split(ids, test_size=0.3, random_state=seed)
        return fit, calibration, None
    if protocol != "manuscript":
        raise ValueError("Choose manuscript or archived")
    codes = y @ [8, 4, 2, 1]
    fit, rest = train_test_split(ids, test_size=0.3, random_state=seed, stratify=codes)
    calibration, test = train_test_split(
        rest, test_size=0.5, random_state=seed, stratify=codes[rest]
    )
    return fit, calibration, test


def youden_cutoffs(y, p, protocol):
    """Maximize TPR - FPR for each label on calibration records alone."""
    cutoffs = []
    for j in range(len(LABELS)):
        fpr, tpr, thresholds = roc_curve(y[:, j], p[:, j])
        # Skip the all-negative sentinel for a finite, observed cutoff.
        start = 1 if protocol == "manuscript" else 0
        cutoffs.append(thresholds[start + np.argmax((tpr - fpr)[start:])])
    return np.array(cutoffs)


def train(version, per_class=1600, epochs=None, seed=42, device=None, protocol="manuscript"):
    if version not in SETTINGS or protocol not in ("manuscript", "archived"):
        raise ValueError("Invalid sampling configuration or training protocol")
    if protocol == "archived" and version == "M3":
        raise ValueError("Archived training definitions are available only for M5 and M6")
    if epochs is None:
        epochs = 1000 if version == "M6" else 600
    if per_class < 16 or epochs < 1:
        raise ValueError("Choose at least 16 records per combination and one epoch")
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = ROOT / "runs" / f"{version}_{timestamp}"
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Generating {16 * per_class} records for {version} ({protocol}). Results in {folder}")
    data = dataset(version, per_class, seed)
    fit, calibration, test = partitions(data["Y"], seed, protocol)
    x, y = data["X"][fit], data["Y"][fit]
    mu, sd = x.mean(axis=0), x.std(axis=0) + EPS
    x = (x - mu) / sd
    np.save(folder / "mu.npy", mu)
    np.save(folder / "sd.npy", sd)

    tensors = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    batches = DataLoader(tensors, batch_size=512, shuffle=True)
    net = FTTransformer().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    pos_weight = None
    if protocol == "archived":
        pos_weight = torch.tensor([1., 1.2, 4., 3.], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    net.train()
    with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["epoch", "train_loss"])
        for epoch in range(1, epochs + 1):
            total = 0.0
            for inputs, labels in batches:
                optimizer.zero_grad()
                loss = loss_fn(net(inputs.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
                total += loss.item()
            writer.writerow([epoch, total / len(batches)])
            if epoch % 5 == 0 or epoch == epochs:
                print(f"Epoch {epoch}/{epochs}, loss {total / len(batches):.4f}")
    torch.save(net.state_dict(), folder / "weights.pth")

    net.eval()

    @torch.no_grad()
    def evaluate(indices):
        z = torch.tensor((data["X"][indices] - mu) / sd, dtype=torch.float32)
        return torch.cat([net(b.to(device)).sigmoid().cpu() for b in z.split(256)]).numpy()

    truth, p = data["Y"][calibration], evaluate(calibration)
    cutoffs = youden_cutoffs(truth, p, protocol)
    np.savez(folder / "calibration.npz", thresholds=cutoffs, labels=LABELS, truth=truth, scores=p,
             version=version, per_class=per_class, epochs=epochs, seed=seed, protocol=protocol,
             fit_indices=fit, calibration_indices=calibration)
    print("Youden cutoffs:", dict(zip(LABELS, cutoffs)))
    if test is not None:
        truth, p = data["Y"][test], evaluate(test)
        np.savez(folder / "test.npz", test_indices=test, truth=truth, scores=p, labels=LABELS)
    flags = decide(p, cutoffs, protocol)
    sample = "Test" if test is not None else "Calibration"
    print(f"{sample} label accuracies:", dict(zip(LABELS, (flags == truth).mean(0))))
    print(f"{sample} Hamming loss:", (flags != truth).mean())
    print("Local run directory:", folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SETTINGS, required=True)
    parser.add_argument("--protocol", choices=("manuscript", "archived"), default="manuscript",
                        help="Default: mean BCE and separate calibration/test. Archived: weighted M5/M6.")
    parser.add_argument("--per-class", type=int, default=1600)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="cpu or cuda")
    args = parser.parse_args()
    train(args.model, args.per_class, args.epochs, args.seed, args.device, args.protocol)
