"""SSIP model definitions and optional scoring with a local training run."""
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn

from simulate import LABELS, PERIODS, ROOT, SETTINGS


class FTTransformer(nn.Module):
    """The 20-feature, four-layer model from main_fs15Hz and its variants."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(1, 64)
        self.pos_emb = nn.Parameter(torch.randn(1, 21, 64) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1,
            batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=4)
        self.head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 4)
        )

    def forward(self, x):
        x = self.embedding(x.unsqueeze(-1))
        tokens = torch.cat((self.cls_token.expand(len(x), -1, -1), x), dim=1)
        return self.head(self.transformer(tokens + self.pos_emb)[:, 0])


class RawTransformer(nn.Module):
    """Experimental M4 from main.ipynb. Expects 38,400 standardized samples."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, 3, padding=1)
        self.pool = nn.MaxPool1d(2)
        layer = nn.TransformerEncoderLayer(32, 4, 64, 0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.fc1 = nn.Linear(32, 32)
        self.fc_out = nn.Linear(32, 4)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x[:, None, :]))).transpose(1, 2)
        pooled = self.transformer(x).mean(dim=1)
        return torch.sigmoid(self.fc_out(torch.relu(self.fc1(pooled))))


@torch.no_grad()
def scores(version, X, *, run_dir):
    """Score an (N,20) feature matrix using a trusted local train.py output."""
    folder = Path(run_dir)
    with np.load(folder / "calibration.npz", allow_pickle=False) as metadata:
        if metadata["version"].item() != version or tuple(metadata["labels"]) != LABELS:
            raise ValueError("Model configuration or label order differs from the training run")
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 20 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty array with 20 columns")
    mu, sd = [np.load(folder / f"{key}.npy", allow_pickle=False) for key in ("mu", "sd")]
    if (mu.shape != (20,) or sd.shape != (20,) or not np.all(sd > 0)
            or not np.isfinite(mu).all() or not np.isfinite(sd).all()):
        raise ValueError("Invalid feature scaler")
    # train.py includes a stabilizing epsilon in the saved standard deviations.
    z = torch.as_tensor((x - mu) / sd, dtype=torch.float32)
    net = FTTransformer()
    state = torch.load(folder / "weights.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()
    return torch.cat([torch.sigmoid(net(batch)) for batch in z.split(256)]).numpy()


def decide(probabilities, thresholds, protocol="manuscript"):
    """Apply fixed label-specific cutoffs in Trend, Burst, Spike, White order."""
    p = np.asarray(probabilities)
    t = np.asarray(thresholds)
    if p.ndim != 2 or p.shape[1] != 4 or t.shape != (4,):
        raise ValueError("Expected four scores per record and four cutoffs")
    if not np.isfinite(p).all() or np.isnan(t).any():
        raise ValueError("Invalid scores or cutoffs")
    if protocol == "manuscript":
        return p >= t
    if protocol == "archived":
        return p > t
    raise ValueError("Unknown training protocol")


def predict_labels(version, X, *, run_dir):
    """Return the four decisions using the run's calibration and tie rule."""
    p = scores(version, X, run_dir=run_dir)
    with np.load(Path(run_dir) / "calibration.npz", allow_pickle=False) as meta:
        # Runs saved before protocol metadata used strict >.
        protocol = meta["protocol"].item() if "protocol" in meta else "archived"
        return decide(p, meta["thresholds"], protocol)


def examples(version):
    """Load the 16 synthetic records for one sampling configuration."""
    fs, ns = SETTINGS[version]
    data = loadmat(ROOT / "data" / "waveforms" / f"SSIP_{version}_16.mat")
    if (data["model"].item() != version or data["fs_hz"].item() != fs
            or data["samples_per_period"].item() != ns or data["periods"].item() != PERIODS
            or tuple(data["label_names"].tolist()) != LABELS):
        raise ValueError(f"Unexpected metadata in the {version} example file")
    shapes = {
        "X": (16, 20), "Y": (16, 4), "current_period": (16, ns),
        "clean_period": (16, ns), "noisy_voltage": (16, ns * PERIODS),
    }
    for key, shape in shapes.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid {key} in the {version} example file")
    return data


if __name__ == "__main__":
    for name in SETTINGS:
        data = examples(name)
        print(name, "descriptors", data["X"].shape, "labels", data["Y"].shape)
