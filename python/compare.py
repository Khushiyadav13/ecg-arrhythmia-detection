"""Does beat timing help? Uses train and validation patients only. Run: python python/compare.py"""
import numpy as np
import torch
from torch import nn

from ecg.config import CLASSES
from train import VAL_RECORDS, report


class Model(nn.Module):
    """CNN reads the beat's shape; two timing numbers join before the last layer."""

    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))

        self.cnn = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                                 nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * 8 + 2, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, len(CLASSES)))

    def forward(self, x, rr):
        return self.head(torch.cat([self.cnn(x), rr], dim=1))


def predict(model, x, rr):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(a, b).argmax(1)
                          for a, b in zip(x.split(1024), rr.split(1024))]).numpy()


data = np.load("data/processed/train.npz")
is_val = np.isin(data["record"], VAL_RECORDS)
x = torch.from_numpy(data["x"]).unsqueeze(1)
rr = torch.from_numpy(data["rr"])
y = torch.from_numpy(data["y"])
y_val = data["y"][is_val]

counts = torch.bincount(y[~is_val], minlength=len(CLASSES)).float()
weights = torch.sqrt(counts.sum() / counts.clamp(min=1))
weights[CLASSES.index("Q")] = 1.0
loss_fn = nn.CrossEntropyLoss(weight=weights)

for name, timing in [("shape only", torch.zeros_like(rr)), ("shape + timing", rr)]:
    scores = []
    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        model = Model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(10):
            model.train()
            train_idx = torch.from_numpy(np.flatnonzero(~is_val))
            for idx in train_idx[torch.randperm(len(train_idx))].split(128):
                optimizer.zero_grad()
                loss_fn(model(x[idx], timing[idx]), y[idx]).backward()
                optimizer.step()
        # score after the last epoch, so no "best epoch" is picked on validation
        f1 = report(y_val, predict(model, x[is_val], timing[is_val]))[3][:3]
        scores.append(f1)
        print(f"{name}, seed {seed}: F1 N={f1[0]:.3f} S={f1[1]:.3f} V={f1[2]:.3f}", flush=True)
    means = np.mean(scores, axis=1)
    print(f"{name}: mean {means.mean():.3f}, range {means.min():.3f} to {means.max():.3f}\n")
