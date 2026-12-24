"""Train a small 1D-CNN on the beats. Run: python python/train.py"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ecg.config import CLASSES

VAL_RECORDS = [106, 118, 201, 223]  # held out from training to pick the best epoch


def make_model():
    def block(i, o):
        return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o),
                             nn.ReLU(), nn.MaxPool1d(2))

    return nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                         nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(64 * 8, len(CLASSES)))


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b).argmax(1) for b in x.split(1024)]).numpy()


def report(y, pred):
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y, pred), 1)
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return cm, precision, recall, f1


def main():
    torch.manual_seed(42)
    train, test = np.load("data/processed/train.npz"), np.load("data/processed/test.npz")
    is_val = np.isin(train["record"], VAL_RECORDS)

    x = torch.from_numpy(train["x"]).unsqueeze(1)
    y = torch.from_numpy(train["y"])
    x_tr, y_tr, x_val = x[~is_val], y[~is_val], x[is_val]
    y_val = train["y"][is_val]

    # rare classes get a bigger weight (square root keeps it from going too far)
    counts = torch.bincount(y_tr, minlength=len(CLASSES)).float()
    weights = torch.sqrt(counts.sum() / counts.clamp(min=1))
    weights[CLASSES.index("Q")] = 1.0  # too few Q beats to boost

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for epoch in range(1, 11):
        model.train()
        for idx in torch.randperm(len(x_tr)).split(128):
            optimizer.zero_grad()
            loss_fn(model(x_tr[idx]), y_tr[idx]).backward()
            optimizer.step()
        score = report(y_val, predict(model, x_val))[3][:3].mean()  # N, S, V
        print(f"epoch {epoch}: validation F1 (N,S,V) = {score:.3f}", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), "models/ecg_cnn.pt")

    # the test patients are used only here, after the model is chosen
    model.load_state_dict(torch.load("models/ecg_cnn.pt", weights_only=True))
    y_test = test["y"]
    cm, precision, recall, f1 = report(y_test, predict(model, torch.from_numpy(test["x"]).unsqueeze(1)))
    lines = [f"accuracy: {cm.diagonal().sum() / cm.sum():.3f}",
             f"macro F1 (N,S,V,F): {f1[:4].mean():.3f}", "",
             "class  precision  recall     F1  beats"]
    lines += [f"{c:<5}  {p:9.3f}  {r:6.3f}  {f:5.3f}  {s:5d}"
              for c, p, r, f, s in zip(CLASSES, precision, recall, f1, cm.sum(1))]
    lines += ["", "confusion matrix (rows = true, columns = predicted)", str(cm)]
    text = "\n".join(lines)
    print(text)
    Path("results/report.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
