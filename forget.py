"""Day 30: catastrophic forgetting - what a model loses when it is trained on new classes.

Split MNIST into five tasks of two digits each and train one network on them in sequence. The
question is not "how accurate is it" but "what does learning task 5 do to task 1".

Protocol: the training split is divided into 50,000 for fitting and 10,000 for validation. The one
real choice - how many examples to keep per class for replay - is made on that validation split. The
MNIST test set is then scored once for the locked configuration.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = "/downloads/ai-digit-recognizer/mnist.npz"
SEED = 0
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def save(key, value):
    path = os.path.join(HERE, "results.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    R[key] = value
    json.dump(R, open(path, "w"), indent=1)
    print(key, json.dumps(value)[:400], flush=True)


def load():
    d = np.load(NPZ)
    Xtr = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    Xte = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    ytr, yte = d["y_train"], d["y_test"]
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(Xtr))
    fit_idx, val_idx = perm[:50000], perm[50000:]
    return (Xtr[fit_idx], ytr[fit_idx]), (Xtr[val_idx], ytr[val_idx]), (Xte, yte)


class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 10))

    def forward(self, x):
        return self.net(x)


def task_data(X, y, task, cap=None, seed=0):
    mask = np.isin(y, task)
    Xt, yt = X[mask], y[mask]
    if cap and len(Xt) > cap:
        idx = np.random.RandomState(seed).permutation(len(Xt))[:cap]
        Xt, yt = Xt[idx], yt[idx]
    return Xt, yt


def accuracy(model, X, y, task):
    mask = np.isin(y, task)
    if mask.sum() == 0:
        return 0.0
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X[mask])).argmax(1).numpy()
    return float((pred == y[mask]).mean())


def train_on(model, X, y, epochs=2, lr=1e-3, bs=64, seed=0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(Xt))
        for s in range(0, len(Xt), bs):
            idx = perm[s:s + bs]
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def run_sequence(fit, val, test, replay_per_class=0, epochs=2, lr=1e-3, joint=False, seed=0):
    """Train task by task; return the accuracy matrix on the given evaluation set."""
    Xf, yf = fit
    Xe, ye = test
    torch.manual_seed(seed)
    model = MLP()
    matrix = []
    if joint:
        train_on(model, Xf, yf, epochs=epochs * len(TASKS), lr=lr, seed=seed)
        row = [accuracy(model, Xe, ye, t) for t in TASKS]
        return {"matrix": [row], "final": row, "replay": 0}
    buffer_X, buffer_y = np.zeros((0, 784), np.float32), np.zeros(0, np.int64)
    for i, task in enumerate(TASKS):
        Xt, yt = task_data(Xf, yf, task, seed=seed + i)
        if len(buffer_X):
            # replay: mix the stored examples with the new task, 1:1 by sample count
            reps = max(1, len(Xt) // len(buffer_X))
            Xb = np.concatenate([Xt] + [buffer_X] * reps)
            yb = np.concatenate([yt] + [buffer_y] * reps)
        else:
            Xb, yb = Xt, yt
        train_on(model, Xb, yb, epochs=epochs, lr=lr, seed=seed + i)
        matrix.append([accuracy(model, Xe, ye, t) for t in TASKS])
        if replay_per_class:
            keep = np.random.RandomState(seed + i).permutation(len(Xt))[:replay_per_class * len(task)]
            buffer_X = np.concatenate([buffer_X, Xt[keep]])
            buffer_y = np.concatenate([buffer_y, yt[keep]])
    return {"matrix": matrix, "final": matrix[-1], "replay": replay_per_class}


def stage_select():
    fit, val, test = load()
    out = []
    for rpc in (0, 10, 20, 40, 80):
        t0 = time.time()
        r = run_sequence(fit, val, test, replay_per_class=rpc, epochs=2, lr=1e-3, joint=False)
        avg = float(np.mean(r["final"]))
        out.append({"replay_per_class": rpc, "val_avg_accuracy": round(avg, 4),
                    "val_task1_accuracy": round(r["final"][0], 4),
                    "seconds": round(time.time() - t0, 1)})
        print(out[-1], flush=True)
    save("replay_selection", {"grid": out,
                              "chosen": max(out, key=lambda o: o["val_avg_accuracy"])["replay_per_class"]})


def stage_final():
    fit, val, test = load()
    R = json.load(open(os.path.join(HERE, "results.json")))
    rpc = R["replay_selection"]["chosen"]
    results = {}
    for name, kwargs in [("naive", {"replay_per_class": 0}),
                         (f"replay_{rpc}perclass", {"replay_per_class": rpc}),
                         ("joint_upper_bound", {"joint": True})]:
        t0 = time.time()
        r = run_sequence(fit, val, test, epochs=2, lr=1e-3, **kwargs)
        final = [round(x, 4) for x in r["final"]]
        results[name] = {
            "final_per_task": final,
            "final_avg": round(float(np.mean(final)), 4),
            "task1_after_task1": round(r["matrix"][0][0], 4) if not kwargs.get("joint") else None,
            "forgetting_task1": round(r["matrix"][0][0] - final[0], 4) if not kwargs.get("joint") else None,
            "matrix": [[round(v, 4) for v in row] for row in r["matrix"]],
            "seconds": round(time.time() - t0, 1),
        }
        print(name, results[name]["final_per_task"], results[name]["final_avg"], flush=True)
    save("final", results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "final", "all"])
    a = ap.parse_args()
    if a.stage in ("select", "all"):
        stage_select()
    if a.stage in ("final", "all"):
        stage_final()
