"""Pilot study, NumPy only (no TensorFlow): MC dropout vs a deep ensemble.

Same head as the chest X-ray model (Dense 256 + ReLU, Dropout 0.5, softmax),
trained from scratch on scikit-learn's 8x8 handwritten digits so the whole
uncertainty pipeline can be tested on a CPU in about a minute.

Questions:
  1. Does MC dropout improve calibration over the deterministic network?
  2. Can uncertainty flag the network's own mistakes (selective prediction)?
  3. Under growing input noise, does epistemic uncertainty rise as expected?
  4. Is epistemic uncertainty better than total uncertainty at spotting
     unfamiliar inputs: digits rotated by 90 degrees (near the training data)
     and images with shuffled pixels (far from it)?

Usage: python pilot/mc_dropout_digits.py   (writes results/pilot_digits.json and a figure)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import uncertainty_metrics as um  # noqa: E402

HIDDEN, P_DROP, EPOCHS, BATCH, LR, WD = 256, 0.5, 60, 64, 1e-3, 1e-4
T_MC, N_ENSEMBLE, SEEDS = 50, 5, 5
NOISE = [0.0, 0.1, 0.2, 0.3, 0.5]


class DropoutMLP:
    """One hidden layer, inverted dropout, softmax output, Adam, L2 weight decay."""

    def __init__(self, d_in, k, seed):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.W2 = rng.normal(0, np.sqrt(1.0 / HIDDEN), (HIDDEN, k))
        self.b2 = np.zeros(k)
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _forward(self, X, dropout):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        mask = ((self.rng.random(h.shape) > P_DROP) / (1.0 - P_DROP)) if dropout else np.ones_like(h)
        hd = h * mask
        return z1, mask, hd, self._softmax(hd @ self.W2 + self.b2)

    def fit(self, X, y):
        n, k = len(y), self.W2.shape[1]
        Y = np.eye(k)[y]
        for _ in range(EPOCHS):
            order = self.rng.permutation(n)
            for i in range(0, n, BATCH):
                b = order[i:i + BATCH]
                z1, mask, hd, p = self._forward(X[b], dropout=True)
                dz2 = (p - Y[b]) / len(b)
                dW2 = hd.T @ dz2 + WD * self.W2
                db2 = dz2.sum(axis=0)
                dz1 = (dz2 @ self.W2.T) * mask * (z1 > 0)
                dW1 = X[b].T @ dz1 + WD * self.W1
                db1 = dz1.sum(axis=0)
                self._adam([dW1, db1, dW2, db2])
        return self

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= LR * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + eps)

    def predict(self, X):
        return self._forward(X, dropout=False)[3]

    def predict_mc(self, X, T=T_MC):
        return np.stack([self._forward(X, dropout=True)[3] for _ in range(T)])


def rotate90(X):
    return np.rot90(X.reshape(-1, 8, 8), k=1, axes=(1, 2)).reshape(-1, 64)


def shuffle_pixels(X, seed):
    return X[:, np.random.default_rng(seed).permutation(X.shape[1])]


def ood_auroc(score_in, score_out):
    y = np.r_[np.zeros(len(score_in)), np.ones(len(score_out))]
    return float(roc_auc_score(y, np.r_[score_in, score_out]))


def scores(probs):
    """Uncertainty scores per example: total entropy, and the epistemic part if sampled."""
    p = probs.mean(axis=0) if probs.ndim == 3 else probs
    out = {"one_minus_max_prob": 1 - p.max(axis=1), "total_entropy": um.entropy(p)}
    if probs.ndim == 3:
        out["epistemic"] = um.uncertainty_decomposition(probs)[2]
    return out


def run_seed(seed):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    net = DropoutMLP(64, 10, seed).fit(Xtr, ytr)
    members = [net] + [DropoutMLP(64, 10, 1000 * seed + m).fit(Xtr, ytr) for m in range(1, N_ENSEMBLE)]
    methods = {
        "deterministic": lambda Z: net.predict(Z),
        "mc_dropout": lambda Z: net.predict_mc(Z),
        "deep_ensemble": lambda Z: np.stack([m.predict(Z) for m in members]),
    }
    res = {"seed": seed, "clean": {}, "noise": {}, "ood_rotated": {}, "ood_shuffled": {}}
    rng = np.random.default_rng(seed + 77)
    noisy = {s: np.clip(Xte + rng.normal(0, s, Xte.shape), 0, 1) for s in NOISE}
    Xrot = rotate90(Xte)
    Xshuf = shuffle_pixels(Xte, seed)
    for name, f in methods.items():
        P = f(Xte)
        res["clean"][name] = um.summary(P, yte)
        res["noise"][name] = []
        for s in NOISE:
            Pn = f(noisy[s])
            row = {"sigma": s, "accuracy": um.accuracy(Pn, yte), "ece_15": um.ece(Pn, yte)}
            if Pn.ndim == 3:
                tot, ale, epi = um.uncertainty_decomposition(Pn)
                row.update(total=float(tot.mean()), aleatoric=float(ale.mean()), epistemic=float(epi.mean()))
            else:
                row.update(total=float(um.entropy(Pn).mean()))
            res["noise"][name].append(row)
        s_in, s_rot, s_shuf = scores(P), scores(f(Xrot)), scores(f(Xshuf))
        res["ood_rotated"][name] = {k: ood_auroc(s_in[k], s_rot[k]) for k in s_in}
        res["ood_shuffled"][name] = {k: ood_auroc(s_in[k], s_shuf[k]) for k in s_in}
        Pr = f(Xrot)
        Pr = Pr.mean(axis=0) if Pr.ndim == 3 else Pr
        res["clean"][name]["rotated_mean_confidence"] = float(Pr.max(axis=1).mean())
        res["clean"][name]["rotated_share_top_class"] = float(np.bincount(Pr.argmax(1), minlength=10).max() / len(Pr))
        Pm = P.mean(axis=0) if P.ndim == 3 else P
        res["clean"][name]["mean_confidence"] = float(Pm.max(axis=1).mean())
    return res


def aggregate(runs):
    def ms(vals):
        vals = np.asarray(vals, dtype=float)
        return {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1))}

    out = {"clean": {}, "ood_rotated": {}, "ood_shuffled": {}, "noise": {}}
    for name in runs[0]["clean"]:
        out["clean"][name] = {k: ms([r["clean"][name][k] for r in runs]) for k in runs[0]["clean"][name]}
        for ood in ("ood_rotated", "ood_shuffled"):
            out[ood][name] = {k: ms([r[ood][name][k] for r in runs]) for k in runs[0][ood][name]}
        out["noise"][name] = [{k: ms([r["noise"][name][i][k] for r in runs]) for k in runs[0]["noise"][name][i]}
                              for i in range(len(NOISE))]
    return out


def figure(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.edgecolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True)
    colors = {"mc_dropout": "#257de0", "deep_ensemble": "#f47230"}
    labels = {"mc_dropout": "MC dropout (T = 50)", "deep_ensemble": "Deep ensemble (5 nets)"}
    for ax, part, title in [(axes[0], "aleatoric", "Aleatoric (expected entropy)"),
                            (axes[1], "epistemic", "Epistemic (mutual information)")]:
        for name in ("mc_dropout", "deep_ensemble"):
            rows = agg["noise"][name]
            xs = [r["sigma"]["mean"] for r in rows]
            m = np.array([r[part]["mean"] for r in rows])
            sd = np.array([r[part]["sd"] for r in rows])
            ax.plot(xs, m, color=colors[name], lw=2, marker="o", ms=6, label=labels[name])
            ax.fill_between(xs, m - sd, m + sd, color=colors[name], alpha=0.15, lw=0)
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("Gaussian noise added to the test images (σ)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean uncertainty (nats)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Pilot on sklearn digits, 5 seeds, mean ± s.d.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    runs = [run_seed(s) for s in range(SEEDS)]
    agg = aggregate(runs)
    (out / "pilot_digits.json").write_text(json.dumps({"settings": {
        "hidden": HIDDEN, "dropout": P_DROP, "epochs": EPOCHS, "T_mc": T_MC, "ensemble": N_ENSEMBLE,
        "seeds": SEEDS, "noise": NOISE}, "aggregate": agg, "runs": runs}, indent=2))
    figure(agg, out / "pilot_noise.png")
    keys = ["accuracy", "nll", "brier", "ece_15", "aurc_total_entropy", "auroc_error_total_entropy"]
    print(f"{'method':15s} " + " ".join(f"{k:>26s}" for k in keys))
    for name, d in agg["clean"].items():
        print(f"{name:15s} " + " ".join(f"{d[k]['mean']:>18.4f} ± {d[k]['sd']:.4f}" for k in keys))
    for ood in ("ood_rotated", "ood_shuffled"):
        print(f"\n{ood} AUROC:")
        for name, d in agg[ood].items():
            print(name, {k: f"{v['mean']:.3f} ± {v['sd']:.3f}" for k, v in d.items()})
    print("\nconfidence:")
    for name, d in agg["clean"].items():
        print(name, {k: round(d[k]["mean"], 3) for k in ("mean_confidence", "accuracy", "rotated_mean_confidence", "rotated_share_top_class")})
    print("\nNoise:")
    for name in ("mc_dropout", "deep_ensemble"):
        for r in agg["noise"][name]:
            print(name, {k: round(v["mean"], 4) for k, v in r.items()})


if __name__ == "__main__":
    main()
