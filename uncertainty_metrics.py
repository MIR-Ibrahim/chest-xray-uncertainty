"""Uncertainty and calibration metrics for multi-class classifiers (NumPy only).

All functions take `probs` of shape (T, N, K) for T stochastic forward passes
(MC dropout samples or ensemble members), N examples and K classes, or (N, K)
for a single deterministic prediction, and integer labels `y` of shape (N,).
"""
import numpy as np

EPS = 1e-12


def _mean_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    return probs.mean(axis=0) if probs.ndim == 3 else probs


def entropy(p, axis=-1):
    p = np.clip(p, EPS, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def uncertainty_decomposition(probs):
    """Split total predictive entropy into aleatoric and epistemic parts.

    total     = H[ E_t p_t ]            (entropy of the mean prediction)
    aleatoric = E_t H[ p_t ]            (expected entropy)
    epistemic = total - aleatoric       (mutual information between y and the model)
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 3:
        raise ValueError("need (T, N, K) samples for a decomposition")
    total = entropy(probs.mean(axis=0))
    aleatoric = entropy(probs).mean(axis=0)
    epistemic = np.maximum(total - aleatoric, 0.0)
    return total, aleatoric, epistemic


def accuracy(probs, y):
    return float((_mean_probs(probs).argmax(-1) == y).mean())


def nll(probs, y):
    p = _mean_probs(probs)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0)).mean())


def brier(probs, y):
    p = _mean_probs(probs)
    onehot = np.eye(p.shape[1])[y]
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def calibration_bins(probs, y, n_bins=15):
    """Confidence-binned accuracy for reliability diagrams and ECE."""
    p = _mean_probs(probs)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append((edges[b], edges[b + 1], int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return rows


def ece(probs, y, n_bins=15):
    n = len(y)
    return float(sum(cnt / n * abs(acc - c) for _, _, cnt, c, acc in calibration_bins(probs, y, n_bins)))


def mce(probs, y, n_bins=15):
    rows = calibration_bins(probs, y, n_bins)
    return float(max(abs(acc - c) for _, _, _, c, acc in rows)) if rows else 0.0


def selective_curve(probs, y, score):
    """Accuracy when keeping only the most certain fraction of examples.

    `score` is an uncertainty score (higher = less certain). Returns coverage,
    accuracy at that coverage, and the area under the risk-coverage curve (AURC,
    lower is better).
    """
    p = _mean_probs(probs)
    correct = (p.argmax(axis=1) == y).astype(float)
    order = np.argsort(score, kind="stable")
    kept_correct = np.cumsum(correct[order])
    n_kept = np.arange(1, len(y) + 1)
    coverage = n_kept / len(y)
    acc = kept_correct / n_kept
    aurc = float(np.mean(1.0 - acc))
    return coverage, acc, aurc


def misclassification_auroc(probs, y, score):
    """AUROC of an uncertainty score for flagging the model's own mistakes."""
    from sklearn.metrics import roc_auc_score
    wrong = (_mean_probs(probs).argmax(axis=1) != y).astype(int)
    if wrong.min() == wrong.max():
        return float("nan")
    return float(roc_auc_score(wrong, score))


def summary(probs, y):
    """One dict with every headline number, ready for results JSON."""
    out = {
        "n": int(len(y)),
        "accuracy": accuracy(probs, y),
        "nll": nll(probs, y),
        "brier": brier(probs, y),
        "ece_15": ece(probs, y),
        "mce_15": mce(probs, y),
    }
    p = _mean_probs(probs)
    scores = {"total_entropy": entropy(p), "one_minus_max_prob": 1.0 - p.max(axis=1)}
    if np.asarray(probs).ndim == 3:
        tot, ale, epi = uncertainty_decomposition(probs)
        scores.update({"aleatoric": ale, "epistemic": epi})
        out.update({"mean_total": float(tot.mean()), "mean_aleatoric": float(ale.mean()), "mean_epistemic": float(epi.mean())})
    for name, s in scores.items():
        out[f"aurc_{name}"] = selective_curve(probs, y, s)[2]
        out[f"auroc_error_{name}"] = misclassification_auroc(probs, y, s)
    return out
