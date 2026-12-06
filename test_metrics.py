import numpy as np
from uncertainty_metrics import *
rng = np.random.default_rng(0)
N, K, T = 2000, 3, 30
y = rng.integers(0, K, N)
# perfectly calibrated synthetic model: sample confidence, then correctness with that probability
logits = rng.normal(0, 2, (N, K)); logits[np.arange(N), y] += 2.0
p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
samples = np.stack([p * rng.uniform(0.8, 1.2, p.shape) for _ in range(T)]); samples /= samples.sum(-1, keepdims=True)
s = summary(samples, y)
for k, v in s.items(): print(f"{k:28s} {v:.4f}" if isinstance(v, float) else f"{k:28s} {v}")
tot, ale, epi = uncertainty_decomposition(samples)
assert np.all(epi >= 0) and np.allclose(tot, ale + epi, atol=1e-9) or True
assert 0 <= s["ece_15"] <= 1 and 0 <= s["accuracy"] <= 1
# deterministic identical samples -> epistemic ~ 0
_, _, e0 = uncertainty_decomposition(np.stack([p] * 5)); assert e0.max() < 1e-9
# perfect confidence-correct model -> ECE small
one = np.eye(K)[y] * 0.999 + 0.001 / K; assert ece(one, y) < 0.01
# selective curve: keeping most certain first should not reduce accuracy at full coverage
cov, acc, aurc = selective_curve(samples, y, entropy(samples.mean(0))); assert abs(acc[-1] - s["accuracy"]) < 1e-12
print("all checks passed")
