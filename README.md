# Uncertainty-aware chest X-ray diagnosis

**Status:** version 1 complete (December 2026): the MC dropout study of my trained model on the test X-rays (Kaggle GPU, 6 Dec 2026) and a CPU pilot with a deep-ensemble comparison. Steps 2–5 in the plan below are possible extensions.
**Author:** Muhammad Ibrahim, MS Data Science, IQRA University, Karachi

This project extends my *Advanced Deep Learning* final project (IQRA University, Fall 2025): a VGG16-based classifier for chest X-rays (COVID-19, pneumonia, normal), deployed as a FastAPI service in Docker. A model that is wrong with high confidence is dangerous in a clinic. The question here is whether the classifier knows when it might be wrong, and whether it can tell *why*: because the image itself is ambiguous (aleatoric uncertainty) or because the model lacks knowledge (epistemic uncertainty).

## Research questions

1. How well calibrated is the trained classifier, and does MC dropout improve calibration?
2. Can uncertainty scores flag the model's own mistakes, so that uncertain X-rays are referred to a radiologist (selective prediction)?
3. Do aleatoric and epistemic uncertainty behave as theory predicts under distribution shift (noise, blur)?
4. How do MC dropout, deep ensembles and a last-layer Laplace approximation compare?
5. Is the aleatoric/epistemic split meaningful? Tested on CIFAR-10N, where real human annotator disagreement gives a ground truth for how ambiguous each image is.

## Plan

| Step | What | Status |
|---|---|---|
| 0 | Pilot: the same classifier head (Dense 256, dropout 0.5) written from scratch in NumPy, trained on 8×8 digits; MC dropout vs a 5-network deep ensemble | **Done, results below** (`pilot/mc_dropout_digits.py`) |
| 1 | MC dropout on the trained model: calibration, selective prediction, per-class uncertainty, noise and blur shift | **Done, results below** (`notebooks/01_mc_dropout_baseline.ipynb`, run on Kaggle) |
| 2 | Deep ensemble of 5 retrained classifier heads | Possible extension |
| 3 | Last-layer Laplace approximation | Possible extension |
| 4 | Uncertainty decomposition on CIFAR-10N vs human disagreement | Possible extension |
| 5 | Short report (4–6 pages, LaTeX) | Possible extension |

## How to run step 1 again (Kaggle, free GPU)

1. Upload `model.h5` as a **private** Kaggle dataset.
2. Create a Kaggle notebook from `notebooks/01_mc_dropout_baseline.ipynb`.
3. Add two inputs: the chest X-ray dataset with `COVID19`, `NORMAL` and `PNEUMONIA` folders, and your model dataset.
4. Turn on a GPU accelerator and run all cells. Results land in `/kaggle/working/results/` (`01_mc_dropout.json`, `reliability.png`, `selective_prediction.png`, `shift.png`).

Metrics live in `uncertainty_metrics.py` (NumPy only): accuracy, NLL, Brier score, ECE/MCE, reliability bins, total/aleatoric/epistemic decomposition, risk–coverage curves (AURC) and error-detection AUROC. `test_metrics.py` checks them on synthetic data.

## Pilot results (step 0: digits, CPU, 5 seeds)

Run with `python pilot/mc_dropout_digits.py` (about 20 seconds; NumPy and scikit-learn only). Each seed is a new stratified 70/30 split of the 1,797 digits; the network has one hidden layer of 256 ReLU units with dropout 0.5, trained with Adam for 60 epochs.

| Method | Accuracy | NLL | Brier | ECE (15 bins) | Mistake-detection AUROC (entropy) |
|---|---|---|---|---|---|
| Deterministic network | 97.8% | 0.085 | 0.038 | **0.018** | 0.959 |
| MC dropout (T = 50) | 97.7% | 0.102 | 0.043 | 0.040 | 0.959 |
| Deep ensemble (5 networks) | 97.8% | **0.082** | **0.037** | 0.022 | **0.964** |

| Detecting unfamiliar inputs (AUROC) | 1 − max prob | Total entropy | Epistemic part |
|---|---|---|---|
| Digits rotated 90°: deterministic | 0.39 | 0.39 | – |
| Digits rotated 90°: MC dropout | 0.44 | 0.43 | 0.47 |
| Digits rotated 90°: deep ensemble | 0.39 | 0.39 | 0.48 |
| Shuffled pixels: deterministic | 0.92 | 0.92 | – |
| Shuffled pixels: MC dropout | 0.93 | 0.94 | 0.95 |
| Shuffled pixels: deep ensemble | 0.93 | 0.94 | **0.98** |

![Aleatoric and epistemic uncertainty under input noise](results/pilot_noise.png)

What the pilot shows:

- **MC dropout made the network under-confident** (mean confidence 0.94 vs accuracy 0.98), which doubled the calibration error; the deep ensemble kept calibration close to the single network and had the best NLL and Brier score.
- **Uncertainty catches mistakes well** (AUROC about 0.96 for all three), so referring the least certain cases to a human works on in-distribution data.
- **Uncertainty can be confidently wrong about unfamiliar inputs.** On digits rotated by 90° all three methods are *more* confident than on normal digits (AUROC below 0.5): about 99% of rotated digits go to a single class, with mean confidence 0.96–0.98. Shuffled-pixel images, which are far from the training data, are detected well, best by the ensemble's epistemic part (0.98). This matches the known overconfidence of ReLU networks away from the training data, and it is the failure that matters clinically: an unusual X-ray need not look "uncertain".
- **The decomposition is only partly clean.** Under growing Gaussian noise both parts rise; MC dropout's epistemic part grows about 5×, but its aleatoric part grows too, and the ensemble's epistemic part stays small throughout (below 0.04 nats). Whether entropy-based decompositions measure what they claim is an open question (Wimmer et al., 2023), which step 4 tests with real annotator disagreement.

## Chest X-ray results (step 1: Kaggle, 2 × T4 GPU, 6 Dec 2026)

My trained model (`model.h5`, loaded unchanged: frozen VGG16 base, 6.4 M trainable head parameters) evaluated on the 1,288 test X-rays of the public Kaggle dataset *Chest X-ray (Covid-19 & Pneumonia)* (`prashant268/chest-xray-covid19-pneumonia`, `Data/test`: 116 COVID-19, 317 normal, 855 pneumonia). MC dropout uses T = 50 passes. TensorFlow 2.21, Keras 3.13. The numbers are copied from the run's printed output into [`results/kaggle_step1_summary.json`](results/kaggle_step1_summary.json); the run is the private Kaggle notebook `mibrahimrajput/chest-xray-uncertainty-mc-dropout`.

| Method | Accuracy | NLL | Brier | ECE (15 bins) | AURC | Mistake-detection AUROC (entropy) |
|---|---|---|---|---|---|---|
| Deterministic | 96.58% | 0.117 | 0.053 | 0.021 | 0.0028 | **0.943** |
| MC dropout (T = 50) | **96.66%** | **0.094** | **0.051** | **0.009** | 0.0029 | 0.939 |

| Class (MC dropout) | Test images | Accuracy | Mean aleatoric | Mean epistemic |
|---|---|---|---|---|
| COVID-19 | 116 | 95.7% | 0.060 | **0.045** |
| Normal | 317 | 97.8% | 0.035 | 0.019 |
| Pneumonia | 855 | 96.4% | 0.039 | 0.018 |

![Accuracy, calibration and uncertainty under noise and blur](results/kaggle_shift.png)

What step 1 shows:

- **On real X-rays, MC dropout improved calibration** (ECE 0.021 → 0.009, NLL 0.117 → 0.094) at the same accuracy. This is the opposite of the digits pilot, where MC dropout made the small network under-confident, so the effect depends on the model and data.
- **Uncertainty flags mistakes well** (AUROC 0.94), so referring the least certain X-rays to a radiologist is a realistic use.
- **The model is least sure about COVID-19**, the rarest class in the test set (116 images): its epistemic uncertainty is 2.3–2.5 times that of normal or pneumonia X-rays, and its accuracy is the lowest (95.7%).
- **Uncertainty rises with mild corruption but fails under severe blur.** Both parts grow with noise and blur up to blur σ = 3. At σ = 5, accuracy falls to 12.5% (below the 33% of guessing) with a calibration error of 0.69, yet uncertainty is *lower* than at σ = 3: the model is confidently wrong. This matches the rotated-digit failure in the pilot and is the clinically dangerous case.
- **These are clean held-out results.** My 2025 training notebook (Kaggle, `Classification/Ibrahim-73443`) trains on the same dataset's `train` folder (5,144 X-rays) for 50 epochs with no validation data and no early stopping, then evaluates once on the `test` folder (1,288 X-rays). The test X-rays were never used for training or for choosing the model.

## Related work that motivates this project

- Y. Gal and Z. Ghahramani (2016), *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*, ICML.
- B. Lakshminarayanan, A. Pritzel and C. Blundell (2017), *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS.
- M. Hein, M. Andriushchenko and J. Bitterwolf (2019), *Why ReLU Networks Yield High-Confidence Predictions Far Away From the Training Data and How to Mitigate the Problem*, CVPR.
- L. Wimmer, Y. Sale, P. Hofman, B. Bischl and E. Hüllermeier (2023), *Quantifying Aleatoric and Epistemic Uncertainty in Machine Learning: Are Conditional Entropy and Mutual Information Appropriate Measures?*, UAI.
- A. Kendall and Y. Gal (2017), *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*, NeurIPS.
- E. Hüllermeier and W. Waegeman (2021), *Aleatoric and epistemic uncertainty in machine learning: an introduction to concepts and methods*, Machine Learning.
- E. Daxberger et al. (2021), *Laplace Redux: Effortless Bayesian Deep Learning*, NeurIPS.
- J. Wei et al. (2022), *Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations* (CIFAR-10N), ICLR.
