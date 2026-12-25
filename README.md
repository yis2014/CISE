<div align="center">
  <h1>CISE: Time Series Anomaly Detection as<br>Constrained Initial State Estimation</h1>
  <h4>
    • <a href="https://arxiv.org/abs/2612.40863">arXiv:2612.40863</a>
    • <a href="https://arxiv.org/pdf/2612.40863">PDF</a>
    • <a href="#citation">Citation</a> •
  </h4>
  <a href="https://raw.githubusercontent.com/yis2014/CISE/main/assets/framework.svg">
    <img src="assets/framework.svg" width="100%" alt="CISE learns shared dynamics from reference series, fits a single initial state to a query window, and combines law and state residuals into an anomaly score.">
  </a>
  <br>
  <a href="https://raw.githubusercontent.com/yis2014/CISE/main/assets/framework.svg">View full-size figure</a>
</div>

---

## 📈 Time Series Anomaly Detection with CISE

**CISE** detects anomalies in univariate and multivariate time series without labeled examples. It learns how a system evolves from normal reference data, then tests whether **one plausible initial state can explain the entire observation window**.

> 🔍 **Key insight**<br>
> Two normal oscillations can look different simply because they start at different phases. CISE allows the starting state to change while keeping the dynamics fixed.

### 🌟 How does CISE score a window?

- **Fit one initial state.** A single ridge regression finds weights shared by all time blocks and channels. The same weights combine nearby reference trajectories and their starting states.
- **Separate two sources of error.** The **law residual** measures how far the window falls outside the shared dynamics. The **state residual** measures how far the projected window falls from the local model of normal states and includes a ridge penalty.
- **Combine the residuals.** CISE calibrates the weights on reference data and computes $J = aL + bS$, where $L$ and $S$ are the law and state residuals.

The CPU implementation supports **offline localization**, **causal online detection**, and **cross-entity transfer** without pretraining or gradient updates.

## Citation

If you use CISE in your research, please cite the [arXiv preprint](https://arxiv.org/abs/2612.40863).

[BibTeX](https://arxiv.org/bibtex/2612.40863) · [CITATION.cff](CITATION.cff)

## 🗂️ Repository Layout

| Path | Purpose |
| --- | --- |
| [`cise/detector.py`](cise/detector.py) | Fits shared dynamics, scores windows, and explains residuals. |
| [`scripts/demo_quickstart.py`](scripts/demo_quickstart.py) | Demonstrates offline and online scoring on simulated signals. |
| [`scripts/evaluate_tsb_ad.py`](scripts/evaluate_tsb_ad.py) | Runs the univariate and multivariate TSB-AD benchmarks. |
| [`scripts/evaluate_cross_entity.py`](scripts/evaluate_cross_entity.py) | Evaluates transfer to held-out entities. |
| [`results/tsb_ad/`](results/tsb_ad/) | Contains per-series scores for 350 univariate and 180 multivariate series. |
| [`tests/`](tests/) | Checks the residual decomposition, causality, and edge cases. |
| [`assets/framework.svg`](assets/framework.svg) | Full-resolution vector diagram of the CISE framework. |

## 🧪 Environment

CISE depends only on `numpy`, `scipy`, and `scikit-learn`:

```bash
git clone https://github.com/yis2014/CISE.git
cd CISE
pip install -e .
```

Run the unit tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 🚀 Quickstart

Run the [oscillator demo](scripts/demo_quickstart.py) to score two simulated anomalies and inspect their law and state residuals. No dataset download is required.

```bash
python scripts/demo_quickstart.py
```

### 1. Single-Series Offline Localization & Causal Online Detection

```python
import numpy as np
from cise import CISE

# X_train: normal reference prefix (shape [T_train] or [T_train, C], T_train >= 100)
# X_test : test sequence (shape [T_test] or [T_test, C])
detector = CISE().fit(X_train)

offline_scores = detector.score(X_test, causal=False)  # Offline anomaly localization
online_scores  = detector.score(X_test, causal=True)   # Strictly causal online detection
```

### 2. Multi-Entity Fitting & Cross-Entity Generalization

```python
from cise import CISE

# Fit shared dynamics across multiple normal source recordings with distinct baselines/phases
detector = CISE().fit([source_entity_1, source_entity_2, source_entity_3])

# Score an unseen target entity zero-shot
target_scores = detector.score(unseen_target_entity, causal=False)

# Inspect orthogonal Law / State residuals and recovered constrained initial state
details = detector.explain(unseen_target_entity, ends=[200, 300])
print(details["law"], details["state"], details["initial_state"], details["trajectory"])
```

---

## 📊 Benchmark Reproduction

### TSB-AD Benchmark (350 Univariate & 180 Multivariate Series)

Precomputed per-file evaluation tables on the official [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) evaluation lists are available for [univariate](results/tsb_ad/Uni_CISE.csv) and [multivariate](results/tsb_ad/Multi_CISE.csv) series.

| Track | Series | Pretrained | Device | Mean VUS-PR | Mean VUS-ROC | Mean AUC-PR | Mean AUC-ROC |
|---|---:|:---:|:---:|---:|---:|---:|---:|
| **TSB-AD-U** | 350 | No | CPU | `0.7207` | `0.9540` | `0.6833` | `0.9411` |
| **TSB-AD-M** | 180 | No | CPU | `0.6506` | `0.9086` | `0.6320` | `0.8978` |

To reproduce from raw TSB-AD datasets:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python scripts/evaluate_tsb_ad.py --data_dir /path/to/TSB-AD/Datasets --track U --mode offline --output results_U.csv
python scripts/evaluate_tsb_ad.py --data_dir /path/to/TSB-AD/Datasets --track M --mode offline --output results_M.csv
```

### Cross-Entity Transfer Evaluation

```bash
python scripts/evaluate_cross_entity.py --smd_dir /path/to/SMD
```

---

## License

Released under the [MIT License](LICENSE).
