<div align="center">

# Who Buys Online, and Can We Predict It?
### Purchase Factors and a Behavior-Aware Adaptive Ensemble with Leakage-Controlled Evaluation

**Conversion profiling · Effect sizes with uncertainty · Adjusted odds ratios · Calibrated experts · Session gating · Out-of-fold thresholds · PageValues leakage control**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x%2B-189AB4)
![Task](https://img.shields.io/badge/Task-Purchase%20Prediction-4C8BF5)
![Data](https://img.shields.io/badge/Data-UCI%2012%2C330%20sessions-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## TL;DR

This repository answers three questions with the public **UCI Online Shoppers Purchasing Intention** dataset: **who buys**, **what influences buying**, and **how well purchases can be predicted** without information leaking from the test data.

New visitors convert at **24.9%** against **13.9%** for returning visitors, and November peaks at **25.4%**. Buyers view more product pages and move through pages with low exit rates. Each standard-deviation rise in exit rate cuts the odds of purchase by **69%**.

For prediction, our **BCSAE** (Behavior-aware Calibrated Session-gated Adaptive Ensemble) has the best cross-validated **F1 (0.685)** and **PR-AUC (0.749)**. However, it **ties a threshold-tuned XGBoost** on the holdout, and its gate adds nothing measurable. Removing **PageValues** halves PR-AUC (**0.742 → 0.372**) for every model.

> Everything runs from one notebook, `who_buys_bcsae.ipynb`, which reproduces every table and figure in the paper from the raw CSV in about 5 minutes on a laptop CPU.

---

## Highlights

- **Buyer profile with uncertainty:** conversion rates with Wilson 95% confidence intervals, chi-square tests and Cramér's V for every visitor and context variable.
- **Effect sizes, not just p-values:** buyers and non-buyers are compared with medians, Mann–Whitney U and the probability of superiority.
- **Adjusted factors:** multivariable logistic regression (odds ratios per standard deviation), fitted with and without PageValues.
- **Readable buyer profiles:** a depth-3 decision tree turns the factors into groups of visitors.
- **BCSAE:**
  - out-of-fold Platt calibration of three experts (logistic regression, random forest, XGBoost)
  - a softmax session gate
  - an F1-optimal threshold chosen on out-of-fold predictions
- **Leakage control:** every fitted step stays inside the training folds, and each model is scored on the holdout only once.
- **Honest benchmarking:** nested cross-validation, bootstrap CIs, a paired bootstrap and exact McNemar tests.
- **Ablations:** feature sets E1–E8, imbalance handling (including SMOTENC) and duplicate sensitivity.
- **Explainability:** SHAP importance with and without PageValues.

---

## Method at a Glance

```mermaid
flowchart LR
    A["UCI sessions<br/>12,330 × 18"] --> B["Audit<br/>missing · duplicates"]
    B --> C["Stratified 80/20 split<br/>seed 42"]
    C --> D["Training set<br/>9,864"]
    C --> T["Holdout<br/>2,466 (382 buyers)"]

    D --> E["Who buys?<br/>conversion · χ² · Cramér's V"]
    D --> F["What matters?<br/>Mann–Whitney · logistic regression"]
    D --> G["8 behaviour-aware<br/>features"]

    G --> H1["Logistic regression"]
    G --> H2["Random forest"]
    G --> H3["XGBoost"]

    H1 --> P["Out-of-fold<br/>Platt calibration"]
    H2 --> P
    H3 --> P
    P --> Q["Softmax session gate<br/>visitor type · depth · risk"]
    Q --> R["F1-optimal threshold<br/>from OOF scores"]
    R --> S["BCSAE"]
    S --> T
    T --> U["Scored once<br/>with and without PageValues"]
```

---

## 1. Dataset

The study uses the public **Online Shoppers Purchasing Intention** dataset from the UCI Machine Learning Repository (Sakar et al., 2019).

**DOI**

```text
https://doi.org/10.24432/C5F88Q
```

| Class | Meaning | Sessions |
|---|---|---:|
| `Revenue = False` | Session ended without a purchase | 10,422 (84.53%) |
| `Revenue = True` | Session ended with a purchase | 1,908 (15.47%) |
| **Total** |  | **12,330** |

The data cover ten months; January and April are absent. There are 17 predictors:
- 6 page-engagement measures: counts and seconds for administrative, informational and product pages
- 3 Google Analytics measures: BounceRates, ExitRates and PageValues
- calendar variables: Month, SpecialDay and Weekend
- visitor and technology variables: VisitorType, TrafficType, Browser, OperatingSystems and Region

### Data split

| Partition | Sessions | Purchases | Use |
|---|---:|---:|---|
| Training | 9,864 | 1,526 | Fitting, 5-fold CV, OOF calibration, gate and threshold |
| Holdout | 2,466 | 382 | Scored once per model |

On the holdout, always predicting "no purchase" is already **84.51%** accurate. That is why the paper focuses on F1, MCC and PR-AUC instead of accuracy.

---

## 2. Who Buys? (RQ1)

| Variable | Highest conversion | Lowest conversion | Cramér's V |
|---|---|---|---:|
| Month | November, 25.4% | February, 1.6% | 0.177 |
| Traffic type | Type 8, 27.7% | Type 13, 5.8% | 0.170 |
| Visitor type | New, 24.9% | Returning, 13.9% | 0.105 |
| Special day | 0 (not near a holiday), 16.5% | 0.2–1.0, 3.4–8.3% | 0.08 |
| Region | — | — | no difference (p = 0.32) |

<p align="center"><img src="figures/Fig2_who_buys.png" width="85%"></p>

---

## 3. What Influences Buying? (RQ2)

| Measure | Buyers (median) | Non-buyers (median) | Probability of superiority A |
|---|---:|---:|---:|
| PageValues | 16.76 | 0.00 | 0.86 |
| Time on product pages (s) | 1,110 | 510 | 0.67 |
| Product pages viewed | 29 | 16 | 0.66 |
| Seconds per product page | 35.8 | 27.5 | 0.62 |
| BounceRates | 0.000 | 0.004 | 0.39 |
| ExitRates | 0.016 | 0.029 | 0.30 |

A is the chance that a random buyer scores higher than a random non-buyer (0.5 = no difference). All p < 0.001.

**Adjusted odds ratios** (per SD, logistic regression):

| Factor | With PageValues | Without PageValues |
|---|---:|---:|
| PageValues (log) | 4.15 | not in model |
| ExitRates | 0.56 | **0.31 (−69%)** |
| Product pages (log) | 1.17 | 1.26 |
| Seconds per product page (log) | 0.98 (n.s.) | 1.41 |
| Near a special day | 0.99 (n.s.) | 0.67 |
| New vs returning visitor | 1.70 | 1.43 |
| November vs May | 3.82 | 1.90 |
| Weekend | 1.06 (n.s.) | 1.00 (n.s.) |

<p align="center"><img src="figures/Fig7_odds_ratios.png" width="75%"></p>

---

## 4. BCSAE

BCSAE combines three **experts**: logistic regression, a random forest (200 trees) and XGBoost (400 trees, depth 4).

### 4.1 Out-of-fold calibration

Each expert is scored with 5-fold out-of-fold predictions on the training set. A Platt map is then fitted to each expert's scores:

```text
P_i(x) = σ( a_i · logit(s_i(x)) + b_i ),   i = 1, 2, 3
```

### 4.2 Session gate

The gate describes each session with `z(x)`:
- returning-visitor and new-visitor indicators
- `log(1 + N_total)`, the total pages viewed
- `A_risk = BounceRates × ExitRates`

A softmax over a linear function of `z(x)` gives each expert its weight:

```text
w(x) = softmax( Vᵀ [1, z̃(x)] ),   P_BCSAE(x) = Σ_i w_i(x) · P_i(x)
```

The ten gate parameters are fitted with L-BFGS on out-of-fold log-loss, with an L2 penalty λ = 0.01.

### 4.3 Decision threshold

The threshold τ is the one that maximises F1 on the out-of-fold training predictions. After that, the experts are refitted on the full training set, and the calibrators, gate and τ are reused unchanged.

---

## 5. Main Results

### Holdout (N = 2,466, 382 purchases)

| Model | τ | F1 | MCC | PR-AUC | TP / FP / FN |
|---|---:|---:|---:|---:|---|
| Majority baseline | 0.50 | 0.000 | 0.000 | 0.155 | 0 / 0 / 382 |
| Logistic regression | 0.50 | 0.592 | 0.515 | 0.622 | 284 / 294 / 98 |
| Decision tree (depth 8) | 0.50 | 0.600 | 0.533 | 0.594 | 314 / 350 / 68 |
| Random forest (200 trees) | 0.50 | 0.662 | 0.597 | 0.718 | 267 / 158 / 115 |
| XGBoost | 0.50 | 0.647 | 0.583 | 0.738 | 302 / 249 / 80 |
| XGBoost + OOF F1 threshold | 0.68 | **0.671** | **0.608** | 0.738 | 273 / 159 / 109 |
| **BCSAE (proposed)** | 0.32 | 0.663 | 0.598 | **0.742** | 278 / 179 / 104 |

The notebook prints the full table with all metrics.

### 5-fold cross-validation (training set, BCSAE nested)

| Model | F1 | MCC | PR-AUC |
|---|---:|---:|---:|
| Logistic regression | 0.617 ± 0.024 | 0.546 ± 0.029 | 0.657 ± 0.022 |
| Decision tree | 0.626 ± 0.012 | 0.562 ± 0.013 | 0.649 ± 0.024 |
| Random forest | 0.680 ± 0.018 | 0.619 ± 0.022 | 0.733 ± 0.016 |
| XGBoost | 0.673 ± 0.010 | 0.615 ± 0.011 | 0.742 ± 0.019 |
| **BCSAE (nested)** | **0.685 ± 0.008** | **0.626 ± 0.010** | **0.749 ± 0.018** |

### Is BCSAE better?

- **Paired bootstrap, BCSAE minus tuned XGBoost:** F1 −0.008 (95% CI −0.018 to 0.002); PR-AUC +0.004 (−0.002 to 0.011). Both intervals include zero.
- **Exact McNemar:** BCSAE is significantly better than logistic regression, the decision tree and default-threshold XGBoost (p < 0.001), but not than the random forest (p = 0.25) or OOF-weighted voting (p = 0.09).
- **Gate weights:** LR 0, XGBoost 0.65–0.73 and random forest 0.27–0.36 in every segment. BCSAE makes identical decisions with or without the gate.

---

## 6. PageValues and Other Ablations

**Suite A: feature sets** (XGBoost, 5-fold CV on the training set)

| Feature set | F1 | PR-AUC |
|---|---:|---:|
| E1 All 17 predictors | 0.673 | 0.742 |
| E2 Without PageValues | 0.431 | 0.372 |
| E3 Without BounceRates & ExitRates | 0.665 | 0.728 |
| E4 Without PageValues, BounceRates, ExitRates | 0.410 | 0.345 |
| E5 PageValues only | 0.667 | 0.616 |
| E6 Visitor & context variables only | 0.338 | 0.253 |
| E7 E1 + 8 engineered features | 0.668 | 0.745 |
| E8 E2 + 8 engineered features | 0.421 | 0.365 |

**Suite B: imbalance handling** (all inside training folds)

| Strategy | F1 | PR-AUC |
|---|---:|---:|
| None | 0.663 | 0.745 |
| Class weighting | 0.673 | 0.742 |
| Random undersampling | 0.640 | 0.714 |
| Random oversampling | 0.672 | 0.741 |
| SMOTENC | 0.673 | 0.717 |
| **F1-optimal threshold** | **0.682** | 0.745 |

**Suite C: duplicates.** Removing the 125 exact duplicates, or keeping identical rows in the same fold, changes every score by less than 0.005.

<p align="center"><img src="figures/Fig8_shap_importance.png" width="85%"></p>

PageValues is the average value of the pages a visitor saw *before completing a transaction*, so it may partly encode the purchase itself. We therefore treat the results without PageValues as the realistic benchmark.

---

## 7. Figures

| Figure | File | What it shows |
|---|---|---|
| Fig. 1 | `figures/Fig1_workflow.png` | Leakage-controlled workflow |
| Fig. 2 | `figures/Fig2_who_buys.png` | Conversion by visitor type, month, weekend and special day |
| Fig. 3 | `figures/Fig3_traffic.png` | Conversion by traffic type |
| Fig. 4 | `figures/Fig4_distributions.png` | PageValues and product time, buyers vs non-buyers |
| Fig. 5 | `figures/Fig5_bounce_exit.png` | Correlations and conversion by bounce/exit rate |
| Fig. 6 | `figures/Fig6_behaviour.png` | Conversion by PageValues, exit-rate band and product pages |
| Fig. 7 | `figures/Fig7_odds_ratios.png` | Adjusted odds ratios with and without PageValues |
| Fig. 8 | `figures/Fig8_shap_importance.png` | SHAP importance with and without PageValues |

---

## 8. Repository Layout

```text
who-buys-bcsae/
├── who_buys_bcsae.ipynb        # main notebook (executed, outputs saved)
├── README.md
├── requirements.txt
├── LICENSE
├── figures/                    # the 8 paper figures (600 dpi)
├── results/
│   ├── factors/                # RQ1–RQ2 outputs (results.json + figures)
│   └── models/                 # RQ3 outputs (results.json, SHAP + figures)
├── scripts/                    # same analysis as command-line scripts
│   ├── purchase_factors.py
│   └── bcsae_models.py
└── data/                       # CSV is downloaded here on first run (not tracked)
```

---

## 9. Quick Start

```bash
git clone https://github.com/<your-account>/who-buys-bcsae.git
cd who-buys-bcsae
pip install -r requirements.txt
jupyter notebook who_buys_bcsae.ipynb      # Kernel → Restart & Run All
```

The first cell downloads the CSV from UCI into `data/`. If you already have the file, place it at `data/online_shoppers_intention.csv`.

**Google Colab:** upload the notebook, run `!pip install -r requirements.txt` (or install the packages it lists), then run all cells.

**Command line (optional):**

```bash
python scripts/purchase_factors.py --data data/online_shoppers_intention.csv --out results/factors
python scripts/bcsae_models.py     --data data/online_shoppers_intention.csv --out results/models
```

---

## 10. Reproducibility

- **Seed:** 42 for the split, the cross-validation folds and every model.
- **Fold isolation:** scaling, one-hot encoding, resampling, calibration, gating and threshold selection are always fitted on training data only.
- **Fixed hyperparameters:** set in advance and never tuned on the holdout.
- **Library versions:** pinned in `requirements.txt` and printed in the notebook's last code cell.
- **Runtime:** about 5 minutes on a 2-core CPU. No GPU is needed.

---

## 11. Scope and Limitations

- **Narrow data:** one store, ten months, and session-level summaries, so the order of clicks within a visit is not observed.
- **Anonymous categories:** traffic source, browser, operating system and region are anonymous codes.
- **PageValues:** it may partly reflect the purchase, which is why every result is reported with and without it.
- **Associations, not causes:** the findings should be tested with experiments (e.g. A/B tests) before anyone acts on them.

---

## Citation

```bibtex
@misc{islam2026whobuys,
  title  = {Who Buys Online, and Can We Predict It? Purchase Factors and a Behavior-Aware
            Adaptive Ensemble with Leakage-Controlled Evaluation},
  author = {Islam, Bhuiyan Toufiqul and Sarkar, Shane Elliot and Naik, Rashi Pradeep and Sharad, Gaikwad Vaishnavi},
  year   = {2026},
  note   = {SolBridge International School of Business}
}
```

Dataset: Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908.

---

## Acknowledgements

We thank the creators of the Online Shoppers Purchasing Intention dataset and the UCI Machine Learning Repository for making the data public.

The code is released under the MIT License. The dataset is licensed CC BY 4.0 and is not redistributed in this repository.
