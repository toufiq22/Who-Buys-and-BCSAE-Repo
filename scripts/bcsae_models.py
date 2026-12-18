"""
BCSAE: Behavior-aware Calibrated Session-gated Adaptive Ensemble, with leakage-controlled evaluation,
on the UCI Online Shoppers Purchasing Intention dataset. Data only: no external costs or prices.

Reproduces the prediction part of the paper:
  * data audit and the draft's exploratory figures (distributions, bounce/exit, workflow)
  * holdout results for majority baseline, LR, DT, RF, XGBoost, soft voting, BCSAE and its ablations
  * feature ablations E1-E8 (XGBoost, 5-fold CV + holdout), with and without PageValues
  * imbalance handling (fold-isolated, incl. SMOTENC) and duplicate sensitivity
  * bootstrap 95% CIs, paired bootstrap, exact McNemar tests, gate weights

Decision thresholds: each tuned model uses the threshold that maximises F1 on its out-of-fold
training predictions; the holdout is used once per model.

Usage:
    python bcsae_models.py --data data/online_shoppers_intention.csv --out results_models
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from scipy.stats import binomtest

import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings("ignore")

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
SEED = 42

NUM_RAW = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
           "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
           "SpecialDay"]
CAT_RAW = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]
ENG = ["N_total", "T_total", "T_prod_avg", "R_time", "R_page", "T_page_avg", "A_risk", "D_exit"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EPS = 1e-6


# ----------------------------------------------------------------------------- data
def load(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE").astype(int)
    y = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
    X = df.drop(columns=["Revenue"])
    for c in ["Month", "VisitorType"]:
        X[c] = X[c].astype(str)
    return X, y


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["N_total"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
    X["T_total"] = X["Administrative_Duration"] + X["Informational_Duration"] + X["ProductRelated_Duration"]
    X["T_prod_avg"] = X["ProductRelated_Duration"] / (X["ProductRelated"] + EPS)
    X["R_time"] = X["ProductRelated_Duration"] / (X["T_total"] + EPS)
    X["R_page"] = X["ProductRelated"] / (X["N_total"] + EPS)
    X["T_page_avg"] = X["T_total"] / (X["N_total"] + EPS)
    X["A_risk"] = X["BounceRates"] * X["ExitRates"]
    X["D_exit"] = X["ExitRates"] - X["BounceRates"]
    return X


def audit(X: pd.DataFrame, y: pd.Series) -> dict:
    full = X.assign(Revenue=y)
    pred_dup = X.duplicated(keep=False)
    grp = full[pred_dup].groupby(list(X.columns))["Revenue"].nunique()
    return {
        "n_sessions": int(len(X)), "n_positive": int(y.sum()), "positive_rate": float(y.mean()),
        "imbalance_ratio": float((1 - y).sum() / y.sum()),
        "missing_cells": int(full.isna().sum().sum()),
        "exact_duplicate_rows_extra_copies": int(full.duplicated().sum()),
        "rows_in_identical_predictor_groups": int(pred_dup.sum()),
        "identical_predictor_groups_with_conflicting_labels": int((grp > 1).sum()),
        "months_present": [m for m in MONTH_ORDER if m in set(X["Month"])],
        "months_absent": [m for m in MONTH_ORDER if m not in set(X["Month"])],
        "specialday_unique_values": sorted(map(float, X["SpecialDay"].unique())),
        "sessions_with_zero_pagevalues_pct": float((X["PageValues"] == 0).mean()),
        "conversion_rate_pagevalues_zero": float(y[X["PageValues"] == 0].mean()),
        "conversion_rate_pagevalues_pos": float(y[X["PageValues"] > 0].mean()),
    }


# ----------------------------------------------------------------------------- feature sets (Suite A)
CONTEXT = ["Month", "VisitorType", "Weekend", "SpecialDay", "TrafficType", "Region", "Browser", "OperatingSystems"]


def feature_sets() -> dict[str, list[str]]:
    allraw = NUM_RAW + CAT_RAW
    return {
        "E1 All 17 original predictors": allraw,
        "E2 Without PageValues": [c for c in allraw if c != "PageValues"],
        "E3 Without BounceRates & ExitRates": [c for c in allraw if c not in ("BounceRates", "ExitRates")],
        "E4 Without PageValues, BounceRates, ExitRates": [c for c in allraw if c not in ("PageValues", "BounceRates", "ExitRates")],
        "E5 PageValues only": ["PageValues"],
        "E6 Contextual features only": CONTEXT,
        "E7 Original + 8 engineered features": allraw + ENG,
        "E8 E2 + engineered (no PageValues)": [c for c in allraw if c != "PageValues"] + [e for e in ENG],
    }


def preproc(cols: list[str]) -> ColumnTransformer:
    num = [c for c in cols if c not in CAT_RAW]
    cat = [c for c in cols if c in CAT_RAW]
    tr = []
    if num:
        tr.append(("num", StandardScaler(), num))
    if cat:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(tr, remainder="drop")


# ----------------------------------------------------------------------------- models
def base_models(pos_weight: float, fast: bool) -> dict:
    n_rf = 100 if fast else 200
    n_xgb = 150 if fast else 400
    return {
        "Logistic Regression (balanced)": LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED),
        "Decision Tree (max_depth=8, balanced)": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
        "Random Forest (200 trees, balanced)": RandomForestClassifier(n_estimators=n_rf, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "XGBoost (scale_pos_weight)": XGBClassifier(n_estimators=n_xgb, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                    colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                                                    scale_pos_weight=pos_weight, eval_metric="logloss",
                                                    n_jobs=-1, random_state=SEED, verbosity=0),
    }


EXPERTS = ["Logistic Regression (balanced)", "Random Forest (200 trees, balanced)", "XGBoost (scale_pos_weight)"]


def pipe(model, cols):
    return Pipeline([("pre", preproc(cols)), ("clf", clone(model))])


# ----------------------------------------------------------------------------- metrics
def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = {
        "F1": f1_score(y, yhat, zero_division=0), "Precision": precision_score(y, yhat, zero_division=0),
        "Recall": recall_score(y, yhat, zero_division=0), "Specificity": tn / (tn + fp) if tn + fp else 0.0,
        "Accuracy": (tp + tn) / len(y), "BalancedAcc": balanced_accuracy_score(y, yhat),
        "MCC": matthews_corrcoef(y, yhat), "Kappa": cohen_kappa_score(y, yhat),
        "ROC_AUC": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
        "PR_AUC": average_precision_score(y, p) if len(np.unique(p)) > 1 else float(np.mean(y)),
        "Brier": brier_score_loss(y, p), "Threshold": thr,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    return out


def best_f1_threshold(y, p) -> float:
    grid = np.linspace(0.02, 0.98, 97)
    return float(grid[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]))])


# ----------------------------------------------------------------------------- BCSAE
class PlattCalibrator:
    """1-D logistic recalibration of an expert's score, fitted on out-of-fold predictions."""

    def fit(self, p, y):
        z = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
        return self

    def transform(self, p):
        z = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


def gate_features(X: pd.DataFrame) -> np.ndarray:
    """Session descriptor z(x) for the gate: visitor type, browsing depth, attrition risk."""
    Xe = engineer(X) if "N_total" not in X else X
    return np.column_stack([
        (Xe["VisitorType"] == "Returning_Visitor").astype(float),
        (Xe["VisitorType"] == "New_Visitor").astype(float),
        np.log1p(Xe["N_total"].to_numpy(float)),
        Xe["A_risk"].to_numpy(float) * 100.0,
    ])


class SoftmaxGate:
    """w(x) = softmax(V^T [1, std(z(x))]); expert 1's column fixed at 0 for identifiability.
    Fitted by minimising the out-of-fold log-loss of the mixture  P = sum_i w_i(x) P_i(x)  + L2 penalty."""

    def __init__(self, lam=1e-2):
        self.lam = lam

    def _design(self, Z):
        return np.column_stack([np.ones(len(Z)), (Z - self.mu) / self.sd])

    def weights(self, Z):
        D = self._design(Z)
        logits = np.column_stack([np.zeros(len(D)), D @ self.V])
        return softmax(logits, axis=1)

    def fit(self, Z, P, y):
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        D = self._design(Z)
        k, d = P.shape[1], D.shape[1]

        def loss(v):
            V = v.reshape(d, k - 1)
            W = softmax(np.column_stack([np.zeros(len(D)), D @ V]), axis=1)
            q = np.clip((W * P).sum(1), 1e-9, 1 - 1e-9)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)) + self.lam * np.sum(V[1:] ** 2)

        r = minimize(loss, np.zeros(d * (k - 1)), method="L-BFGS-B")
        self.V = r.x.reshape(d, k - 1)
        return self

    def predict(self, Z, P):
        return (self.weights(Z) * P).sum(1)


def fit_global_weights(P, y):
    """Static convex weights (globally weighted soft voting), fitted on OOF log-loss."""
    k = P.shape[1]

    def loss(a):
        w = softmax(np.r_[0.0, a])
        q = np.clip(P @ w, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    return softmax(np.r_[0.0, minimize(loss, np.zeros(k - 1), method="L-BFGS-B").x])


def oof_predictions(models: dict, cols, X, y, n_splits=5, seed=SEED) -> np.ndarray:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    P = np.zeros((len(X), len(models)))
    for tr, va in skf.split(X, y):
        for j, m in enumerate(models.values()):
            P[va, j] = pipe(m, cols).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return P


class BCSAE:
    """Behavior-aware Calibrated Session-gated Adaptive Ensemble.

    1. Experts M1..M3 produce out-of-fold scores on the training set (5-fold).
    2. Each expert's OOF score is Platt-calibrated -> P_i(x).
    3. A softmax gate over z(x) is fitted on the calibrated OOF scores.
    4. The decision threshold is the one that maximises F1 on the OOF mixture.
    5. Experts are refitted on the full training set; calibrators/gate/threshold are reused.
    """

    def __init__(self, experts: dict, cols, gated=True, tuned_threshold=True, lam=1e-2):
        self.experts, self.cols, self.gated, self.tuned_threshold, self.lam = experts, cols, gated, tuned_threshold, lam

    def fit(self, X, y):
        y = np.asarray(y)
        P_oof = oof_predictions(self.experts, self.cols, X, pd.Series(y, index=X.index))
        self.cals = [PlattCalibrator().fit(P_oof[:, j], y) for j in range(P_oof.shape[1])]
        Pc = np.column_stack([c.transform(P_oof[:, j]) for j, c in enumerate(self.cals)])
        Z = gate_features(X)
        if self.gated:
            self.gate = SoftmaxGate(self.lam).fit(Z, Pc, y)
            q = self.gate.predict(Z, Pc)
        else:
            self.w = fit_global_weights(Pc, y)
            q = Pc @ self.w
        self.oof_score = q
        self.threshold = best_f1_threshold(y, q) if self.tuned_threshold else 0.5
        self.fitted = [pipe(m, self.cols).fit(X, y) for m in self.experts.values()]
        return self

    def expert_probs(self, X):
        return np.column_stack([c.transform(f.predict_proba(X)[:, 1]) for c, f in zip(self.cals, self.fitted)])

    def predict_proba(self, X):
        Pc = self.expert_probs(X)
        return self.gate.predict(gate_features(X), Pc) if self.gated else Pc @ self.w

    def gate_weights(self, X):
        return self.gate.weights(gate_features(X))


# ----------------------------------------------------------------------------- statistics
def bootstrap_ci(y, p, thr, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    keys = ["F1", "Recall", "Precision", "MCC", "PR_AUC", "ROC_AUC"]
    S = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        m = metrics(y[i], p[i], thr)
        for k in keys:
            S[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in S.items()}


def mcnemar_exact(y, yhat_a, yhat_b):
    a_right, b_right = yhat_a == y, yhat_b == y
    b01, b10 = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {"a_only_correct": b01, "b_only_correct": b10, "p_value": float(p)}


# ----------------------------------------------------------------------------- experiment runners
def cv_eval(make_model, cols, X, y, n_splits=5, cost_thr=False, groups=None):
    """Return per-fold metrics. make_model(cols) -> estimator with fit/predict_proba.
    If cost_thr, an inner 5-fold OOF picks the cost threshold inside each outer training fold."""
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y, groups)
    rows = []
    for tr, te in splitter:
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        m = make_model(cols).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1] if not isinstance(m, BCSAE) else m.predict_proba(Xte)
        thr = m.threshold if isinstance(m, BCSAE) else 0.5
        rows.append(metrics(yte.to_numpy(), p, thr))
    return pd.DataFrame(rows)


def summarise_cv(df: pd.DataFrame, keys=("F1", "BalancedAcc", "MCC", "ROC_AUC", "PR_AUC", "Recall", "Precision")):
    return {k: f"{df[k].mean():.4f} ± {df[k].std(ddof=1):.4f}" for k in keys}


def suite_b(X, y, cols, pos_weight, fast):
    """Imbalance handling, all resampling inside training folds only."""
    xgb_plain = XGBClassifier(n_estimators=150 if fast else 400, learning_rate=0.05, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0)
    xgb_w = clone(xgb_plain).set_params(scale_pos_weight=pos_weight)
    cat_idx = [cols.index(c) for c in cols if c in CAT_RAW]
    to_np = lambda: ("pre", preproc(cols))

    def imb(sampler, clf):
        return ImbPipeline([("smp", sampler), ("pre", preproc(cols)), ("clf", clone(clf))])

    def smotenc(clf):
        # SMOTENC on raw columns (categoricals kept as categories), then one-hot encode.
        from sklearn.preprocessing import FunctionTransformer
        return ImbPipeline([("sel", FunctionTransformer(lambda d: d[cols])),
                            ("smp", SMOTENC(categorical_features=cat_idx, random_state=SEED)),
                            ("pre", preproc(cols)), ("clf", clone(clf))])

    configs = {
        "None (imbalanced training)": lambda c: Pipeline([to_np(), ("clf", clone(xgb_plain))]),
        "Class weighting (scale_pos_weight)": lambda c: Pipeline([to_np(), ("clf", clone(xgb_w))]),
        "Random undersampling": lambda c: imb(RandomUnderSampler(random_state=SEED), xgb_plain),
        "Random oversampling": lambda c: imb(RandomOverSampler(random_state=SEED), xgb_plain),
        "SMOTENC": lambda c: smotenc(xgb_plain),
    }
    out = {}
    for name, mk in configs.items():
        out[name] = summarise_cv(cv_eval(mk, cols, X, y))
    # Threshold optimisation: no resampling, F1-optimal threshold from inner OOF, per outer fold
    rows = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        oof = oof_predictions({"x": xgb_plain}, cols, Xtr, ytr)[:, 0]
        t = best_f1_threshold(ytr.to_numpy(), oof)
        p = pipe(xgb_plain, cols).fit(Xtr, ytr).predict_proba(X.iloc[te])[:, 1]
        rows.append(metrics(y.iloc[te].to_numpy(), p, t))
    out["Validation threshold optimisation (F1)"] = summarise_cv(pd.DataFrame(rows))
    return out


# ----------------------------------------------------------------------------- figures
def shap_analysis(model_pipe, X_te, outdir, tag):
    """Mean |SHAP| per one-hot feature for a fitted XGBoost pipeline; saved as CSV."""
    import shap
    pre, clf = model_pipe.named_steps["pre"], model_pipe.named_steps["clf"]
    Xt = pre.transform(X_te)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    imp.to_csv(f"{outdir}/shap_mean_abs_{tag}.csv", header=["mean_abs_shap"])
    return imp


def paper_figures(X, y, shap_E1, shap_E2, figdir):
    """Figures 1-5 of the paper, sized for a 12.2 cm (4.8 in) LNCS text width, 600 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "axes.linewidth": 0.6, "mathtext.fontset": "stix"})
    W = 4.8

    # Fig. 1 - workflow
    fig, ax = plt.subplots(figsize=(W, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 110); ax.axis("off")

    def box(x, y_, w, h, txt, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y_), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec="black", lw=0.7))
        ax.text(x + w / 2, y_ + h / 2, txt, ha="center", va="center", fontsize=6.3)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", mutation_scale=7))

    n, pos = len(y), y.mean()
    box(25, 100, 50, 7, f"Raw sessions (UCI, N = {n:,}; {pos:.2%} purchases)", fc="#ececec"); arr(50, 100, 50, 96)
    box(25, 88, 50, 7, "Data audit: types, duplicates, months"); arr(50, 88, 50, 84)
    box(25, 76, 50, 7, "Stratified 80/20 split (seed 42)"); arr(40, 76, 30, 72); arr(60, 76, 80, 72)
    ax.add_patch(FancyBboxPatch((2, 5), 60, 65, boxstyle="round,pad=0.4,rounding_size=2", fc="none", ec="#555555", lw=0.7, ls="--"))
    ax.text(4, 67.5, "Training set: every fitted step uses training folds only", fontsize=5.8, style="italic", va="center")
    box(6, 56, 52, 7, "Preprocessing: scaling, one-hot encoding, resampling"); arr(32, 56, 32, 52)
    box(6, 44, 15, 7, "Logistic\nregression"); box(24.5, 44, 15, 7, "Random\nforest"); box(43, 44, 15, 7, "XGBoost")
    for x in (13.5, 32, 50.5):
        arr(x, 44, x, 40)
    box(6, 32, 52, 7, "5-fold out-of-fold scores, Platt calibration $P_i(x)$"); arr(32, 32, 32, 28)
    box(6, 20, 52, 7, "Softmax gate $w(x)$ on visitor type, depth, $A_{risk}$"); arr(32, 20, 32, 16)
    box(6, 8, 52, 7, r"F1-optimal threshold $\hat{\tau}$ from out-of-fold scores")
    box(67, 56, 30, 7, "Holdout set (20%)", fc="#ececec"); arr(82, 56, 82, 40)
    box(67, 24, 30, 15, "Evaluation once per model:\nwith and without PageValues;\nPR-AUC, MCC, F1,\nbootstrap CIs, McNemar")
    arr(58, 11.5, 82, 23)
    fig.savefig(f"{figdir}/fig1_workflow.png", dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

    # Fig. 2 - class-conditioned distributions
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    for a, col, lab in zip(ax, ["PageValues", "ProductRelated_Duration"], ["PageValues", "ProductRelated_Duration (s)"]):
        bp = a.boxplot([X.loc[y == 0, col], X.loc[y == 1, col]], tick_labels=["No purchase", "Purchase"], showfliers=False,
                       patch_artist=True, widths=0.5, medianprops=dict(color="black", lw=1.2), boxprops=dict(lw=0.6),
                       whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        for p, c in zip(bp["boxes"], ["#d9d9d9", "#6f6f6f"]):
            p.set_facecolor(c)
        a.set_yscale("symlog", linthresh=1); a.set_ylabel(lab); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig2_distributions.png", dpi=600); plt.close(fig)

    # Fig. 3 - correlation, density, conversion
    fig = plt.figure(figsize=(W, 5.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    a0 = fig.add_subplot(gs[0, :]); corr = X[NUM_RAW].corr()
    short = {"Administrative": "Admin", "Administrative_Duration": "Admin_Dur", "Informational": "Info",
             "Informational_Duration": "Info_Dur", "ProductRelated": "Prod", "ProductRelated_Duration": "Prod_Dur",
             "BounceRates": "Bounce", "ExitRates": "Exit", "PageValues": "PageVal", "SpecialDay": "SpecialDay"}
    im = a0.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); lbl = [short[c] for c in NUM_RAW]
    a0.set_xticks(range(10)); a0.set_xticklabels(lbl, rotation=45, ha="right"); a0.set_yticks(range(10)); a0.set_yticklabels(lbl)
    for i in range(10):
        for j in range(10):
            v = corr.iloc[i, j]
            a0.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.2, color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=a0, fraction=0.035, pad=0.02); a0.set_title("(a) Pearson correlation")
    a1 = fig.add_subplot(gs[1, 0])
    hb = a1.hexbin(X.BounceRates, X.ExitRates, gridsize=30, bins="log", cmap="Greys", mincnt=1)
    a1.set_xlabel("BounceRates"); a1.set_ylabel("ExitRates"); a1.set_title("(b) Session density (log count)")
    fig.colorbar(hb, ax=a1, fraction=0.05, pad=0.02)
    a2 = fig.add_subplot(gs[1, 1])
    hc = a2.hexbin(X.BounceRates, X.ExitRates, C=y.to_numpy(), reduce_C_function=np.mean, gridsize=30, mincnt=5, cmap="viridis")
    a2.set_xlabel("BounceRates"); a2.set_title("(c) Conversion rate per cell"); fig.colorbar(hc, ax=a2, fraction=0.05, pad=0.02)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig3_bounce_exit.png", dpi=600); plt.close(fig)

    # Fig. 4 - conversion by visitor type and month
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"width_ratios": [1, 2.2]})
    vt = y.groupby(X.VisitorType).agg(["mean", "size"]).reindex(["New_Visitor", "Returning_Visitor", "Other"])
    ax[0].bar(["New", "Returning", "Other"], vt["mean"] * 100, color="#6f6f6f", width=0.6)
    for i, (m, k) in enumerate(zip(vt["mean"], vt["size"])):
        ax[0].text(i, m * 100 + 0.6, f"{m:.1%}\nn={k:,}", ha="center", va="bottom", fontsize=5.5)
    ax[0].set_ylabel("Conversion rate (%)"); ax[0].set_ylim(0, 32); ax[0].set_title("(a) Visitor type")
    months = [m for m in MONTH_ORDER if m in set(X.Month)]
    mt = y.groupby(X.Month).agg(["mean", "size"]).reindex(months)
    ax[1].bar(range(len(months)), mt["mean"] * 100, color="#6f6f6f", width=0.65)
    ax[1].set_xticks(range(len(months))); ax[1].set_xticklabels([m[:3] for m in months])
    for i, (m, k) in enumerate(zip(mt["mean"], mt["size"])):
        ax[1].text(i, m * 100 + 0.6, f"{k:,}", ha="center", va="bottom", fontsize=4.8)
    ax[1].set_ylim(0, 32); ax[1].set_title("(b) Month (labels: sessions)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig4_cohort_month.png", dpi=600); plt.close(fig)

    # Fig. 5 - SHAP top-10 with and without PageValues
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for a, s_, t in zip(ax, [shap_E1, shap_E2], ["(a) All features", "(b) Without PageValues"]):
        s_ = s_.iloc[:10][::-1]
        a.barh(range(len(s_)), s_.values, height=0.65,
               color=["#2b2b2b" if "PageValues" in i else "#8c8c8c" for i in s_.index])
        a.set_yticks(range(len(s_)))
        a.set_yticklabels([i.replace("Month_", "Month=").replace("TrafficType_", "TrafficType=") for i in s_.index])
        a.set_xlabel("Mean |SHAP| (log-odds)"); a.set_title(t); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig5_shap.png", dpi=600); plt.close(fig)


def paired_bootstrap(y, pa, ta, pb, tb, n=2000, seed=SEED):
    """Paired bootstrap of model A minus model B: F1 and MCC at each model's threshold, and PR-AUC."""
    rng = np.random.default_rng(seed)
    df1, dm, dp = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        ya, yb_ = (pa[i] >= ta).astype(int), (pb[i] >= tb).astype(int)
        df1.append(f1_score(y[i], ya) - f1_score(y[i], yb_))
        dm.append(matthews_corrcoef(y[i], ya) - matthews_corrcoef(y[i], yb_))
        dp.append(average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"f1_diff_mean": float(np.mean(df1)), "f1_diff_ci95": ci(df1), "mcc_diff_mean": float(np.mean(dm)), "mcc_diff_ci95": ci(dm),
            "prauc_diff_mean": float(np.mean(dp)), "prauc_diff_ci95": ci(dp)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/online_shoppers_intention.csv",
                    help="UCI CSV; downloaded automatically if the file does not exist")
    ap.add_argument("--out", default="results_models")
    ap.add_argument("--fast", action="store_true", help="smaller ensembles / fewer bootstraps for a smoke test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    R: dict = {"versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "scikit-learn": sklearn.__version__, "xgboost": __import__("xgboost").__version__,
                            "imbalanced-learn": __import__("imblearn").__version__,
                            "shap": __import__("shap").__version__},
               "seed": SEED, "threshold_rule": "F1-optimal on out-of-fold training predictions"}

    if not os.path.exists(a.data):
        import urllib.request
        os.makedirs(os.path.dirname(a.data) or ".", exist_ok=True)
        print(f"{a.data} not found; downloading from UCI ...")
        urllib.request.urlretrieve(UCI_URL, a.data)
    X0, y = load(a.data)
    R["audit"] = audit(X0, y)
    R["eda"] = {
        "median_by_class": X0.groupby(y)[["PageValues", "ProductRelated_Duration"]].median().rename(index={0: "no_purchase", 1: "purchase"}).to_dict(),
        "corr_bounce_exit": float(X0["BounceRates"].corr(X0["ExitRates"])),
        "conversion_by_visitor_type": y.groupby(X0["VisitorType"]).mean().round(4).to_dict(),
        "conversion_by_month": y.groupby(X0["Month"]).mean().round(4).to_dict(),
        "sessions_by_month": X0["Month"].value_counts().to_dict(),
    }
    print(json.dumps(R["audit"], indent=1))
    X = engineer(X0)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    R["split"] = {"train": len(Xtr), "test": len(Xte), "test_pos": int(yte.sum()), "test_neg": int((1 - yte).sum()),
                  "majority_baseline_test_accuracy": float(1 - yte.mean())}
    pw = float((1 - ytr).sum() / ytr.sum())
    models = base_models(pw, a.fast)
    FS = feature_sets()
    E1, E2, E7, E8 = (FS[k] for k in ["E1 All 17 original predictors", "E2 Without PageValues",
                                      "E7 Original + 8 engineered features", "E8 E2 + engineered (no PageValues)"])
    yte_np = yte.to_numpy()

    # ---------------- Table 2: holdout
    T2, probs, thr = {}, {}, {}
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    probs["Majority-class baseline"], thr["Majority-class baseline"] = dummy.predict_proba(Xte)[:, 1], 0.5
    for name, m in models.items():
        probs[name], thr[name] = pipe(m, E1).fit(Xtr, ytr).predict_proba(Xte)[:, 1], 0.5

    experts = {k: models[k] for k in EXPERTS}
    P_oof = oof_predictions(experts, E1, Xtr, ytr)
    P_te = np.column_stack([probs[k] for k in EXPERTS])
    probs["Soft voting (equal weights)"], thr["Soft voting (equal weights)"] = P_te.mean(1), 0.5
    w_glob = fit_global_weights(P_oof, ytr.to_numpy())
    probs["Soft voting (OOF-fitted global weights)"] = P_te @ w_glob
    thr["Soft voting (OOF-fitted global weights)"] = 0.5
    R["global_weights"] = dict(zip(EXPERTS, map(float, w_glob)))

    variants = {
        "BCSAE w/o gate (calibrated global weights + tuned threshold)": dict(gated=False, tuned_threshold=True),
        "BCSAE w/o tuned threshold (gate, τ=0.5)": dict(gated=True, tuned_threshold=False),
        "BCSAE (proposed)": dict(gated=True, tuned_threshold=True),
    }
    bc = {}
    for name, kw in variants.items():
        bc[name] = BCSAE(experts, E1, **kw).fit(Xtr, ytr)
        probs[name], thr[name] = bc[name].predict_proba(Xte), bc[name].threshold
    for name in probs:
        T2[name] = metrics(yte_np, probs[name], thr[name])
    # each single expert at the F1-optimal threshold chosen on its own OOF scores
    for j, k in enumerate(EXPERTS):
        t = best_f1_threshold(ytr.to_numpy(), P_oof[:, j])
        T2[f"{k} + OOF F1 threshold"] = metrics(yte_np, probs[k], t)
    R["table2_holdout"] = T2
    R["bcsae_threshold"] = bc["BCSAE (proposed)"].threshold

    gw = bc["BCSAE (proposed)"].gate_weights(Xte)
    seg = np.where(Xte["VisitorType"] == "New_Visitor", "New", np.where(Xte["VisitorType"] == "Returning_Visitor", "Returning", "Other"))
    depth = pd.qcut(Xte["N_total"], 3, labels=["shallow", "medium", "deep"], duplicates="drop").astype(str)
    gdf = pd.DataFrame(gw, columns=["w_LR", "w_RF", "w_XGB"]).assign(segment=seg, depth=depth.to_numpy())
    R["gate_weights_by_segment"] = gdf.groupby(["segment", "depth"]).mean().round(3).reset_index().to_dict("records")

    # ---------------- statistics on holdout
    key = ["Logistic Regression (balanced)", "Decision Tree (max_depth=8, balanced)", "Random Forest (200 trees, balanced)",
           "XGBoost (scale_pos_weight)", "Soft voting (OOF-fitted global weights)", "BCSAE (proposed)"]
    nb = 200 if a.fast else 1000
    R["bootstrap_ci_95"] = {k: bootstrap_ci(yte_np, probs[k], thr[k], n=nb) for k in key}
    yb = (probs["BCSAE (proposed)"] >= thr["BCSAE (proposed)"]).astype(int)
    R["mcnemar_vs_bcsae"] = {k: mcnemar_exact(yte_np, yb, (probs[k] >= thr[k]).astype(int)) for k in key if k != "BCSAE (proposed)"}
    t_xgb = best_f1_threshold(ytr.to_numpy(), P_oof[:, EXPERTS.index("XGBoost (scale_pos_weight)")])
    nb2 = 400 if a.fast else 2000
    R["paired_bootstrap"] = {
        "BCSAE minus XGBoost + OOF F1 threshold": paired_bootstrap(
            yte_np, probs["BCSAE (proposed)"], thr["BCSAE (proposed)"], probs["XGBoost (scale_pos_weight)"], t_xgb, n=nb2),
        "BCSAE minus BCSAE without gate": paired_bootstrap(
            yte_np, probs["BCSAE (proposed)"], thr["BCSAE (proposed)"],
            probs["BCSAE w/o gate (calibrated global weights + tuned threshold)"],
            thr["BCSAE w/o gate (calibrated global weights + tuned threshold)"], n=nb2),
    }

    # ---------------- Leakage-controlled headline: everything again without PageValues
    T_noPV = {}
    for name, m in models.items():
        p = pipe(m, E2).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        T_noPV[name] = metrics(yte_np, p, 0.5)
    for cols, tag in [(E2, "BCSAE without PageValues"), (E8, "BCSAE without PageValues + engineered features")]:
        mdl = BCSAE(experts, cols).fit(Xtr, ytr)
        T_noPV[tag] = metrics(yte_np, mdl.predict_proba(Xte), mdl.threshold)
    R["table_noPageValues_holdout"] = T_noPV

    # ---------------- Suite A: feature ablations with XGBoost (CV on training set + holdout)
    xgb = models["XGBoost (scale_pos_weight)"]
    TA = {}
    for name, cols in FS.items():
        cv = cv_eval(lambda c: pipe(xgb, c), cols, Xtr, ytr)
        ho = metrics(yte_np, pipe(xgb, cols).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        TA[name] = {"cv": summarise_cv(cv), "holdout": {k: round(ho[k], 4) for k in ["F1", "BalancedAcc", "MCC", "ROC_AUC", "PR_AUC"]}}
        print("Suite A", name, TA[name]["cv"]["F1"])
    R["suiteA_xgb"] = TA

    # ---------------- 5-fold CV of all models (training set), BCSAE with nested OOF inside each fold
    TCV = {}
    for name, m in models.items():
        TCV[name] = summarise_cv(cv_eval(lambda c, m=m: pipe(m, c), E1, Xtr, ytr))
    TCV["BCSAE (proposed, nested)"] = summarise_cv(cv_eval(lambda c: BCSAE(experts, c), E1, Xtr, ytr))
    R["cv_all_models"] = TCV

    # ---------------- Suite B
    R["suiteB_imbalance_xgb"] = suite_b(Xtr, ytr, E1, pw, a.fast)

    # ---------------- Suite C: duplicate sensitivity (full / dedup / group-aware), XGB 5-fold CV on all data
    full = X0.assign(Revenue=y.values)
    keep = ~full.duplicated()
    groups = pd.util.hash_pandas_object(X0[NUM_RAW + CAT_RAW], index=False).to_numpy()
    R["suiteC_duplicates_xgb"] = {
        f"Full dataset (N={len(X)})": summarise_cv(cv_eval(lambda c: pipe(xgb, c), E1, X, y)),
        f"Exact duplicates removed (N={int(keep.sum())})": summarise_cv(
            cv_eval(lambda c: pipe(xgb, c), E1, X[keep.values], y[keep.values])),
        "Group-aware split (identical predictor rows kept in one fold)": summarise_cv(
            cv_eval(lambda c: pipe(xgb, c), E1, X, y, groups=groups)),
    }

    # ---------------- SHAP + figures
    s1 = shap_analysis(pipe(xgb, E1).fit(Xtr, ytr), Xte, a.out, "E1")
    s2 = shap_analysis(pipe(xgb, E2).fit(Xtr, ytr), Xte, a.out, "E2")
    R["shap_top10_with_PV"] = s1.head(10).round(4).to_dict()
    R["shap_top10_without_PV"] = s2.head(10).round(4).to_dict()
    figdir = f"{a.out}/figures"
    os.makedirs(figdir, exist_ok=True)
    paper_figures(X0, y, s1, s2, figdir)

    R["runtime_sec"] = round(time.time() - t0, 1)
    with open(f"{a.out}/results.json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    write_markdown(R, f"{a.out}/results_tables.md")
    print(f"done in {R['runtime_sec']} s -> {a.out}/results_tables.md")


def write_markdown(R, path):
    L = ["# BCSAE results", "", "## Data audit", "```", json.dumps(R["audit"], indent=1), "```", "",
         "## EDA numbers for Section 5.1", "```", json.dumps(R["eda"], indent=1, default=float), "```", "",
         f"Split: {R['split']}", "", "## Table 4 — holdout performance, all features (N_test = %d)" % R["split"]["test"], "",
         "| Model | Thr | F1 | Prec | Rec | Spec | Acc | BalAcc | MCC | ROC-AUC | PR-AUC | Brier | TP | TN | FP | FN |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in R["table2_holdout"].items():
        L.append(f"| {k} | {m['Threshold']:.2f} | {m['F1']:.4f} | {m['Precision']:.4f} | {m['Recall']:.4f} | {m['Specificity']:.4f} | "
                 f"{m['Accuracy']:.4f} | {m['BalancedAcc']:.4f} | {m['MCC']:.4f} | {m['ROC_AUC']:.4f} | {m['PR_AUC']:.4f} | "
                 f"{m['Brier']:.4f} | {m['TP']} | {m['TN']} | {m['FP']} | {m['FN']} |")
    L += ["", "## Table 6 — holdout without PageValues", "", "| Model | Thr | F1 | Rec | Prec | MCC | ROC-AUC | PR-AUC |", "|---|---|---|---|---|---|---|---|"]
    for k, m in R["table_noPageValues_holdout"].items():
        L.append(f"| {k} | {m['Threshold']:.2f} | {m['F1']:.4f} | {m['Recall']:.4f} | {m['Precision']:.4f} | {m['MCC']:.4f} | {m['ROC_AUC']:.4f} | {m['PR_AUC']:.4f} |")
    def cvtable(title, d):
        ks = ["F1", "BalancedAcc", "MCC", "ROC_AUC", "PR_AUC"]
        out = ["", f"## {title}", "", "| Setting | " + " | ".join(ks) + " |", "|---" * (len(ks) + 1) + "|"]
        for k, v in d.items():
            v = v["cv"] if "cv" in v else v
            out.append(f"| {k} | " + " | ".join(v[x] for x in ks) + " |")
        return out
    L += cvtable("Table 5 — feature ablation, Suite A (XGBoost, 5-fold CV on training set)", R["suiteA_xgb"])
    L += ["", "Table 5 holdout values:", "", "| Setting | F1 | BalAcc | MCC | ROC-AUC | PR-AUC |", "|---|---|---|---|---|---|"]
    for k, v in R["suiteA_xgb"].items():
        h = v["holdout"]; L.append(f"| {k} | {h['F1']} | {h['BalancedAcc']} | {h['MCC']} | {h['ROC_AUC']} | {h['PR_AUC']} |")
    L += cvtable("5-fold CV, all models (E1)", R["cv_all_models"])
    L += cvtable("Table 7 — imbalance handling, Suite B (XGBoost, fold-isolated)", R["suiteB_imbalance_xgb"])
    L += cvtable("Table 8 — duplicate sensitivity, Suite C (XGBoost, 5-fold CV)", R["suiteC_duplicates_xgb"])
    L += ["", "## Bootstrap 95% CIs (holdout)", "```", json.dumps(R["bootstrap_ci_95"], indent=1), "```",
          "", "## Paired bootstrap (2,000 resamples)", "```", json.dumps(R["paired_bootstrap"], indent=1), "```",
          "", "## Exact McNemar vs BCSAE", "```", json.dumps(R["mcnemar_vs_bcsae"], indent=1), "```",
          "", "## Gate weights by segment (holdout means)", "```", json.dumps(R["gate_weights_by_segment"], indent=1), "```",
          "", f"Global OOF weights: {R['global_weights']}", f"BCSAE threshold: {R['bcsae_threshold']}",
          "", "## SHAP top-10", "```", json.dumps({k: R.get(k) for k in ["shap_top10_with_PV", "shap_top10_without_PV"]}, indent=1), "```",
          "", f"Versions: {R['versions']}", f"Runtime: {R['runtime_sec']} s"]
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
