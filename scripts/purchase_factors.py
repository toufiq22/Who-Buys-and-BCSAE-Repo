"""
Who buys online, and what influences them?
Analysis of the UCI Online Shoppers Purchasing Intention dataset (12,330 sessions).

Everything is computed from the CSV alone. The script answers two questions:
  RQ1  Who makes a purchase?   -> conversion by visitor type, month, special day, weekend,
                                  traffic source, browser, OS and region (with 95% CIs and tests)
  RQ2  What factors influence purchase? -> buyer vs non-buyer behaviour (Mann-Whitney, effect sizes),
                                  multivariable logistic regression (odds ratios) with and without PageValues,
                                  predictive importance (XGBoost, 5-fold CV, SHAP), and simple buyer profiles
                                  (depth-3 decision tree)

Usage:
    python purchase_factors.py                       # downloads the CSV if needed
    python purchase_factors.py --data path/to.csv --out results

Outputs: results/results.md (all tables), results/*.csv, results/results.json, results/figures/*.png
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
from scipy.stats import chi2_contingency, mannwhitneyu

warnings.filterwarnings("ignore")
SEED = 42
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NUM = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated",
       "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay"]
CAT = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]


# --------------------------------------------------------------------------- helpers
def load(path):
    df = pd.read_csv(path)
    df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE")
    df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
    return df


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def pool_small(s, min_n=100, label="Other (small)"):
    vc = s.value_counts()
    small = vc[vc < min_n].index
    return s.astype(str).where(~s.isin(small), label)


def conversion_table(df, col, order=None, min_n=None):
    s = df[col] if min_n is None else pool_small(df[col], min_n)
    g = df.groupby(s)["Revenue"].agg(["size", "sum"]).rename(columns={"size": "sessions", "sum": "buyers"})
    if order is not None:
        g = g.reindex([o for o in order if o in g.index] + [i for i in g.index if i not in order])
    g["conversion"] = g["buyers"] / g["sessions"]
    ci = [wilson(k, n) for k, n in zip(g["buyers"], g["sessions"])]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    t = pd.crosstab(s, df["Revenue"])
    chi, p, dof, _ = chi2_contingency(t)
    v = np.sqrt(chi / (len(df) * (min(t.shape) - 1)))
    return g, {"chi2": float(chi), "dof": int(dof), "p": float(p), "cramers_v": float(v)}


def add_features(df):
    df = df.copy()
    df["TotalPages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    df["SecPerProductPage"] = df["ProductRelated_Duration"] / df["ProductRelated"].replace(0, np.nan)
    df["SecPerProductPage"] = df["SecPerProductPage"].fillna(0)
    df["HasPageValue"] = (df["PageValues"] > 0).astype(int)
    return df


# --------------------------------------------------------------------------- RQ1
def rq1(df):
    out = {}
    specs = {
        "VisitorType": dict(order=["New_Visitor", "Returning_Visitor", "Other"]),
        "Month": dict(order=MONTHS),
        "Weekend": dict(order=[False, True]),
        "SpecialDay": dict(order=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        "TrafficType": dict(min_n=100),
        "Browser": dict(min_n=100),
        "OperatingSystems": dict(min_n=100),
        "Region": dict(),
    }
    for col, kw in specs.items():
        g, test = conversion_table(df, col, **kw)
        out[col] = {"table": g, "test": test}
    return out


# --------------------------------------------------------------------------- RQ2a behaviour
BEHAVIOUR = ["PageValues", "ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration", "SecPerProductPage",
             "Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "TotalPages"]


def behaviour(df):
    rows = []
    b, n = df[df.Revenue == 1], df[df.Revenue == 0]
    for c in BEHAVIOUR:
        u, p = mannwhitneyu(b[c], n[c], alternative="two-sided")
        auc = u / (len(b) * len(n))  # P(random buyer > random non-buyer), ties count half
        rows.append({"variable": c, "median_buyers": b[c].median(), "median_nonbuyers": n[c].median(),
                     "mean_buyers": b[c].mean(), "mean_nonbuyers": n[c].mean(),
                     "zero_share_buyers": (b[c] == 0).mean(), "zero_share_nonbuyers": (n[c] == 0).mean(),
                     "prob_superiority": auc, "p_value": p})
    t = pd.DataFrame(rows)
    t["effect_size_abs"] = (t["prob_superiority"] - 0.5).abs()
    return t.sort_values("effect_size_abs", ascending=False).drop(columns="effect_size_abs")


def binned_conversion(df):
    out = {}
    out["PageValues"] = df.groupby(np.where(df.PageValues > 0, "PageValues > 0", "PageValues = 0"))["Revenue"].agg(["size", "mean"])
    ex = pd.cut(df.ExitRates, [-0.001, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2], labels=["0-0.01", "0.01-0.02", "0.02-0.03", "0.03-0.05", "0.05-0.10", "0.10-0.20"])
    out["ExitRates"] = df.groupby(ex, observed=False)["Revenue"].agg(["size", "mean"])
    pr = pd.cut(df.ProductRelated, [-1, 5, 15, 30, 60, 1000], labels=["0-5", "6-15", "16-30", "31-60", ">60"])
    out["ProductRelated"] = df.groupby(pr, observed=False)["Revenue"].agg(["size", "mean"])
    return out


# --------------------------------------------------------------------------- RQ2b logistic regression
def design(df, with_pv):
    X = pd.DataFrame(index=df.index)
    cont = {"ExitRates": df.ExitRates,
            "log ProductRelated pages": np.log1p(df.ProductRelated),
            "log seconds per product page": np.log1p(df.SecPerProductPage),
            "log Administrative pages": np.log1p(df.Administrative),
            "log Informational pages": np.log1p(df.Informational)}
    if with_pv:
        cont = {"log PageValues": np.log1p(df.PageValues), **cont}
    for k, v in cont.items():
        X[k + " (per SD)"] = (v - v.mean()) / v.std()
    X["Near a special day (SpecialDay > 0)"] = (df.SpecialDay > 0).astype(float)
    X["Weekend"] = df.Weekend.astype(float)
    X["New visitor (vs returning)"] = (df.VisitorType == "New_Visitor").astype(float)
    X["Other visitor type (vs returning)"] = (df.VisitorType == "Other").astype(float)
    for m in [m for m in MONTHS if m in set(df.Month) and m != "May"]:
        X[f"Month: {m} (vs May)"] = (df.Month == m).astype(float)
    tt = pool_small(df.TrafficType, 300, "other")
    for t in sorted(set(tt) - {"2"}, key=lambda s: (s == "other", int(s) if s.isdigit() else 999)):
        X[f"Traffic type {t} (vs 2)"] = (tt == t).astype(float)
    return X


def logit(df, with_pv):
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score
    X = sm.add_constant(design(df, with_pv))
    m = sm.Logit(df.Revenue, X).fit(disp=0, maxiter=200)
    ci = m.conf_int()
    t = pd.DataFrame({"odds_ratio": np.exp(m.params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]), "p_value": m.pvalues}).drop(index="const")
    fit = {"n": int(m.nobs), "pseudo_r2_mcfadden": float(m.prsquared), "auc_in_sample": float(roc_auc_score(df.Revenue, m.predict(X))),
           "aic": float(m.aic)}
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xn = X.drop(columns="const")
    contcols = [c for c in Xn.columns if "per SD" in c]
    vif = {c: float(variance_inflation_factor(Xn.values, list(Xn.columns).index(c))) for c in contcols}
    return t, fit, vif


# --------------------------------------------------------------------------- RQ2c predictive importance
def predictive(df):
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier
    y = df.Revenue
    pw = float((1 - y).sum() / y.sum())
    context = ["Month", "VisitorType", "Weekend", "SpecialDay", "TrafficType", "Region", "Browser", "OperatingSystems"]
    behav = [c for c in NUM if c not in ("SpecialDay",)]
    sets = {"All 17 variables": NUM + CAT,
            "All except PageValues": [c for c in NUM + CAT if c != "PageValues"],
            "Browsing behaviour only (9 variables)": behav,
            "Browsing behaviour without PageValues (8)": [c for c in behav if c != "PageValues"],
            "PageValues only": ["PageValues"],
            "Visitor and context only (8 variables)": context}

    def pipe(cols):
        cat = [c for c in cols if c in CAT]
        num = [c for c in cols if c not in CAT]
        tr = [("num", "passthrough", num)] + ([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)] if cat else [])
        clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=pw, eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0)
        return Pipeline([("pre", ColumnTransformer(tr)), ("clf", clf)])

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = {}
    for name, cols in sets.items():
        r = cross_validate(pipe(cols), df[cols], y, cv=cv, scoring={"roc": "roc_auc", "pr": "average_precision"})
        res[name] = {"roc_auc_mean": float(r["test_roc"].mean()), "roc_auc_sd": float(r["test_roc"].std(ddof=1)),
                     "pr_auc_mean": float(r["test_pr"].mean()), "pr_auc_sd": float(r["test_pr"].std(ddof=1))}

    import shap
    shp = {}
    for tag, cols in [("with_PageValues", sets["All 17 variables"]), ("without_PageValues", sets["All except PageValues"])]:
        p = pipe(cols).fit(df[cols], y)
        Xt = p.named_steps["pre"].transform(df[cols])
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
        names = [n.split("__", 1)[1] for n in p.named_steps["pre"].get_feature_names_out()]
        sv = shap.TreeExplainer(p.named_steps["clf"]).shap_values(Xt)
        # aggregate one-hot columns back to their original variable: sum signed SHAP per session, then mean |.|
        base = [next((c for c in CAT if n.startswith(c + "_")), n) for n in names]
        per_var = pd.DataFrame(sv, columns=base).T.groupby(level=0).sum().T
        imp = per_var.abs().mean().sort_values(ascending=False)
        shp[tag] = imp
    return res, shp


# --------------------------------------------------------------------------- buyer profiles
def profiles(df, with_pv):
    from sklearn.tree import DecisionTreeClassifier
    cols = ["PageValues", "ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration", "Administrative",
            "Informational", "SpecialDay"] if with_pv else ["ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration",
                                                            "Administrative", "Informational", "SpecialDay"]
    X = df[cols].copy()
    X["Month_Nov"] = (df.Month == "Nov").astype(int)
    X["NewVisitor"] = (df.VisitorType == "New_Visitor").astype(int)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(X, df.Revenue)
    t = tree.tree_
    rows = []

    def walk(node, rule):
        if t.children_left[node] == -1:
            n = int(t.n_node_samples[node])
            conv = float(t.value[node][0][1] / t.value[node][0].sum())
            rows.append({"rule": " AND ".join(rule) if rule else "all", "sessions": n, "conversion": conv,
                         "buyers": int(round(conv * n))})
            return
        f, thr = X.columns[t.feature[node]], t.threshold[node]
        nice = {"Month_Nov": ("not November", "November"), "NewVisitor": ("returning/other visitor", "new visitor")}
        if f in nice:
            walk(t.children_left[node], rule + [nice[f][0]]); walk(t.children_right[node], rule + [nice[f][1]])
        else:
            walk(t.children_left[node], rule + [f"{f} ≤ {thr:.3g}"]); walk(t.children_right[node], rule + [f"{f} > {thr:.3g}"])

    walk(0, [])
    return pd.DataFrame(rows).sort_values("conversion", ascending=False)


# --------------------------------------------------------------------------- figures
def figures(df, R1, beh, bins, lr_A, lr_B, shp, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.linewidth": 0.6})
    W, BAR, HI = 4.8, "#7a7a7a", "#1f6f8b"
    overall = df.Revenue.mean() * 100

    def bars(ax, g, labels, title, rot=0):
        x = np.arange(len(g))
        ax.bar(x, g["conversion"] * 100, color=BAR, width=0.65)
        ax.errorbar(x, g["conversion"] * 100, yerr=[(g["conversion"] - g["ci_low"]) * 100, (g["ci_high"] - g["conversion"]) * 100],
                    fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
        ax.axhline(overall, color=HI, lw=0.7, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=rot); ax.set_title(title); ax.set_ylim(0, 40)
        ax.spines[["top", "right"]].set_visible(False)

    # Fig 1: who buys
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.9), gridspec_kw={"width_ratios": [1, 2.1]})
    g = R1["VisitorType"]["table"]; bars(ax[0, 0], g, ["New", "Returning", "Other"], "(a) Visitor type")
    g = R1["Month"]["table"]; bars(ax[0, 1], g, [m[:3] for m in g.index], "(b) Month")
    g = R1["Weekend"]["table"]; bars(ax[1, 0], g, ["Weekday", "Weekend"], "(c) Day of week")
    g = R1["SpecialDay"]["table"]; bars(ax[1, 1], g, [f"{v:g}" for v in g.index], "(d) Closeness to a special day (0 = not near)")
    for a in ax[:, 0]:
        a.set_ylabel("Conversion rate (%)")
    fig.tight_layout(); fig.savefig(f"{figdir}/fig1_who_buys.png", dpi=600); plt.close(fig)

    # Fig 2: traffic source
    fig, ax = plt.subplots(figsize=(W, 2.1))
    g = R1["TrafficType"]["table"].sort_values("conversion", ascending=False)
    bars(ax, g, [str(i) for i in g.index], "Conversion rate by traffic type (types with < 100 sessions pooled)")
    ax.set_ylabel("Conversion rate (%)"); ax.set_ylim(0, 45)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig2_traffic.png", dpi=600); plt.close(fig)

    # Fig 3: behaviour -> conversion
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.2), gridspec_kw={"width_ratios": [0.8, 1.6, 1.3]})
    for a, key, title, rot in [(ax[0], "PageValues", "(a) PageValues", 0), (ax[1], "ExitRates", "(b) ExitRates", 45), (ax[2], "ProductRelated", "(c) Product pages viewed", 0)]:
        b = bins[key]
        a.bar(range(len(b)), b["mean"] * 100, color=BAR, width=0.65)
        a.set_xticks(range(len(b))); a.set_xticklabels([str(i).replace("PageValues ", "") for i in b.index], rotation=rot, ha="right" if rot else "center")
        for i, (m, n) in enumerate(zip(b["mean"], b["size"])):
            a.text(i, m * 100 + 1, f"n={n:,}", ha="center", fontsize=4.5)
        a.axhline(overall, color=HI, lw=0.7, ls="--"); a.set_title(title); a.set_ylim(0, 62)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Conversion rate (%)")
    fig.tight_layout(); fig.savefig(f"{figdir}/fig3_behaviour.png", dpi=600); plt.close(fig)

    # Fig 4: odds ratios from both models (month and traffic dummies omitted for readability)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    keep = [i for i in lr_A.index if not i.startswith(("Month", "Traffic"))]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    yy = np.arange(len(keep))[::-1]
    for t, off, mk, fc, lab in [(lr_A, 0.17, "o", "black", "With PageValues"), (lr_B, -0.17, "s", "white", "Without PageValues")]:
        for k, y0 in zip(keep, yy):
            if k not in t.index:
                continue
            r = t.loc[k]
            ax.errorbar(r["odds_ratio"], y0 + off, xerr=[[r["odds_ratio"] - r["ci_low"]], [r["ci_high"] - r["odds_ratio"]]],
                        fmt=mk, mfc=fc, mec="black", color="black", ms=3, elinewidth=0.7, capsize=1.5,
                        label=lab if k == keep[1] else None)
    ax.axvline(1, color=HI, lw=0.7, ls="--"); ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(yy); ax.set_yticklabels(keep); ax.set_xlabel("Odds ratio (95% CI, log scale)")
    ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig4_odds_ratios.png", dpi=600); plt.close(fig)

    # Fig 5: SHAP importance with / without PageValues
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    for a, tag, title in zip(ax, ["with_PageValues", "without_PageValues"], ["(a) All variables", "(b) Without PageValues"]):
        s = shp[tag].iloc[:10][::-1]
        a.barh(range(len(s)), s.values, color=[HI if i == "PageValues" else BAR for i in s.index], height=0.65)
        a.set_yticks(range(len(s))); a.set_yticklabels(s.index); a.set_xlabel("Mean |SHAP| (log-odds)")
        a.set_title(title); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig5_importance.png", dpi=600); plt.close(fig)


# --------------------------------------------------------------------------- report
def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmt.get(c)
            cells.append(f.format(v) if f and isinstance(v, (int, float, np.integer, np.floating)) else str(v))
        out.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/online_shoppers_intention.csv")
    ap.add_argument("--out", default="results_factors")
    a = ap.parse_args()
    t0 = time.time()
    if not os.path.exists(a.data):
        import urllib.request
        os.makedirs(os.path.dirname(a.data) or ".", exist_ok=True)
        urllib.request.urlretrieve(UCI_URL, a.data)
    figdir = f"{a.out}/figures"
    os.makedirs(figdir, exist_ok=True)
    df = add_features(load(a.data))

    audit = {"sessions": len(df), "buyers": int(df.Revenue.sum()), "conversion": float(df.Revenue.mean()),
             "missing_cells": int(df.isna().sum().sum()), "exact_duplicate_rows": int(df.duplicated().sum()),
             "months_present": [m for m in MONTHS if m in set(df.Month)],
             "sessions_by_month": df.Month.value_counts().reindex([m for m in MONTHS if m in set(df.Month)]).to_dict()}

    R1 = rq1(df)
    beh = behaviour(df)
    bins = binned_conversion(df)
    lr_A, fit_A, vif_A = logit(df, True)
    lr_B, fit_B, vif_B = logit(df, False)
    pred, shp = predictive(df)
    prof_A, prof_B = profiles(df, True), profiles(df, False)
    figures(df, R1, beh, bins, lr_A, lr_B, shp, figdir)

    # save CSVs
    for col, r in R1.items():
        r["table"].to_csv(f"{a.out}/conversion_by_{col}.csv")
    beh.to_csv(f"{a.out}/behaviour_buyers_vs_nonbuyers.csv", index=False)
    lr_A.to_csv(f"{a.out}/logit_with_PageValues.csv"); lr_B.to_csv(f"{a.out}/logit_without_PageValues.csv")
    prof_A.to_csv(f"{a.out}/profiles_with_PageValues.csv", index=False); prof_B.to_csv(f"{a.out}/profiles_without_PageValues.csv", index=False)
    pd.DataFrame(pred).T.to_csv(f"{a.out}/predictive_cv.csv")
    for k, v in shp.items():
        v.to_csv(f"{a.out}/shap_importance_{k}.csv", header=["mean_abs_shap"])

    import sklearn, xgboost, shap as shap_mod, statsmodels, scipy
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "statsmodels": statsmodels.__version__, "shap": shap_mod.__version__}
    J = {"audit": audit, "rq1_tests": {k: v["test"] for k, v in R1.items()}, "logit_fit_with_PV": fit_A, "logit_fit_without_PV": fit_B,
         "vif_with_PV": vif_A, "vif_without_PV": vif_B, "predictive_cv": pred,
         "shap_with_PV": shp["with_PageValues"].round(4).to_dict(), "shap_without_PV": shp["without_PageValues"].round(4).to_dict(),
         "versions": versions, "runtime_sec": round(time.time() - t0, 1)}
    json.dump(J, open(f"{a.out}/results.json", "w"), indent=1, default=float)

    pct = "{:.1%}"
    L = ["# Who buys online, and what influences them? Results", "", "## Data", "```", json.dumps(audit, indent=1), "```", "",
         "## RQ1: Conversion by visitor and context (Wilson 95% CIs; chi-square test of independence)"]
    for col, r in R1.items():
        tt = r["test"]
        L += ["", f"### {col}  (chi2 = {tt['chi2']:.1f}, df = {tt['dof']}, p = {tt['p']:.2e}, Cramér's V = {tt['cramers_v']:.3f})", "",
              md_table(r["table"], {"conversion": pct, "ci_low": pct, "ci_high": pct})]
    L += ["", "## RQ2a: Browsing behaviour, buyers vs non-buyers (Mann-Whitney U; prob_superiority = P(buyer value > non-buyer value))", "",
          md_table(beh.set_index("variable"), {c: "{:.3f}" for c in beh.columns if c != "variable"}), "",
          "### Conversion by behaviour band"]
    for k, b in bins.items():
        L += ["", f"#### {k}", "", md_table(b.rename(columns={"size": "sessions", "mean": "conversion"}), {"conversion": pct})]
    for tag, t, fit, vif in [("with PageValues", lr_A, fit_A, vif_A), ("without PageValues", lr_B, fit_B, vif_B)]:
        L += ["", f"## RQ2b: Logistic regression {tag}", "", f"Fit: {json.dumps(fit)}", "", f"VIF (continuous): {json.dumps({k: round(v, 2) for k, v in vif.items()})}", "",
              md_table(t, {"odds_ratio": "{:.3f}", "ci_low": "{:.3f}", "ci_high": "{:.3f}", "p_value": "{:.2e}"})]
    L += ["", "## RQ2c: Predictive power of variable groups (XGBoost, 5-fold stratified CV)", "",
          md_table(pd.DataFrame(pred).T, {c: "{:.3f}" for c in ["roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd"]}), "",
          "### SHAP importance (mean |SHAP|, one-hot columns summed per variable)", "",
          md_table(pd.DataFrame({"with PageValues": shp["with_PageValues"], "without PageValues": shp["without_PageValues"]}).sort_values("with PageValues", ascending=False),
                   {"with PageValues": "{:.3f}", "without PageValues": "{:.3f}"}),
          "", "## Buyer profiles (depth-3 decision tree, leaves with >= 200 sessions)", "", "### With PageValues", "",
          md_table(prof_A.set_index("rule"), {"conversion": pct}), "", "### Without PageValues", "", md_table(prof_B.set_index("rule"), {"conversion": pct}),
          "", f"Versions: {versions}", f"Runtime: {J['runtime_sec']} s"]
    open(f"{a.out}/results.md", "w").write("\n".join(L))
    print(f"done in {J['runtime_sec']} s -> {a.out}/results.md")


if __name__ == "__main__":
    main()
