"""Credit risk model on fully synthetic data. No real customer data is used."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "income_k", "employment_years", "debt_to_income",
            "credit_utilisation", "missed_payments_12m", "existing_loans",
            "loan_amount_k", "loan_term_months", "savings_k"]
# Protected attribute kept OUT of features; used only for fairness slices.
PROTECTED = "group"

def make_synthetic(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = np.clip(rng.lognormal(3.9, 0.55, n), 12, 300)
    emp = np.clip(rng.gamma(2.2, 2.4, n), 0, 35)
    dti = np.clip(rng.beta(2.2, 4.5, n), 0.01, 0.95)
    util = np.clip(rng.beta(2.0, 3.2, n), 0, 1)
    missed = rng.poisson(0.7 + 2.2 * util, n)
    loans = rng.poisson(1.4, n)
    amount = np.clip(rng.lognormal(2.6, 0.8, n), 1, 120)
    term = rng.choice([12, 24, 36, 48, 60], n)
    savings = np.clip(rng.lognormal(2.2, 1.0, n) * income / 60, 0, 200)
    group = rng.choice(["A", "B"], n, p=[0.6, 0.4])
    # Known data-generating process: default risk rises with DTI, utilisation,
    # missed payments and loan burden; falls with income, tenure, savings.
    logit = (-2.6 + 2.4 * dti + 1.9 * util + 0.55 * missed + 0.22 * loans
             + 0.012 * amount - 0.010 * income - 0.05 * emp - 0.02 * savings
             + rng.normal(0, 0.45, n))
    # Small group offset in outcomes (not a feature) so fairness slices are meaningful.
    logit = logit + np.where(group == "B", 0.18, 0.0)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"age": age, "income_k": income, "employment_years": emp,
                         "debt_to_income": dti, "credit_utilisation": util,
                         "missed_payments_12m": missed, "existing_loans": loans,
                         "loan_amount_k": amount, "loan_term_months": term,
                         "savings_k": savings, "group": group, "default": y})

def ks_statistic(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))

def evaluate(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    auc = roc_auc_score(y, prob)
    return {"auc": float(auc), "gini": float(2 * auc - 1),
            "ks": ks_statistic(y, prob),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "brier": float(brier_score_loss(y, prob)),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "threshold": threshold, "n": int(len(y)),
            "default_rate": float(np.mean(y))}

def calibration_table(y, prob, bins=10):
    frac, mean_pred = calibration_curve(y, prob, n_bins=bins, strategy="quantile")
    return [{"mean_predicted": float(m), "observed_rate": float(f)}
            for m, f in zip(mean_pred, frac)]

def fairness_slices(df, y, prob, threshold=0.5):
    out = {}
    for g, idx in df.groupby(PROTECTED).groups.items():
        pos = df.index.get_indexer(idx)
        m = evaluate(np.asarray(y)[pos], np.asarray(prob)[pos], threshold)
        pred = (np.asarray(prob)[pos] >= threshold)
        m["approval_rate"] = float(np.mean(~pred))  # predicted non-default = approve
        out[str(g)] = m
    if len(out) == 2:
        a, b = out["A"]["approval_rate"], out["B"]["approval_rate"]
        out["approval_rate_ratio_B_over_A"] = float(b / a) if a else None
    return out

def train_and_evaluate(seed=42):
    df = make_synthetic(seed=seed)
    train, test = train_test_split(df, test_size=0.25, random_state=seed,
                                   stratify=df["default"])
    models = {
        "logistic_regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=1000))]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }
    results = {}
    for name, model in models.items():
        # Platt calibration on CV folds of the training set only.
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=5)
        calibrated.fit(train[FEATURES], train["default"])
        prob = calibrated.predict_proba(test[FEATURES])[:, 1]
        results[name] = {"metrics": evaluate(test["default"].values, prob),
                         "calibration": calibration_table(test["default"].values, prob),
                         "fairness": fairness_slices(test, test["default"].values, prob)}
    return results

if __name__ == "__main__":
    import json, pathlib
    res = train_and_evaluate()
    out = pathlib.Path(__file__).resolve().parents[1] / "outputs" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for name, r in res.items():
        m = r["metrics"]
        print(f"{name}: AUC={m['auc']:.4f} Gini={m['gini']:.4f} KS={m['ks']:.4f} "
              f"P={m['precision']:.4f} R={m['recall']:.4f} Brier={m['brier']:.4f}")
