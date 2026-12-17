import argparse
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from insurance_api.features import FEATURES, TARGET, build_preprocessor, clean, source_column
from insurance_api.train import SEED

TOP_K = 3


def grouped_shap(model, pre, X_raw: pd.DataFrame) -> np.ndarray:
    """SHAP values per business feature (one-hot columns summed), shape (n_customers, n_features)."""
    columns = list(pre.get_feature_names_out())
    contribs = model.get_booster().predict(xgb.DMatrix(pre.transform(clean(X_raw))), pred_contribs=True)[
        :, :-1
    ]
    group = np.zeros((len(columns), len(FEATURES)))
    for j, name in enumerate(columns):
        group[j, FEATURES.index(source_column(name))] = 1
    return contribs @ group


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Row by row: same top reason? how many of the top 3 shared? rank correlation of all reasons?"""
    top_a = np.argsort(-np.abs(a), axis=1)
    top_b = np.argsort(-np.abs(b), axis=1)
    same_top1 = (top_a[:, 0] == top_b[:, 0]).mean()
    overlap = np.mean(
        [len(set(x[:TOP_K]) & set(y[:TOP_K])) / TOP_K for x, y in zip(top_a, top_b, strict=False)]
    )
    rho = np.nanmean([spearmanr(np.abs(x), np.abs(y)).statistic for x, y in zip(a, b, strict=False)])
    return {
        "same_top1_reason": round(float(same_top1), 3),
        f"top{TOP_K}_overlap": round(float(overlap), 3),
        "rank_correlation": round(float(rho), 3),
    }


def fit(X_train, y_train, seed: int):
    pre = build_preprocessor()
    Xt = pre.fit_transform(X_train)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(Xt, y_train)
    return model, pre


def perturb(X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = X.copy()
    n = len(out)
    out["Age"] = np.clip(out["Age"] + rng.choice([-1, 1], n), 20, 85)
    out["Annual_Premium"] = (out["Annual_Premium"] * rng.uniform(0.98, 1.02, n)).round(0)
    out["Vintage"] = np.clip(out["Vintage"] + rng.integers(-10, 11, n), 10, 299)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--neighbours", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X, y = df[FEATURES], df[TARGET].to_numpy()
    # Same split as train.py, so these customers were never seen in training
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    _, X_test, _, _ = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    sample = X_test.sample(args.customers, random_state=0).reset_index(drop=True)

    model, pre = fit(X_train, y_train, SEED)
    base = grouped_shap(model, pre, sample)
    base_proba = model.predict_proba(pre.transform(clean(sample)))[:, 1]

    # Harder subgroup: customers whose top reason is NOT the dominant one (Previously_Insured)
    hard = np.argmax(np.abs(base), axis=1) != FEATURES.index("Previously_Insured")

    rng = np.random.default_rng(0)
    neighbour_scores, neighbour_hard, proba_shift = [], [], []
    for _ in range(args.neighbours):
        nb = perturb(sample, rng)
        nb_shap = grouped_shap(model, pre, nb)
        neighbour_scores.append(compare(base, nb_shap))
        neighbour_hard.append(compare(base[hard], nb_shap[hard]))
        proba_shift.append(np.abs(model.predict_proba(pre.transform(clean(nb)))[:, 1] - base_proba).mean())

    retrain_scores, retrain_hard = [], []
    for seed in args.seeds:
        other, other_pre = fit(X_train, y_train, seed)
        other_shap = grouped_shap(other, other_pre, sample)
        retrain_scores.append(compare(base, other_shap))
        retrain_hard.append(compare(base[hard], other_shap[hard]))

    def mean(scores):
        return {k: round(float(np.mean([s[k] for s in scores])), 3) for k in scores[0]}

    top_reason_share = pd.Series(np.array(FEATURES)[np.argmax(np.abs(base), axis=1)]).value_counts(
        normalize=True
    )
    report = {
        "customers": args.customers,
        "neighbour_stability": {
            **mean(neighbour_scores),
            "avg_score_change": round(float(np.mean(proba_shift)), 4),
        },
        "retraining_stability": mean(retrain_scores),
        f"harder_subgroup_{int(hard.sum())}_customers": {
            "neighbour_stability": mean(neighbour_hard),
            "retraining_stability": mean(retrain_hard),
        },
        "most_common_top_reason": top_reason_share.round(3).head(4).to_dict(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()