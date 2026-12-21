"""CatBoost на credit-g -> дрифт -> Evidently -> fairness -> metrics.json"""
import argparse, io, json, urllib.request
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from scipy.io import arff
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

SEED = 42
ARFF = "https://raw.githubusercontent.com/Waikato/weka-3.8/master/wekadocs/data/credit-g.arff"

def load():
    try:
        df = fetch_openml("credit-g", version=1, as_frame=True).frame
    except Exception:
        text = urllib.request.urlopen(ARFF).read().decode()
        df = pd.DataFrame(arff.loadarff(io.StringIO(text))[0])
        for c in df.select_dtypes(exclude="number"):
            df[c] = df[c].str.decode("utf-8")
    for c in df.select_dtypes(exclude="number"):
        df[c] = df[c].astype(str).str.strip("'")
    y = (df.pop("class") == "bad").astype(int)          # 1 = плохой заёмщик
    status = df.pop("personal_status")                  # пол не подаём в модель
    sex = pd.Series(np.where(status.str.startswith("female"), "female", "male"), index=df.index)
    return df, y, sex

def shift_target(X, bad_share, n):
    """Ресэмплинг с возвращением до заданной доли класса bad."""
    n_bad = int(n * bad_share)
    return pd.concat([
        X[X.target == 1].sample(n_bad, replace=True, random_state=SEED),
        X[X.target == 0].sample(n - n_bad, replace=True, random_state=SEED),
    ]).reset_index(drop=True)

def fairness(d):
    rows = {}
    for sex, g in d.groupby("sex"):
        approved = g.prediction == 0
        rows[sex] = {
            "n": len(g),
            "bad_share": g.target.mean(),
            "approval_rate": approved.mean(),
            "tpr_bad": g.prediction[g.target == 1].mean(),
            "fpr_bad": g.prediction[g.target == 0].mean(),
            "f1": f1_score(g.target, g.prediction, zero_division=0),
        }
    t = pd.DataFrame(rows).T
    gap = lambda c: t.loc["female", c] - t.loc["male", c]
    summary = {
        "demographic_parity_diff": gap("approval_rate"),
        "disparate_impact": t.loc["female", "approval_rate"] / t.loc["male", "approval_rate"],
        "tpr_diff": gap("tpr_bad"),
        "fpr_diff": gap("fpr_bad"),
    }
    return t, summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["clean", "age", "target", "drift"], default="drift")
    scenario = p.parse_args().scenario

    X, y, sex = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    cats = X.select_dtypes(exclude="number").columns.tolist()
    model = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05,
                               auto_class_weights="Balanced", random_seed=SEED,
                               verbose=0, allow_writing_files=False)
    model.fit(X_tr, y_tr, cat_features=cats)

    ref = X_te.assign(target=y_te, sex=sex.loc[X_te.index]).reset_index(drop=True)
    cur = ref.copy()
    if scenario in ("target", "drift"):
        cur = shift_target(cur, bad_share=0.10, n=len(ref))   # было 30% bad
    if scenario in ("age", "drift"):
        cur["age"] += 5
    for d in (ref, cur):
        d["prediction"] = model.predict(d[X.columns]).astype(int)

    # Evidently
    cols = list(X.columns) + ["target", "prediction"]
    num = [c for c in X.columns if c not in cats]
    schema = DataDefinition(numerical_columns=num,
                            categorical_columns=cats + ["target", "prediction"])
    ev = lambda d: Dataset.from_pandas(d[cols], data_definition=schema)
    snap = Report([DataDriftPreset()]).run(current_data=ev(cur), reference_data=ev(ref))
    snap.save_html(f"drift_{scenario}.html")

    drifted = {}
    for m in snap.dict()["metrics"]:
        cfg = m["config"]
        if not cfg["type"].endswith("ValueDrift"):
            continue
        value, thr, method = float(m["value"]), cfg["threshold"], cfg["method"]
        # p-value: дрифт при малом значении; расстояние: при большом
        is_drift = value < thr if "p_value" in method else value >= thr
        if is_drift:
            drifted[cfg["column"]] = f"{method}: {value:.4g} (порог {thr})"

    f1_ref = f1_score(ref.target, ref.prediction)
    f1_cur = f1_score(cur.target, cur.prediction)
    table, summary = fairness(cur)

    print(f"Сценарий: {scenario}")
    print(f"F1(bad): reference={f1_ref:.3f} current={f1_cur:.3f}")
    print("Дрифт:", json.dumps(drifted, ensure_ascii=False, indent=2))
    print("Fairness по sex:\n", table.round(3).to_string())
    print({k: round(float(v), 3) for k, v in summary.items()})

    with open("metrics.json", "w") as f:
        json.dump({"f1": f1_cur, "f1_baseline": f1_ref, "drifted_columns": len(drifted),
                   "fairness": {k: float(v) for k, v in summary.items()}}, f, indent=2)

if __name__ == "__main__":
    main()
