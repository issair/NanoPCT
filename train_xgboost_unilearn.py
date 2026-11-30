'''xgboost universal learning'''
import argparse
import numpy as np
import pandas as pd
import json
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

CATEGORICAL_COLS = [
    "Subtype", "Surface Modification", "Modification Charge", "Shape"
]

NUMERICAL_COLS = [
    "Size (TEM)", "Size (DLS)", "ZetaPotential", 
    "Incubation NP concentration (v/v)", "Incubation time (h)","PDI"
]

META_COLS = CATEGORICAL_COLS + NUMERICAL_COLS

def get_device():
    try:
        visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '5')
        if visible_devices:
            return f"cuda:{visible_devices.split(',')[0]}"
        return "cuda:0"
    except:
        return "cpu"

def compute_metrics(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def find_best_threshold(y_true, y_prob, min_recall=0.6):
    best_t = 0.5
    best_score = -1

    for t in np.linspace(0.05, 0.95, 91):
        pred = (y_prob >= t).astype(int)

        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)

        if recall < min_recall:
            continue

        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        if f1 > best_score:
            best_score = f1
            best_t = t

    return best_t

def run_experiment(df, protein_features, selected_proteins, output_dir, random_state=42):
    PROTEIN_COLS = selected_proteins
    rows = []
    for i, row in df.iterrows():
        meta = row[META_COLS].to_dict()
        for p in PROTEIN_COLS:
            label = row[p]
            if label == -1:
                continue
            if p not in protein_feature_dict:
                continue
            feat = {}
            feat.update(meta)
            feat.update(protein_feature_dict[p])
            feat["sample_id"] = i
            feat["protein"] = p
            feat["label"] = label
            rows.append(feat)

    ml_df = pd.DataFrame(rows)
    y = ml_df["label"].values
    proteins = ml_df["protein"].values
    groups = ml_df["sample_id"].values
    X = ml_df.drop(["label", "protein", "sample_id"], axis=1)
    X = pd.get_dummies(X, columns=CATEGORICAL_COLS)
    feature_names = X.columns.tolist()

    gkf = GroupKFold(n_splits=10)
    oof_probs = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train = X.iloc[train_idx].values
        X_val = X.iloc[val_idx].values
        y_train = y[train_idx]
        y_val = y[val_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        pos = (y_train == 1).sum()
        neg = (y_train == 0).sum()

        model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device=get_device(),
            scale_pos_weight=neg / (pos + 1e-8),
            eval_metric="logloss",
            random_state=random_state
        )
        model.fit(X_train, y_train)
        oof_probs[val_idx] = model.predict_proba(X_val)[:, 1]

    all_metrics = {}
    for p in PROTEIN_COLS:
        mask = proteins == p
        if mask.sum() == 0:
            continue
        y_true = y[mask]
        y_prob = oof_probs[mask]
        t = find_best_threshold(y_true, y_prob)
        preds = (y_prob >= t).astype(int)
        metrics = compute_metrics(y_true, preds)
        roc = roc_auc_score(y_true, y_prob)
        pr = average_precision_score(y_true, y_prob)
        all_metrics[p] = {
            'auroc': roc,
            'auprc': pr,
            'f1': metrics['f1']
        }

    avg_auroc = np.mean([v['auroc'] for v in all_metrics.values()])
    avg_auprc = np.mean([v['auprc'] for v in all_metrics.values()])
    avg_f1 = np.mean([v['f1'] for v in all_metrics.values()])
    return avg_auroc, avg_auprc, avg_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="Datasets/900.csv")
    parser.add_argument("--protein_features", type=str, default="Datasets/protein_feature_matrix.csv")
    parser.add_argument("--protein_json", type=str, default="sequence/selected_protein.json")
    parser.add_argument("--output_dir", type=str, default="./xgb_uni")
    parser.add_argument("--protein_counts", type=str, default="20,40,80,120,178",
                        help="Comma-separated list of protein subset sizes to test")
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    with open(args.protein_json) as f:
        ALL_PROTEINS = json.load(f)

    df["Size (TEM)"] = np.log1p(df["Size (TEM)"])
    df["Size (DLS)"] = np.log1p(df["Size (DLS)"])
    df["Incubation NP concentration (v/v)"] = np.log1p(df["Incubation NP concentration (v/v)"])

    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("missing").astype(str)

    LABEL_MAP = {"0.0": 0, "1.0": 1}
    for p in ALL_PROTEINS:
        df[p] = df[p].astype(str).str.lower().map(LABEL_MAP)
        df[p] = df[p].fillna(-1)

    pf = pd.read_csv(args.protein_features)
    pf = pf.set_index(pf.columns[0]).T
    global protein_feature_dict
    protein_feature_dict = pf.to_dict(orient="index")

    protein_counts = [int(x) for x in args.protein_counts.split(",")]

    results = {"count": [], "auroc": [], "auprc": [], "f1": []}

    rng = np.random.RandomState(args.random_seed)
    shuffled_proteins = ALL_PROTEINS.copy()
    rng.shuffle(shuffled_proteins)

    for cnt in protein_counts:
        if cnt > len(shuffled_proteins):
            print(f"Warning: Requested {cnt} proteins but only {len(shuffled_proteins)} available. Using all.")
            cnt = len(shuffled_proteins)
        selected = shuffled_proteins[:cnt]
        print(f"\n=== Running experiment with {cnt} proteins ===")
        metrics = run_experiment(df, protein_feature_dict, selected, args.output_dir, random_state=args.random_seed)
        if metrics is None:
            print(f"Skipping {cnt} proteins due to empty dataset.")
            continue
        avg_auroc, avg_auprc, avg_f1 = metrics
        results["count"].append(cnt)
        results["auroc"].append(avg_auroc)
        results["auprc"].append(avg_auprc)
        results["f1"].append(avg_f1)
        print(f"Avg AUROC: {avg_auroc:.4f}, Avg AUPRC: {avg_auprc:.4f}, Avg F1: {avg_f1:.4f}")

    result_df = pd.DataFrame(results)
    result_df.to_csv(os.path.join(args.output_dir, "protein_count_comparison.csv"), index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(results["count"], results["auroc"], marker='o', label='AUROC')
    plt.plot(results["count"], results["auprc"], marker='s', label='AUPRC')
    plt.plot(results["count"], results["f1"], marker='^', label='F1')
    plt.xlabel("Number of Proteins")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.xticks(results["count"])
    plt.savefig(os.path.join(args.output_dir, "protein_count_performance.png"), dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()