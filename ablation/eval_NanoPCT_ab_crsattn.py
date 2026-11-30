'''evaluation NanoPCT ablation cross attention'''
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import json
import os
import random
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import ablation.train_NanoPCT_ab_crsattn as m

SEED = 123

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
print(f"Random seed set to: {SEED}")

# ======================= Support all folds =======================
FOLD_DIR = "./run5_crsattn"
FOLDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

CSV_PATH = "Datasets/900.csv"
TRAIN_PROTEIN_JSON = "sequence/selected_protein.json"

DEVICE = m.DEVICE
df = pd.read_csv(CSV_PATH)

with open(TRAIN_PROTEIN_JSON) as f:
    TRAIN_PROTEINS = json.load(f)

TRAIN_PROTEINS_SET = set(TRAIN_PROTEINS)

ALL_PROTEINS = [
    c for c in df.columns
    if c not in m.CATEGORICAL_COLS + m.NUMERICAL_COLS + ["Title", "Nanomaterial", "Incubation NP concentration (mg/L)"]
]

UNSEEN_PROTEINS = sorted(list(set(ALL_PROTEINS) - TRAIN_PROTEINS_SET))

print(f"Train proteins: {len(TRAIN_PROTEINS)}")
print(f"Unseen proteins: {len(UNSEEN_PROTEINS)}")

m.PROTEIN_COLS = UNSEEN_PROTEINS

# ======================= Data preprocessing =======================
df["Size (TEM)"] = np.log1p(df["Size (TEM)"])
df["Size (DLS)"] = np.log1p(df["Size (DLS)"])
df["Incubation NP concentration (v/v)"] = np.log1p(
    df["Incubation NP concentration (v/v)"]
)

for col in m.CATEGORICAL_COLS:
    df[col] = df[col].fillna("missing")
    df[col] = df[col].astype("category").cat.codes

LABEL_MAP = {"0.0": 0, "1.0": 1}
for p in UNSEEN_PROTEINS:
    df[p] = df[p].astype(str).str.lower().map(LABEL_MAP)
    df[p] = df[p].fillna(-1)

sklearn_scaler = StandardScaler()
sklearn_scaler.fit(df[m.NUMERICAL_COLS].fillna(-1).values)

dataset = m.ProteinDataset(df, m.CATEGORICAL_COLS, m.NUMERICAL_COLS, sklearn_scaler)
loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

# ======================= Load ESM once =======================
tokenizer = AutoTokenizer.from_pretrained(m.MODEL_NAME)
esm = AutoModel.from_pretrained(m.MODEL_NAME).to(DEVICE)

for p in esm.parameters():
    p.requires_grad = False
esm.eval()

hidden = esm.config.hidden_size

print("Computing train protein embeddings...")
train_protein_embs, _ = m.precompute_protein_embeddings(
    esm, tokenizer, TRAIN_PROTEINS, DEVICE
)

print("Computing unseen protein embeddings...")
unseen_protein_embs, unseen_protein_sim = m.precompute_protein_embeddings(
    esm, tokenizer, UNSEEN_PROTEINS, DEVICE
)

train_protein_embs = train_protein_embs.to(DEVICE)
unseen_protein_embs = unseen_protein_embs.to(DEVICE)

def build_zero_shot_classifier_ridge(
    unseen_embs,
    train_embs,
    train_weight,
    train_bias,
    alpha=1.0,
):
    """
    Learn:
        protein_embedding -> classifier_weight
        protein_embedding -> classifier_bias

    using Ridge regression.
    """

    X_train = train_embs.detach().cpu().numpy()

    W_train = train_weight.detach().cpu().numpy()
    b_train = train_bias.detach().cpu().numpy()

    X_unseen = unseen_embs.detach().cpu().numpy()

    # -----------------------
    # Weight regression
    # -----------------------

    ridge_w = Ridge(
        alpha=alpha,
        fit_intercept=True
    )

    ridge_w.fit(
        X_train,
        W_train
    )

    pred_weight = ridge_w.predict(
        X_unseen
    )

    # -----------------------
    # Bias regression
    # -----------------------

    ridge_b = Ridge(
        alpha=alpha,
        fit_intercept=True
    )

    ridge_b.fit(
        X_train,
        b_train
    )

    pred_bias = ridge_b.predict(
        X_unseen
    )

    pred_weight = torch.tensor(
        pred_weight,
        dtype=train_weight.dtype,
        device=train_weight.device
    )

    pred_bias = torch.tensor(
        pred_bias,
        dtype=train_bias.dtype,
        device=train_bias.device
    )

    return pred_weight, pred_bias

# ======================= Single fold inference function =======================
def run_one_fold(fold):

    print(f"\n========== Fold {fold} ==========")

    MODEL_PATH = os.path.join(FOLD_DIR, f"fold_{fold}.pt")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    cat_vocab_sizes = ckpt["cat_vocab_sizes"]

    meta_encoder = m.MetaEncoder(
        cat_vocab_sizes,
        cat_embed_dim=64,
        num_input_dim=len(m.NUMERICAL_COLS),
        meta_hidden_dim=480
    ).to(DEVICE)

    head_train = m.JointCrossAttentionHead(
        protein_dim=hidden,
        meta_dim=480,
        num_proteins=len(TRAIN_PROTEINS),
        num_layers=4,
        num_heads=16,
    ).to(DEVICE)

    meta_encoder.load_state_dict(ckpt["meta_encoder"])
    head_train.load_state_dict(ckpt["head"])

    meta_encoder.eval()
    head_train.eval()

    train_cls_weight = head_train.classifier_weight.detach()
    train_cls_bias = head_train.classifier_bias.detach()

    zs_weight, zs_bias = build_zero_shot_classifier_ridge(
        unseen_protein_embs,
        train_protein_embs,
        train_cls_weight,
        train_cls_bias,
        alpha=10
    )

    head_unseen = m.JointCrossAttentionHead(
        protein_dim=hidden,
        meta_dim=480,
        num_proteins=len(UNSEEN_PROTEINS),
        num_layers=4,
        num_heads=16,
    ).to(DEVICE)

    shared_keys = [
        k for k in ckpt["head"]
        if "classifier_weight" not in k
        and "classifier_bias" not in k
    ]

    shared_state = {k: ckpt["head"][k] for k in shared_keys}
    head_unseen.load_state_dict(shared_state, strict=False)

    with torch.no_grad():
        head_unseen.classifier_weight.copy_(zs_weight)
        head_unseen.classifier_bias.copy_(zs_bias)

    head_unseen.eval()

    all_probs = []
    all_targets = []
    all_masks = []

    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            for cat_batch, num_batch, targets, mask in loader:

                cat_batch = {k: v.to(DEVICE) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE)

                meta_emb = meta_encoder(cat_batch, num_batch)
                logits = head_unseen(
                    unseen_protein_embs,
                    meta_emb                    
                )

                probs = torch.sigmoid(logits).cpu().numpy()

                all_probs.append(probs)
                all_targets.append(targets.numpy())
                all_masks.append(mask.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_masks = np.concatenate(all_masks, axis=0)

    results = {}

    for i, p in enumerate(UNSEEN_PROTEINS):

        valid_mask = all_masks[:, i] == 1
        n_samples = valid_mask.sum()
        if valid_mask.sum() == 0:
            continue

        y_true = all_targets[valid_mask, i]
        y_prob = all_probs[valid_mask, i]

        if len(np.unique(y_true)) < 2:
            continue

        roc = roc_auc_score(y_true, y_prob)
        pr = average_precision_score(y_true, y_prob)

        results[p] = {
            "auroc": float(roc),
            "auprc": float(pr),
            "n_samples": int(n_samples)
        }

    avg_auroc = float(np.mean([x["auroc"] for x in results.values()]))
    avg_auprc = float(np.mean([x["auprc"] for x in results.values()]))

    print(f"Fold {fold}: AUROC={avg_auroc:.4f}, AUPRC={avg_auprc:.4f}")

    return {
        "fold": fold,
        "per_protein": results,
        "average_auroc": avg_auroc,
        "average_auprc": avg_auprc,
        "num_valid_proteins": len(results)
    }


# ======================= Run all folds =======================
all_fold_results = []

for fold in FOLDS:
    res = run_one_fold(fold)
    all_fold_results.append(res)

# ======================= Select best fold =======================
best_result = max(all_fold_results, key=lambda x: x["average_auroc"])

# ======================= Average performance =======================
mean_auroc = float(np.mean([x["average_auroc"] for x in all_fold_results]))
mean_auprc = float(np.mean([x["average_auprc"] for x in all_fold_results]))

summary = {
    "seed": SEED,
    "best_fold": best_result["fold"],
    "best_fold_average_auroc": best_result["average_auroc"],
    "best_fold_average_auprc": best_result["average_auprc"],
    "mean_average_auroc": mean_auroc,
    "mean_average_auprc": mean_auprc,
    "all_folds": [
        {
            "fold": x["fold"],
            "average_auroc": x["average_auroc"],
            "average_auprc": x["average_auprc"]
        }
        for x in all_fold_results
    ]
}

# ======================= Save best fold detailed results =======================
best_path = os.path.join(FOLD_DIR, "inf_zeroshot_best_fold.json")
with open(best_path, "w") as f:
    json.dump(best_result, f, indent=2)

# ======================= Save all folds summary =======================
summary_path = os.path.join(FOLD_DIR, "inf_zeroshot_all_folds.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)

print("\n========== Final Result ==========")
print(f"Best Fold: {best_result['fold']}")
print(f"Best AUROC: {best_result['average_auroc']:.4f}")
print(f"Mean AUROC: {mean_auroc:.4f}")
print(f"Mean AUPRC: {mean_auprc:.4f}")