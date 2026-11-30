'''NanoPCT - group-level CV (leave-one-group-out) with ridge-regression zero-shot classifier
   for the held-out validation group'''
import argparse
import ast
import torch
import torch.nn as nn
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
import os
import json
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open("sequence/selected_protein.json", "r") as f:
    PROTEIN_COLS = json.load(f)

CATEGORICAL_COLS = [
    "Subtype", "Surface Modification", "Modification Charge", "Shape"
]

NUMERICAL_COLS = [
    "Size (TEM)", "Size (DLS)", "ZetaPotential",
    "Incubation NP concentration (v/v)", "Incubation time (h)", "PDI"
]

META_COLS = CATEGORICAL_COLS + NUMERICAL_COLS

def load_protein_groups(path, protein_name_to_id):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    protein_groups = ast.literal_eval(content[content.find('{'):content.rfind('}') + 1])

    group_protein_ids = {
        group: [protein_name_to_id[p] for p in proteins if p in protein_name_to_id]
        for group, proteins in protein_groups.items()
    }
    group_protein_ids = {k: v for k, v in group_protein_ids.items() if v}
    return group_protein_ids


class ProteinDataset(Dataset):
    def __init__(self, df, categorical_cols, numerical_cols, scaler=None):
        self.df = df.reset_index(drop=True)
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        self.scaler = scaler

        numerical_data = df[numerical_cols].fillna(-1).values
        if self.scaler is not None:
            self.numerical_data = scaler.transform(numerical_data)
        else:
            self.numerical_data = numerical_data

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        categorical = {}
        for col in self.categorical_cols:
            categorical[col] = torch.tensor(row[col], dtype=torch.long)

        numerical = torch.tensor(self.numerical_data[idx], dtype=torch.float32)

        raw_targets = [row[p] for p in PROTEIN_COLS]
        targets = torch.tensor(raw_targets, dtype=torch.float32)

        sample_mask = (targets != -1).float()

        targets = torch.where(
            targets == -1,
            torch.zeros_like(targets),
            targets
        )

        return categorical, numerical, targets, sample_mask


class FourierEncoding(nn.Module):
    def __init__(self, num_features, num_frequencies=4):
        super().__init__()
        self.num_features = num_features
        self.num_frequencies = num_frequencies
        self.register_buffer('freq_bands', 2 ** torch.arange(num_frequencies).float())

    def forward(self, x):
        B, N = x.shape
        x = x.unsqueeze(-1)
        angles = x * self.freq_bands
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        out = torch.cat([sin, cos], dim=-1)
        return out


class FeatureAttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1)
        )

    def forward(self, x):
        weights = self.attn(x)
        weights = torch.softmax(weights, dim=1)
        pooled = (weights * x).sum(dim=1)
        return pooled


class BiasMultiheadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, bias=None):
        B, N, D = x.shape
        H = self.heads

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [
            t.view(B, N, H, D // H).transpose(1, 2)
            for t in qkv
        ]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if bias is not None:
            attn = attn + bias

        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.attn = BiasMultiheadAttention(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, bias=None):
        x = x + self.attn(self.norm1(x), bias)
        x = x + self.ff(self.norm2(x))
        return x


class ClassicAttentionBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class MetaEncoder(nn.Module):
    def __init__(
        self,
        cat_vocab_sizes,
        cat_embed_dim=32,
        num_input_dim=5,
        meta_hidden_dim=256,
        depth=3,
        heads=8,
        dropout_rate=0.3
    ):
        super().__init__()

        self.cat_embeddings = nn.ModuleDict({
            col: nn.Embedding(vocab, cat_embed_dim)
            for col, vocab in cat_vocab_sizes.items()
        })
        self.fourier = FourierEncoding(num_input_dim, num_frequencies=4)
        fourier_dim = 2 * 4 + 1
        self.num_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, cat_embed_dim),
                nn.LayerNorm(cat_embed_dim)
            )
            for _ in range(num_input_dim)
        ])
        self.feature_dim = cat_embed_dim

        self.transformer = nn.ModuleList([
            TransformerBlock(self.feature_dim, heads, dropout_rate)
            for _ in range(depth)
        ])

        self.attn_pool = FeatureAttentionPooling(self.feature_dim)

        self.output_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, meta_hidden_dim),
            nn.LayerNorm(meta_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(meta_hidden_dim, meta_hidden_dim)
        )

        self.output_dim = meta_hidden_dim

    def forward(self, cat_dict, num_tensor):
        cat_tokens = [self.cat_embeddings[col](cat_dict[col]) for col in cat_dict]
        cat_tokens = torch.stack(cat_tokens, dim=1)

        fourier = self.fourier(num_tensor)

        num_tokens = []
        for i, layer in enumerate(self.num_embeddings):
            raw = num_tensor[:, i].unsqueeze(-1)
            f = fourier[:, i]
            v = torch.cat([raw, f], dim=-1)
            token = layer(v)
            num_tokens.append(token)

        num_tokens = torch.stack(num_tokens, dim=1)
        x = torch.cat([cat_tokens, num_tokens], dim=1)

        for layer in self.transformer:
            x = layer(x, None)

        pooled = self.attn_pool(x)
        return self.output_mlp(pooled)

class JointTransformerHead(nn.Module):
    def __init__(
        self,
        protein_dim,
        meta_dim,
        num_proteins,
        num_layers=4,
        num_heads=16,
        dropout=0.1
    ):
        super().__init__()

        self.num_proteins = num_proteins
        self.num_layers = num_layers
        self.protein_dim = protein_dim

        self.film_gamma = nn.Linear(meta_dim, protein_dim)
        self.film_beta = nn.Linear(meta_dim, protein_dim)

        self.meta_proj = nn.Linear(meta_dim, protein_dim)

        self.layers = nn.ModuleList([
            ClassicAttentionBlock(dim=protein_dim, heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.classifier_weight = nn.Parameter(
            torch.randn(num_proteins, protein_dim) * 0.02
        )
        self.classifier_bias = nn.Parameter(
            torch.zeros(num_proteins)
        )

    def forward(self, protein_embs, meta_emb):
        B = meta_emb.size(0)

        meta_token = self.meta_proj(meta_emb).unsqueeze(1)

        protein_tokens = protein_embs.unsqueeze(0).expand(B, -1, -1)

        gamma = self.film_gamma(meta_emb).unsqueeze(1)
        beta = self.film_beta(meta_emb).unsqueeze(1)
        protein_tokens = protein_tokens * gamma + beta

        x = torch.cat([meta_token, protein_tokens], dim=1)

        for layer in self.layers:
            x = layer(x)

        protein_out = x[:, 1:, :]

        logits = torch.einsum(
            "bnd,nd->bn", protein_out, self.classifier_weight
        ) + self.classifier_bias

        return logits

def build_zero_shot_classifier_ridge(
    unseen_embs,
    train_embs,
    train_weight,
    train_bias,
    alpha=10.0,
):
    X_train = train_embs.detach().cpu().numpy()
    W_train = train_weight.detach().cpu().numpy()
    b_train = train_bias.detach().cpu().numpy()
    X_unseen = unseen_embs.detach().cpu().numpy()

    ridge_w = Ridge(alpha=alpha, fit_intercept=True)
    ridge_w.fit(X_train, W_train)
    pred_weight = ridge_w.predict(X_unseen)

    ridge_b = Ridge(alpha=alpha, fit_intercept=True)
    ridge_b.fit(X_train, b_train)
    pred_bias = ridge_b.predict(X_unseen)

    pred_weight = torch.tensor(pred_weight, dtype=train_weight.dtype, device=train_weight.device)
    pred_bias = torch.tensor(pred_bias, dtype=train_bias.dtype, device=train_bias.device)

    return pred_weight, pred_bias


def find_best_threshold(y_true, y_prob, metric="f1", min_recall=0.6):
    best_t = 0.5
    best_score = -1.0

    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        if (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0

        if recall < min_recall:
            continue

        score = f1 if metric == "f1" else (tp + tn) / (tp + tn + fp + fn)

        if score > best_score:
            best_score = score
            best_t = t

    return best_t, best_score


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {"acc": acc, "precision": precision, "recall": recall, "f1": f1}


def precompute_protein_embeddings(esm, tokenizer, protein_names, device):
    print("Precomputing protein embeddings...")
    protein_embs = []
    all_tokens = []

    esm.eval()

    for name in protein_names:
        fasta_path = f"sequence/{name}.fasta"
        with open(fasta_path) as f:
            lines = f.readlines()
        seq = "".join([l.strip() for l in lines[1:]])

        tokens = tokenizer(seq, return_tensors="pt", truncation=True, max_length=1024)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        all_tokens.append(tokens)

    with torch.no_grad():
        for tokens in all_tokens:
            outputs = esm(**tokens)
            hidden = outputs.last_hidden_state
            attention_mask = tokens["attention_mask"]
            mask = attention_mask.unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            protein_embs.append(emb.cpu())

    protein_embs = torch.cat(protein_embs, dim=0)
    print(f"Protein embeddings shape: {protein_embs.shape}")
    return protein_embs


def masked_bce_loss(logits, targets, mask, pos_weight_tensor):
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight_tensor, reduction="none"
    )
    return (loss * mask).sum() / (mask.sum() + 1e-8)


def run_inference(meta_encoder, head, protein_embs, loader, num_samples, num_proteins):
    meta_encoder.eval()
    head.eval()

    probs_all = np.zeros((num_samples, num_proteins), dtype=np.float32)
    start = 0
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for cat_batch, num_batch, targets, sample_mask in loader:
                B = targets.size(0)
                cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE, non_blocking=True)

                meta_emb = meta_encoder(cat_batch, num_batch)
                logits = head(protein_embs, meta_emb)
                probs = torch.sigmoid(logits).float().cpu().numpy()

                probs_all[start:start + B] = probs
                start += B

    return probs_all


def main():
    global PROTEIN_COLS

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="Datasets/900.csv")
    parser.add_argument("--groups_file", type=str, default="Datasets/selected_groups.txt")
    parser.add_argument("--ridge_alpha", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cat_embed_dim", type=int, default=64)
    parser.add_argument("--meta_hidden_dim", type=int, default=480)
    parser.add_argument("--output_dir", type=str, default="./run_groupsplit")
    parser.add_argument("--accumulation_steps", type=int, default=2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv)

    df["Size (TEM)"] = np.log1p(df["Size (TEM)"])
    df["Size (DLS)"] = np.log1p(df["Size (DLS)"])
    df["Incubation NP concentration (v/v)"] = np.log1p(df["Incubation NP concentration (v/v)"])

    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("missing")
        df[col] = df[col].astype("category").cat.codes

    LABEL_MAP = {"0.0": 0, "1.0": 1}
    for p in PROTEIN_COLS:
        df[p] = df[p].astype(str).str.lower().map(LABEL_MAP)
        df[p] = df[p].fillna(-1)

    cat_vocab_sizes = {col: df[col].nunique() for col in CATEGORICAL_COLS}

    protein_name_to_id = {name: idx for idx, name in enumerate(PROTEIN_COLS)}
    group_protein_ids = load_protein_groups(args.groups_file, protein_name_to_id)
    group_names = list(group_protein_ids.keys())
    num_groups = len(group_names)
    num_proteins = len(PROTEIN_COLS)

    print(f"groups {num_groups}  names:{group_names}")
    assigned_ids = sorted(set().union(*[set(v) for v in group_protein_ids.values()]))
    unassigned = [p for i, p in enumerate(PROTEIN_COLS) if i not in assigned_ids]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)

    print("Freezing ESM model...")
    for param in esm.parameters():
        param.requires_grad = False
    esm.eval()

    hidden = esm.config.hidden_size

    protein_embs_all = precompute_protein_embeddings(esm, tokenizer, PROTEIN_COLS, DEVICE)
    protein_embs_all = protein_embs_all.to(DEVICE)
    print("Protein sequences loaded.")

    sklearn_scaler = StandardScaler()
    numerical_all = df[NUMERICAL_COLS].fillna(-1).values
    sklearn_scaler.fit(numerical_all)

    full_ds = ProteinDataset(df, CATEGORICAL_COLS, NUMERICAL_COLS, sklearn_scaler)
    num_samples = len(full_ds)

    loader_kwargs = {
        'num_workers': args.num_workers,
        'pin_memory': True,
        'persistent_workers': True if args.num_workers > 0 else False,
        'prefetch_factor': 2 if args.num_workers > 0 else None
    }

    train_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    eval_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    oof_probs = np.zeros((num_samples, num_proteins), dtype=np.float32)
    oof_targets = df[PROTEIN_COLS].values.copy()
    evaluated_mask = np.zeros(num_proteins, dtype=bool)

    for fold, val_group in enumerate(group_names):
        print(f"\n===== Fold {fold + 1}/{num_groups} | val: {val_group} =====")

        val_protein_ids = group_protein_ids[val_group]
        train_protein_ids = sorted(
            set().union(*[set(ids) for g, ids in group_protein_ids.items() if g != val_group])
            - set(val_protein_ids)
        )
        train_pos_weights = []

        for protein_id in train_protein_ids:
            p = PROTEIN_COLS[protein_id]

            valid = df[p][df[p] != -1]

            neg = (valid == 0).sum()
            pos = (valid == 1).sum()

            w = max(1.0, neg / max(pos, 1))

            train_pos_weights.append(w)

        train_pos_weight = torch.tensor(
            train_pos_weights,
            dtype=torch.float32
        ).to(DEVICE)
        
        n_train, m_val = len(train_protein_ids), len(val_protein_ids)
        print(f"trained_p n={n_train} | val_p m={m_val}")

        train_protein_embs = protein_embs_all[train_protein_ids]
        val_protein_embs = protein_embs_all[val_protein_ids]

        meta_encoder = MetaEncoder(
            cat_vocab_sizes,
            cat_embed_dim=args.cat_embed_dim,
            num_input_dim=len(NUMERICAL_COLS),
            meta_hidden_dim=args.meta_hidden_dim,
            depth=3,
            heads=8,
            dropout_rate=args.dropout
        ).to(DEVICE)

        head = JointTransformerHead(
            protein_dim=hidden,
            meta_dim=args.meta_hidden_dim,
            num_proteins=n_train,
            num_layers=4,
            num_heads=16,
            dropout=args.dropout
        ).to(DEVICE)

        optimizer = torch.optim.AdamW([
            {'params': meta_encoder.parameters(), 'lr': args.lr},
            {'params': head.parameters(), 'lr': args.lr}
        ], weight_decay=1e-4, betas=(0.9, 0.999))

        warmup_epochs = 5
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / warmup_epochs)),
                CosineAnnealingLR(optimizer, T_max=args.epochs - warmup_epochs, eta_min=2e-4)
            ],
            milestones=[warmup_epochs]
        )

        amp_scaler = torch.amp.GradScaler('cuda')

        for epoch in range(args.epochs):
            meta_encoder.train()
            head.train()

            total_loss = 0
            optimizer.zero_grad()

            for batch_idx, (cat_batch, num_batch, targets, sample_mask) in enumerate(train_loader):
                cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE, non_blocking=True)
                targets = targets.to(DEVICE, non_blocking=True)[:, train_protein_ids]
                sample_mask = sample_mask.to(DEVICE, non_blocking=True)[:, train_protein_ids]

                with torch.amp.autocast('cuda'):
                    meta_emb = meta_encoder(cat_batch, num_batch)
                    logits = head(train_protein_embs, meta_emb)
                    loss = masked_bce_loss(logits, targets, sample_mask, train_pos_weight)
                    loss = loss / args.accumulation_steps

                amp_scaler.scale(loss).backward()

                if (batch_idx + 1) % args.accumulation_steps == 0:
                    amp_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(meta_encoder.parameters()) + list(head.parameters()),
                        args.grad_clip
                    )
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    optimizer.zero_grad()

                total_loss += loss.item() * args.accumulation_steps

            scheduler.step()
            print(f"Epoch {epoch + 1:3d} | train_loss( n={n_train} ): "
                  f"{total_loss / len(train_loader):.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        meta_encoder.eval()
        head.eval()

        train_cls_weight = head.classifier_weight.detach()
        train_cls_bias = head.classifier_bias.detach()

        zs_weight, zs_bias = build_zero_shot_classifier_ridge(
            val_protein_embs,
            train_protein_embs,
            train_cls_weight,
            train_cls_bias,
            alpha=args.ridge_alpha
        )

        head_val = JointTransformerHead(
            protein_dim=hidden,
            meta_dim=args.meta_hidden_dim,
            num_proteins=m_val,
            num_layers=4,
            num_heads=16,
            dropout=args.dropout
        ).to(DEVICE)

        shared_state = {
            k: v for k, v in head.state_dict().items()
            if "classifier_weight" not in k and "classifier_bias" not in k
        }
        head_val.load_state_dict(shared_state, strict=False)

        with torch.no_grad():
            head_val.classifier_weight.copy_(zs_weight)
            head_val.classifier_bias.copy_(zs_bias)

        head_val.eval()

        probs = run_inference(meta_encoder, head_val, val_protein_embs, eval_loader, num_samples, m_val)
        oof_probs[:, val_protein_ids] = probs
        evaluated_mask[val_protein_ids] = True

        save_path = os.path.join(args.output_dir, f"fold_{fold}_{val_group}.pt")
        torch.save({
            "meta_encoder": meta_encoder.state_dict(),
            "head_train": head.state_dict(),
            "scaler": sklearn_scaler,
            "cat_vocab_sizes": cat_vocab_sizes,
            "protein_cols": PROTEIN_COLS,
            "val_group": val_group,
            "val_protein_ids": val_protein_ids,
            "train_protein_ids": train_protein_ids,
            "ridge_alpha": args.ridge_alpha,
        }, save_path)

    result_file_path = os.path.join(args.output_dir, "result.txt")
    with open(result_file_path, "w") as result_file:
        result_file.write("========== OOF Results (leave-one-group-out, ridge zero-shot) ==========\n\n")

        thresholds = {}
        all_metrics = {}
        for i, p in enumerate(PROTEIN_COLS):
            if not evaluated_mask[i]:
                continue

            probs_p = oof_probs[:, i]
            targets_p = oof_targets[:, i]

            valid_mask = targets_p != -1
            if valid_mask.sum() == 0:
                continue

            y_true_all = targets_p[valid_mask]
            if len(np.unique(y_true_all)) < 2:
                continue

            t, _ = find_best_threshold(y_true_all, probs_p[valid_mask])
            thresholds[p] = float(t)

            preds = (probs_p[valid_mask] >= t).astype(int)
            y_true = y_true_all
            y_pred = preds
            y_prob = probs_p[valid_mask]

            metrics = compute_metrics(y_true, y_pred)
            roc = roc_auc_score(y_true, y_prob)
            pr = average_precision_score(y_true, y_prob)
            all_metrics[p] = {'threshold': t, 'auroc': roc, 'auprc': pr, **metrics}

            result_file.write(f"\n🧬 {p}\n")
            result_file.write(f"Optimal threshold: {t:.2f}\n")
            result_file.write(f"AUROC: {roc:.4f}\n")
            result_file.write(f"AUPRC: {pr:.4f}\n")
            for k, v in metrics.items():
                result_file.write(f"{k}: {v:.4f}\n")

        if all_metrics:
            avg_auroc = np.mean([m['auroc'] for m in all_metrics.values()])
            avg_auprc = np.mean([m['auprc'] for m in all_metrics.values()])
            avg_f1 = np.mean([m['f1'] for m in all_metrics.values()])

            result_file.write("\n" + "=" * 40 + "\n")
            result_file.write("Average Metrics:\n")
            result_file.write(f"Average AUROC: {avg_auroc:.4f}\n")
            result_file.write(f"Average AUPRC: {avg_auprc:.4f}\n")
            result_file.write(f"Average F1: {avg_f1:.4f}\n")

        with open(os.path.join(args.output_dir, "oof_thresholds.json"), "w") as f:
            json.dump(thresholds, f, indent=2)

    print(f"\n✅ Leave-one-group-out CV (ridge zero-shot) completed. Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()