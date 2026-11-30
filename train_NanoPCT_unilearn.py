"""NanoPCT universal learning"""
import argparse
import torch
import torch.nn as nn
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import os
import json
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
import matplotlib.pyplot as plt

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SPLITS = 10

# Load full protein list once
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


# ----------------------------------------------------------------------
# Dataset, Model Components (unchanged, except we may need to dynamically
# handle the number of proteins inside JointTransformerHead)
# ----------------------------------------------------------------------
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
        raw_targets = [row[p] for p in self.protein_cols]  # will set later
        targets = torch.tensor(raw_targets, dtype=torch.float32)
        mask = (targets != -1).float()
        targets = torch.where(targets == -1, torch.zeros_like(targets), targets)
        return categorical, numerical, targets, mask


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
        self.attn = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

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
        q, k, v = [t.view(B, N, H, D // H).transpose(1, 2) for t in qkv]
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
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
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
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class MetaEncoder(nn.Module):
    def __init__(self, cat_vocab_sizes, cat_embed_dim=32, num_input_dim=5,
                 meta_hidden_dim=256, depth=3, heads=8, dropout_rate=0.3):
        super().__init__()
        self.cat_embeddings = nn.ModuleDict({
            col: nn.Embedding(vocab, cat_embed_dim)
            for col, vocab in cat_vocab_sizes.items()
        })
        self.fourier = FourierEncoding(num_input_dim, num_frequencies=4)
        fourier_dim = 2 * 4 + 1
        self.num_embeddings = nn.ModuleList([
            nn.Sequential(nn.Linear(fourier_dim, cat_embed_dim), nn.LayerNorm(cat_embed_dim))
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
    def __init__(self, protein_dim, meta_dim, num_proteins, num_layers=4, num_heads=16, dropout=0.1):
        super().__init__()
        self.num_proteins = num_proteins
        self.protein_dim = protein_dim
        self.film_gamma = nn.Linear(meta_dim, protein_dim)
        self.film_beta = nn.Linear(meta_dim, protein_dim)
        self.meta_proj = nn.Linear(meta_dim, protein_dim)
        self.layers = nn.ModuleList([
            ClassicAttentionBlock(dim=protein_dim, heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.classifier_weight = nn.Parameter(torch.randn(num_proteins, protein_dim) * 0.02)
        self.classifier_bias = nn.Parameter(torch.zeros(num_proteins))

    def forward(self, protein_embs, meta_emb):
        B = meta_emb.size(0)
        N = self.num_proteins
        meta_token = self.meta_proj(meta_emb).unsqueeze(1)   # (B,1,D)
        protein_tokens = protein_embs.unsqueeze(0).expand(B, -1, -1)  # (B,N,D)
        gamma = self.film_gamma(meta_emb).unsqueeze(1)
        beta = self.film_beta(meta_emb).unsqueeze(1)
        protein_tokens = protein_tokens * gamma + beta
        x = torch.cat([meta_token, protein_tokens], dim=1)  # (B, N+1, D)
        for layer in self.layers:
            x = layer(x)
        protein_out = x[:, 1:, :]  # (B, N, D)
        logits = torch.einsum("bnd,nd->bn", protein_out, self.classifier_weight) + self.classifier_bias
        return logits


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def find_best_threshold(y_true, y_prob, min_recall=0.6):
    best_t = 0.5
    best_score = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        if recall < min_recall:
            continue
        if f1 > best_score:
            best_score = f1
            best_t = t
    return best_t


def compute_metrics(y_true, y_pred):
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
    print(f"Precomputing embeddings for {len(protein_names)} proteins...")
    protein_embs = []
    esm.eval()
    with torch.no_grad():
        for name in protein_names:
            fasta_path = f"sequence/{name}.fasta"
            with open(fasta_path) as f:
                lines = f.readlines()
            seq = "".join([l.strip() for l in lines[1:]])
            tokens = tokenizer(seq, return_tensors="pt", truncation=True, max_length=1024)
            tokens = {k: v.to(device) for k, v in tokens.items()}
            outputs = esm(**tokens)
            hidden = outputs.last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            protein_embs.append(emb.cpu())
    protein_embs = torch.cat(protein_embs, dim=0)
    norm_emb = F.normalize(protein_embs, dim=-1)
    protein_sim = torch.matmul(norm_emb, norm_emb.transpose(0, 1))
    protein_sim = protein_sim.clamp(min=0) / 0.3
    protein_sim = protein_sim.unsqueeze(0).unsqueeze(0)  # (1,1,N,N)
    return protein_embs, protein_sim


# ----------------------------------------------------------------------
# Main experiment for a given subset of proteins
# ----------------------------------------------------------------------
def run_experiment(selected_proteins, df, tokenizer, esm, args):
    """
    Trains and evaluates the model using only `selected_proteins`.
    Returns (avg_auroc, avg_auprc, avg_f1) averaged over proteins.
    """
    n_proteins = len(selected_proteins)
    print(f"\n{'='*60}\nRunning experiment with {n_proteins} proteins\n{'='*60}")

    label_df = df[selected_proteins].copy()
    oof_targets = label_df.values.astype(np.float32)  # shape (n_samples, n_proteins)

    # Precompute embeddings for this subset (ESM is frozen)
    protein_embs, protein_sim = precompute_protein_embeddings(esm, tokenizer, selected_proteins, DEVICE)
    protein_embs = protein_embs.to(DEVICE)
    protein_sim = protein_sim.to(DEVICE)

    # Categorical vocab sizes (global, from full df)
    cat_vocab_sizes = {col: df[col].nunique() for col in CATEGORICAL_COLS}

    # K-Fold setup
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=3407)
    oof_probs = np.zeros((len(df), n_proteins), dtype=np.float32)

    loader_kwargs = {
        'num_workers': args.num_workers,
        'pin_memory': True,
        'persistent_workers': True if args.num_workers > 0 else False,
        'prefetch_factor': 2 if args.num_workers > 0 else None,
    }

    hidden_size = esm.config.hidden_size

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"\n--- Fold {fold+1}/{N_SPLITS} ---")
        train_targets = df.iloc[train_idx][selected_proteins].values
        pos_counts = (train_targets == 1).sum(axis=0)
        neg_counts = (train_targets == 0).sum(axis=0)
        fold_pos_weights = np.maximum(1.0, neg_counts / (pos_counts + 1e-8))
        pos_weight_tensor = torch.tensor(fold_pos_weights, dtype=torch.float32, device=DEVICE)
        # Scale numerical features
        scaler = StandardScaler()
        numerical_train = df.iloc[train_idx][NUMERICAL_COLS].fillna(-1).values
        scaler.fit(numerical_train)

        class SubsetProteinDataset(ProteinDataset):
            def __init__(self, *args, protein_cols=None, **kwargs):
                super().__init__(*args, **kwargs)
                self.protein_cols = protein_cols

            def __getitem__(self, idx):
                row = self.df.iloc[idx]
                categorical = {}
                for col in self.categorical_cols:
                    categorical[col] = torch.tensor(row[col], dtype=torch.long)
                numerical = torch.tensor(self.numerical_data[idx], dtype=torch.float32)
                raw_targets = [row[p] for p in self.protein_cols]
                targets = torch.tensor(raw_targets, dtype=torch.float32)
                mask = (targets != -1).float()
                targets = torch.where(targets == -1, torch.zeros_like(targets), targets)
                return categorical, numerical, targets, mask

        train_ds = SubsetProteinDataset(
            df.iloc[train_idx], CATEGORICAL_COLS, NUMERICAL_COLS, scaler,
            protein_cols=selected_proteins
        )
        val_ds = SubsetProteinDataset(
            df.iloc[val_idx], CATEGORICAL_COLS, NUMERICAL_COLS, scaler,
            protein_cols=selected_proteins
        )

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size // 2, **loader_kwargs)

        # Build models for current fold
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
            protein_dim=hidden_size,
            meta_dim=args.meta_hidden_dim,
            num_proteins=n_proteins,   # dynamic
            num_layers=4,
            num_heads=16,
            dropout=args.dropout
        ).to(DEVICE)

        # Optimizer & scheduler
        optimizer = torch.optim.AdamW([
            {'params': meta_encoder.parameters(), 'lr': args.lr},
            {'params': head.parameters(), 'lr': args.lr}
        ], weight_decay=1e-4, betas=(0.9, 0.999))

        warmup_epochs = 5
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LambdaLR(optimizer, lr_lambda=lambda ep: min(1.0, (ep + 1) / warmup_epochs)),
                CosineAnnealingLR(optimizer, T_max=args.epochs - warmup_epochs, eta_min=2e-4)
            ],
            milestones=[warmup_epochs]
        )

        def masked_bce_loss(logits, targets, mask):
            loss = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=pos_weight_tensor, reduction="none"
            )
            return (loss * mask).sum() / (mask.sum() + 1e-8)

        # Training loop
        scaler_amp = torch.amp.GradScaler('cuda')
        for epoch in range(args.epochs):
            meta_encoder.train()
            head.train()
            total_loss = 0.0
            optimizer.zero_grad()

            for batch_idx, (cat_batch, num_batch, targets, mask) in enumerate(train_loader):
                cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE, non_blocking=True)
                targets = targets.to(DEVICE, non_blocking=True)
                mask = mask.to(DEVICE, non_blocking=True)

                with torch.amp.autocast('cuda'):
                    meta_emb = meta_encoder(cat_batch, num_batch)
                    logits = head(protein_embs, meta_emb)
                    loss = masked_bce_loss(logits, targets, mask)
                    loss = loss / args.accumulation_steps

                scaler_amp.scale(loss).backward()

                if (batch_idx + 1) % args.accumulation_steps == 0:
                    scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(meta_encoder.parameters()) + list(head.parameters()),
                        args.grad_clip
                    )
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                    optimizer.zero_grad()

                total_loss += loss.item() * args.accumulation_steps

            scheduler.step()

            # Validation loss
            meta_encoder.eval()
            head.eval()
            val_loss = 0.0
            with torch.no_grad():
                for cat_batch, num_batch, targets, mask in val_loader:
                    cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                    num_batch = num_batch.to(DEVICE, non_blocking=True)
                    targets = targets.to(DEVICE, non_blocking=True)
                    mask = mask.to(DEVICE, non_blocking=True)
                    with torch.amp.autocast('cuda'):
                        meta_emb = meta_encoder(cat_batch, num_batch)
                        logits = head(protein_embs, meta_emb)
                        loss = masked_bce_loss(logits, targets, mask)
                    val_loss += loss.item()
            print(f"Epoch {epoch+1:3d} | train_loss: {total_loss/len(train_loader):.4f} | val_loss: {val_loss/len(val_loader):.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # Collect OOF predictions for this fold
        meta_encoder.eval()
        head.eval()
        with torch.no_grad():
            start = 0
            for cat_batch, num_batch, targets, mask in val_loader:
                B = targets.size(0)
                cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda'):
                    meta_emb = meta_encoder(cat_batch, num_batch)
                    logits = head(protein_embs, meta_emb)
                    probs = torch.sigmoid(logits).cpu().numpy()
                oof_probs[val_idx[start:start+B]] = probs
                start += B

    # ------------------------------------------------------------------
    # Evaluate per protein and compute averages
    # ------------------------------------------------------------------
    all_metrics = {}
    for i, p in enumerate(selected_proteins):
        probs = oof_probs[:, i]
        targets = oof_targets[:, i]
        valid = targets != -1
        if valid.sum() == 0:
            continue
        t = find_best_threshold(targets[valid], probs[valid])
        preds = (probs[valid] >= t).astype(int)
        metrics = compute_metrics(targets[valid], preds)
        roc = roc_auc_score(targets[valid], probs[valid])
        pr = average_precision_score(targets[valid], probs[valid])
        all_metrics[p] = {'auroc': roc, 'auprc': pr, 'f1': metrics['f1']}

    avg_auroc = np.mean([v['auroc'] for v in all_metrics.values()])
    avg_auprc = np.mean([v['auprc'] for v in all_metrics.values()])
    avg_f1 = np.mean([v['f1'] for v in all_metrics.values()])
    print(f"\nResults for {n_proteins} proteins: AUROC={avg_auroc:.4f}, AUPRC={avg_auprc:.4f}, F1={avg_f1:.4f}")
    return avg_auroc, avg_auprc, avg_f1


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="Datasets/900.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cat_embed_dim", type=int, default=64)
    parser.add_argument("--meta_hidden_dim", type=int, default=480)
    parser.add_argument("--output_dir", type=str, default="./run_classic_uni")
    parser.add_argument("--accumulation_steps", type=int, default=2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--protein_counts", type=str, default="20,40,80,120,178",
                        help="Comma-separated protein subset sizes")
    parser.add_argument("--random_seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load and preprocess the full dataframe once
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

    # Load tokenizer and frozen ESM once
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    for param in esm.parameters():
        param.requires_grad = False
    esm.eval()

    # Parse target protein counts
    protein_counts = [int(x) for x in args.protein_counts.split(",")]

    # Fixed random order for reproducible subsets
    rng = np.random.RandomState(args.random_seed)
    shuffled_proteins = PROTEIN_COLS.copy()
    rng.shuffle(shuffled_proteins)

    results = {"count": [], "auroc": [], "auprc": [], "f1": []}

    for cnt in protein_counts:
        if cnt > len(shuffled_proteins):
            cnt = len(shuffled_proteins)
        subset = shuffled_proteins[:cnt]
        avg_auroc, avg_auprc, avg_f1 = run_experiment(subset, df, tokenizer, esm, args)
        results["count"].append(cnt)
        results["auroc"].append(avg_auroc)
        results["auprc"].append(avg_auprc)
        results["f1"].append(avg_f1)

    # Save results
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(args.output_dir, "protein_count_comparison.csv"), index=False)

    # Plot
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