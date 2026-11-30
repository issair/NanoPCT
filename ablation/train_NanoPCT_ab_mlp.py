'''train NanoPCT ablation mlp'''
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
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
import os
import json
import pickle
from torch.utils.checkpoint import checkpoint
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SPLITS = 10

# Load protein list from JSON
with open("sequence/selected_protein.json", "r") as f:
    PROTEIN_COLS = json.load(f)

CATEGORICAL_COLS = [
    "Subtype", "Surface Modification", "Modification Charge", "Shape"
]

NUMERICAL_COLS = [
    "Size (TEM)", "Size (DLS)", "ZetaPotential", 
    "Incubation NP concentration (v/v)", "Incubation time (h)","PDI"
]

META_COLS = CATEGORICAL_COLS + NUMERICAL_COLS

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

        # categorical
        categorical = {}
        for col in self.categorical_cols:
            categorical[col] = torch.tensor(
                row[col], dtype=torch.long
            )

        # numerical
        numerical = torch.tensor(
            self.numerical_data[idx],
            dtype=torch.float32
        )

        raw_targets = [row[p] for p in PROTEIN_COLS]
        targets = torch.tensor(raw_targets, dtype=torch.float32)

        mask = (targets != -1).float()

        targets = torch.where(
            targets == -1,
            torch.zeros_like(targets),
            targets
        )

        return categorical, numerical, targets, mask

class FourierEncoding(nn.Module):
    def __init__(self, num_features, num_frequencies=4):
        super().__init__()
        self.num_features = num_features
        self.num_frequencies = num_frequencies
        self.register_buffer('freq_bands', 2 ** torch.arange(num_frequencies).float())

    def forward(self, x):
        # x: (B, num_features)
        B, N = x.shape
        x = x.unsqueeze(-1)  # (B, N, 1)
        angles = x * self.freq_bands  # (B, N, F)
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        out = torch.cat([sin, cos], dim=-1)  # (B, N, 2F)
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
        # x: (B, N, D)
        weights = self.attn(x)  # (B, N, 1)
        weights = torch.softmax(weights, dim=1)
        pooled = (weights * x).sum(dim=1)
        return pooled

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
        fourier_dim = 2 * 4 + 1   # raw + fourier
        self.num_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, cat_embed_dim),
                nn.LayerNorm(cat_embed_dim)
            )
            for _ in range(num_input_dim)
        ])
        self.feature_dim = cat_embed_dim

        # Use TransformerBlock (defined in previous code)
        self.transformer = nn.ModuleList([
            TransformerBlock(
                self.feature_dim,
                heads,
                dropout_rate
            )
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
        cat_tokens = [
            self.cat_embeddings[col](cat_dict[col])
            for col in cat_dict
        ]
        cat_tokens = torch.stack(cat_tokens, dim=1)

        fourier = self.fourier(num_tensor)  # (B, N, 2F)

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

class JointMLPHead(nn.Module):
    """
    Ablation version: Replace Transformer layers with MLP
    Architecture: meta_token + protein_tokens pass through MLP layers, 
    each layer preserves the meta token
    Note: No residual connections used
    """
    def __init__(
        self,
        protein_dim,
        meta_dim,
        num_proteins,
        mlp_hidden_dims=[1024, 512, 256],  # MLP hidden layer dimensions
        dropout=0.1
    ):
        super().__init__()

        self.num_proteins = num_proteins
        self.protein_dim = protein_dim

        # FiLM conditioning (retained)
        self.film_gamma = nn.Linear(meta_dim, protein_dim)
        self.film_beta = nn.Linear(meta_dim, protein_dim)

        self.meta_proj = nn.Linear(meta_dim, protein_dim)

        # Build layer-wise MLP, each layer maintains (meta_token + protein_tokens) structure
        # Each layer: apply same transformation independently to each token
        self.mlp_layers = nn.ModuleList()
        prev_dim = protein_dim
        
        for hidden_dim in mlp_hidden_dims:
            layer = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.mlp_layers.append(layer)
            prev_dim = hidden_dim
        
        # Final layer outputs protein_dim (for classifier)
        self.final_proj = nn.Sequential(
            nn.Linear(prev_dim, protein_dim),
            nn.LayerNorm(protein_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Classifier weights and biases (preserve original architecture)
        self.classifier_weight = nn.Parameter(
            torch.randn(num_proteins, protein_dim) * 0.02
        )

        self.classifier_bias = nn.Parameter(
            torch.zeros(num_proteins)
        )

    def forward(
        self,
        protein_embs,
        meta_emb
    ):
        B = meta_emb.size(0)
        N = self.num_proteins

        # Meta token projection
        meta_token = self.meta_proj(meta_emb).unsqueeze(1)   # (B, 1, D)
        
        # Protein tokens (expand batch dimension)
        protein_tokens = protein_embs.unsqueeze(0).expand(
            B, -1, -1
        )  # (B, N, D)

        # FiLM conditioning
        gamma = self.film_gamma(meta_emb).unsqueeze(1)
        beta = self.film_beta(meta_emb).unsqueeze(1)
        protein_tokens = protein_tokens * gamma + beta

        # Concatenate meta_token and protein_tokens, pass through MLP layers together
        x = torch.cat([meta_token, protein_tokens], dim=1)  # (B, N+1, D)
        
        # Pass through MLP layers sequentially, each layer processes each token independently
        # Maintain (B, N+1, D_hidden) structure, meta token always at first position
        for layer in self.mlp_layers:
            x = layer(x)  # (B, N+1, hidden_dim)
        
        # Final projection to protein_dim
        x = self.final_proj(x)  # (B, N+1, protein_dim)
        
        # Separate protein tokens (remove meta token)
        protein_out = x[:, 1:, :]  # (B, N, protein_dim)

        # Linear classifier
        logits = torch.einsum(
            "bnd,nd->bn",
            protein_out,
            self.classifier_weight
        ) + self.classifier_bias

        return logits

# Keep original BiasMultiheadAttention and TransformerBlock (MetaEncoder still uses them)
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

        if metric == "f1":
            score = f1
        else: 
            score = (tp + tn) / (tp + tn + fp + fn)
        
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

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def precompute_protein_embeddings(esm, tokenizer, protein_names, device):
    """Precompute all protein ESM embeddings - ESM is frozen and only needs to be computed once."""
    print("Precomputing protein embeddings...")
    protein_embs = []
    all_tokens = []
    
    # Ensure ESM is in evaluation mode
    esm.eval()
    
    for name in protein_names:
        fasta_path = f"sequence/{name}.fasta"
        with open(fasta_path) as f:
            lines = f.readlines()
        seq = "".join([l.strip() for l in lines[1:]])
        
        tokens = tokenizer(
            seq,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )
        tokens = {k: v.to(device) for k, v in tokens.items()}
        all_tokens.append(tokens)
    
    # Batch compute embeddings, no gradient needed
    with torch.no_grad():
        for tokens in all_tokens:
            outputs = esm(**tokens)
            hidden = outputs.last_hidden_state
            attention_mask = tokens["attention_mask"]
            mask = attention_mask.unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            protein_embs.append(emb.cpu())  # Keep on CPU to save GPU memory
    
    # Compute similarity matrix
    protein_embs = torch.cat(protein_embs, dim=0)
    norm_emb = F.normalize(protein_embs, dim=-1)
    protein_sim = torch.matmul(norm_emb, norm_emb.transpose(0, 1))
    protein_sim = protein_sim.clamp(min=0) / 0.3
    protein_sim = protein_sim.unsqueeze(0).unsqueeze(0)
    
    print(f"Protein embeddings shape: {protein_embs.shape}")
    return protein_embs, protein_sim

def main():
    global PROTEIN_COLS

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="Datasets/900.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cat_embed_dim", type=int, default=64)
    parser.add_argument("--meta_hidden_dim", type=int, default=480)
    parser.add_argument("--output_dir", type=str, default="./run5_1mlp")  # Modified output directory
    parser.add_argument("--accumulation_steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--mlp_hidden_dims", type=str, default="1024,512,256", 
                        help="MLP hidden layer dimensions, comma separated")  # New parameter
    args = parser.parse_args()

    # Parse MLP hidden layer dimensions
    mlp_hidden_dims = [int(dim) for dim in args.mlp_hidden_dims.split(",")]

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv)

    df["Size (TEM)"] = np.log1p(df["Size (TEM)"])
    df["Size (DLS)"] = np.log1p(df["Size (DLS)"])
    df["Incubation NP concentration (v/v)"] = np.log1p(
        df["Incubation NP concentration (v/v)"]
    )

    # categorical encoding
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("missing")
        df[col] = df[col].astype("category").cat.codes

    LABEL_MAP = {"0.0": 0, "1.0": 1}

    for p in PROTEIN_COLS:
        df[p] = df[p].astype(str).str.lower().map(LABEL_MAP)
        df[p] = df[p].fillna(-1)

    cat_vocab_sizes = {col: df[col].nunique() for col in CATEGORICAL_COLS}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    esm = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    
    # Freeze all ESM parameters
    print("Freezing ESM model...")
    for param in esm.parameters():
        param.requires_grad = False
    # Set ESM to evaluation mode
    esm.eval()

    hidden = esm.config.hidden_size

    # Precompute protein embeddings
    protein_embs, protein_sim = precompute_protein_embeddings(esm, tokenizer, PROTEIN_COLS, DEVICE)
    protein_embs = protein_embs.to(DEVICE)
    protein_sim = protein_sim.to(DEVICE)
    print("Protein sequences loaded.")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=3407)

    oof_probs = np.zeros((len(df), len(PROTEIN_COLS)), dtype=np.float32)
    oof_targets = df[PROTEIN_COLS].values.copy()

    # Optimized DataLoader settings
    loader_kwargs = {
        'num_workers': args.num_workers,
        'pin_memory': True,
        'persistent_workers': True if args.num_workers > 0 else False,
        'prefetch_factor': 2 if args.num_workers > 0 else None
    }

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"\n===== Fold {fold+1} =====")
        train_targets = df.iloc[train_idx][PROTEIN_COLS].values
        pos_counts = (train_targets == 1).sum(axis=0)
        neg_counts = (train_targets == 0).sum(axis=0)
        fold_pos_weights = np.maximum(1.0, neg_counts / (pos_counts + 1e-8))
        pos_weight_tensor = torch.tensor(fold_pos_weights, dtype=torch.float32, device=DEVICE)
        sklearn_scaler = StandardScaler()
        numerical_train = df.iloc[train_idx][NUMERICAL_COLS].fillna(-1).values
        sklearn_scaler.fit(numerical_train)

        train_ds = ProteinDataset(
            df.iloc[train_idx],
            CATEGORICAL_COLS,
            NUMERICAL_COLS,
            sklearn_scaler
        )

        val_ds = ProteinDataset(
            df.iloc[val_idx],
            CATEGORICAL_COLS,
            NUMERICAL_COLS,
            sklearn_scaler
        )

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size // 2, **loader_kwargs)

        meta_encoder = MetaEncoder(
            cat_vocab_sizes,
            cat_embed_dim=args.cat_embed_dim,
            num_input_dim=len(NUMERICAL_COLS),
            meta_hidden_dim=args.meta_hidden_dim,
            depth=3,
            heads=8,
            dropout_rate=args.dropout
        ).to(DEVICE)

        # ============================================
        # Modified: Use JointMLPHead instead of JointTransformerHead
        # ============================================
        head = JointMLPHead(
            protein_dim=hidden,
            meta_dim=args.meta_hidden_dim,
            num_proteins=len(PROTEIN_COLS),
            mlp_hidden_dims=mlp_hidden_dims,  # Use configurable hidden layer dimensions
            dropout=args.dropout
        ).to(DEVICE)

        # Optimizer only includes trainable parameters (meta_encoder and head)
        optimizer = torch.optim.AdamW([
            {'params': meta_encoder.parameters(), 'lr': args.lr},
            {'params': head.parameters(), 'lr': args.lr}
        ], weight_decay=1e-4, betas=(0.9, 0.999))
        
        # Warmup + Cosine combination
        warmup_epochs = 5
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / warmup_epochs)),
                CosineAnnealingLR(optimizer, T_max=args.epochs - warmup_epochs, eta_min=2e-4)
            ],
            milestones=[warmup_epochs]
        )

        def masked_bce_loss(logits, targets, mask):
            loss = F.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=pos_weight_tensor,
                reduction="none"
            )
            return (loss * mask).sum() / (mask.sum() + 1e-8)

        # =========================
        # Training
        # =========================
        amp_scaler = torch.amp.GradScaler('cuda')
        
        for epoch in range(args.epochs):
            meta_encoder.train()
            head.train()
            # ESM remains in evaluation mode

            total_loss = 0
            optimizer.zero_grad()
            
            for batch_idx, (cat_batch, num_batch, targets, mask) in enumerate(train_loader):
                
                # Move data to GPU
                cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                num_batch = num_batch.to(DEVICE, non_blocking=True)
                targets = targets.to(DEVICE, non_blocking=True)
                mask = mask.to(DEVICE, non_blocking=True)
                
                # Use automatic mixed precision
                with torch.amp.autocast('cuda'):
                    meta_emb = meta_encoder(cat_batch, num_batch)
                    # Use precomputed protein_embs
                    logits = head(protein_embs, meta_emb)
                    
                    logits = logits
                    loss = masked_bce_loss(logits, targets, mask)
                    loss = loss / args.accumulation_steps

                amp_scaler.scale(loss).backward()

                if (batch_idx + 1) % args.accumulation_steps == 0:
                    amp_scaler.unscale_(optimizer)
                    
                    # Gradient clipping - only for trainable parameters
                    torch.nn.utils.clip_grad_norm_(
                        list(meta_encoder.parameters()) + 
                        list(head.parameters()), 
                        args.grad_clip
                    )
                    
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    optimizer.zero_grad()

                total_loss += loss.item() * args.accumulation_steps

            scheduler.step()
            # ===== Validation =====
            meta_encoder.eval()
            head.eval()

            val_loss = 0
            val_batches = 0
            with torch.no_grad():
                for cat_batch, num_batch, targets, mask in val_loader:
                    # Move data to GPU
                    cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                    num_batch = num_batch.to(DEVICE, non_blocking=True)
                    targets = targets.to(DEVICE, non_blocking=True)
                    mask = mask.to(DEVICE, non_blocking=True)
                    
                    # Use automatic mixed precision
                    with torch.amp.autocast('cuda'):
                        meta_emb = meta_encoder(cat_batch, num_batch)
                        logits = head(protein_embs, meta_emb)
                        logits = logits
                        loss = masked_bce_loss(logits, targets, mask)
                    
                    val_loss += loss.item()
                    val_batches += 1

            print(f"Epoch {epoch+1:3d} |train_loss: {total_loss / len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # =========================
        # Validation
        # =========================
        meta_encoder.eval()
        head.eval()

        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                start = 0
                for cat_batch, num_batch, targets, mask in val_loader:
                    B = targets.size(0)
                    
                    cat_batch = {k: v.to(DEVICE, non_blocking=True) for k, v in cat_batch.items()}
                    num_batch = num_batch.to(DEVICE, non_blocking=True)
                    
                    meta_emb = meta_encoder(cat_batch, num_batch)
                    logits = head(protein_embs, meta_emb)
                    logits = logits
                    
                    probs = torch.sigmoid(logits).cpu().numpy()
                    oof_probs[val_idx[start:start+B]] = probs
                    start += B
        
        # Save model with MLP configuration
        save_path = os.path.join(args.output_dir, f"fold_{fold}.pt")
        torch.save({
            "meta_encoder": meta_encoder.state_dict(),
            "head": head.state_dict(),
            "scaler": sklearn_scaler,
            "cat_vocab_sizes": cat_vocab_sizes,
            "protein_cols": PROTEIN_COLS,
            "mlp_hidden_dims": mlp_hidden_dims,  # Save MLP configuration
            "model_type": "mlp_ablation"  # Mark as ablation model
        }, save_path)

    # OOF Results
    result_file_path = os.path.join(args.output_dir, "result.txt")
    with open(result_file_path, "w") as result_file:
        result_file.write("================ OOF Results (MLP Ablation) ================\n\n")

        thresholds = {}
        all_metrics = {}
        for i, p in enumerate(PROTEIN_COLS):
            probs = oof_probs[:, i]
            targets = oof_targets[:, i]

            valid_mask = targets != -1
            if valid_mask.sum() == 0:
                continue

            t, _ = find_best_threshold(targets[valid_mask], probs[valid_mask])
            thresholds[p] = float(t)

            preds = (probs[valid_mask] >= t).astype(int)
            y_true = targets[valid_mask]
            y_pred = preds
            y_prob = probs[valid_mask]

            metrics = compute_metrics(y_true, y_pred)
            roc = roc_auc_score(y_true, y_prob)
            pr = average_precision_score(y_true, y_prob)
            all_metrics[p] = {
                'threshold': t,
                'auroc': roc,
                'auprc': pr,
                **metrics
            }
            result_file.write(f"\n🧬 {p}\n")
            result_file.write(f"Optimal threshold: {t:.2f}\n")
            result_file.write(f"AUROC: {roc:.4f}\n")
            result_file.write(f"AUPRC: {pr:.4f}\n")
            for k, v in metrics.items():
                result_file.write(f"{k}: {v:.4f}\n")
        avg_auroc = np.mean([m['auroc'] for m in all_metrics.values()])
        avg_auprc = np.mean([m['auprc'] for m in all_metrics.values()])
        avg_f1 = np.mean([m['f1'] for m in all_metrics.values()])
        
        result_file.write("\n" + "="*40 + "\n")
        result_file.write("Average Metrics:\n")
        result_file.write(f"Average AUROC: {avg_auroc:.4f}\n")
        result_file.write(f"Average AUPRC: {avg_auprc:.4f}\n")
        result_file.write(f"Average F1: {avg_f1:.4f}\n")
        with open(os.path.join(args.output_dir, "oof_thresholds.json"), "w") as f:
            json.dump(thresholds, f, indent=2)

    print(f"\n✅ Cross-validation completed. Results saved to {args.output_dir}/")

if __name__ == "__main__":
    main()