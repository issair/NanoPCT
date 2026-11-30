import json
import os
import warnings
from collections import defaultdict, Counter
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModel, AutoTokenizer
from scipy.stats import qmc
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import fcluster,inconsistent
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{DEVICE}")

CONFIG = {
    "csv": "Datasets/900.csv",
    "run_dir": "./run5_classic",
    "out_dir": "./run5_classic/interpretability",
    "folds": [1, 2, 3, 7, 8],  
    "batch_size": 32,
    "num_workers": 4,
    "cat_embed_dim": 64,
    "meta_hidden_dim": 480,
    "dropout": 0.1,
    "model_name": "facebook/esm2_t12_35M_UR50D",
    "lhs_samples": 100000,
}

# 定义列名
CATEGORICAL_COLS = ["Subtype", "Surface Modification", "Modification Charge", "Shape"]
NUMERICAL_COLS = ["Size (TEM)", "Size (DLS)", "ZetaPotential",
                  "Incubation NP concentration (v/v)", "Incubation time (h)","PDI"]
META_FEATURE_NAMES = CATEGORICAL_COLS + NUMERICAL_COLS
with open('Datasets/unseen_groups.txt', 'r') as f:
    content = f.read()
    protein_groups = ast.literal_eval(content[content.find('{'):content.rfind('}') + 1])
os.makedirs(CONFIG["out_dir"], exist_ok=True)
reverse_search_dir = os.path.join(CONFIG["out_dir"], "reverse_search_zeroshot")
os.makedirs(reverse_search_dir, exist_ok=True)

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
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        # FFN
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
        fourier_dim = 2 * 4 + 1   # raw + fourier
        self.num_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, cat_embed_dim),
                nn.LayerNorm(cat_embed_dim)
            )
            for _ in range(num_input_dim)
        ])
        self.feature_dim = cat_embed_dim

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
            ClassicAttentionBlock(
                dim=protein_dim,
                heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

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
        meta_token = self.meta_proj(meta_emb).unsqueeze(1)   # (B,1,D)

        # Protein tokens (expand batch dimension)
        protein_tokens = protein_embs.unsqueeze(0).expand(
            B, -1, -1
        )  # (B,N,D)

        # FiLM conditioning
        gamma = self.film_gamma(meta_emb).unsqueeze(1)
        beta = self.film_beta(meta_emb).unsqueeze(1)
        protein_tokens = protein_tokens * gamma + beta

        x = torch.cat([meta_token, protein_tokens], dim=1)  # (B, N+1, D)

        for layer in self.layers:
            x = layer(x)

        protein_out = x[:, 1:, :]  # (B, N, D)

        logits = torch.einsum(
            "bnd,nd->bn",
            protein_out,
            self.classifier_weight
        ) + self.classifier_bias

        return logits


class ProteinDataset(Dataset):
    def __init__(self, df, categorical_cols, numerical_cols, scaler=None):
        self.df = df.reset_index(drop=True)
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        numerical_data = df[numerical_cols].fillna(-1).values
        self.numerical_data = scaler.transform(numerical_data) if scaler else numerical_data

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        categorical = {col: torch.tensor(row[col], dtype=torch.long) for col in self.categorical_cols}
        numerical = torch.tensor(self.numerical_data[idx], dtype=torch.float32)
        raw_targets = [row[p] for p in PROTEIN_COLS]
        targets = torch.tensor(raw_targets, dtype=torch.float32)
        mask = (targets != -1).float()
        targets = torch.where(targets == -1, torch.zeros_like(targets), targets)
        return categorical, numerical, targets, mask

def build_zero_shot_classifier_ridge(
    unseen_embs,
    train_embs,
    train_weight,
    train_bias,
    alpha=1.0,
):
    X_train = train_embs.detach().cpu().numpy()

    W_train = train_weight.detach().cpu().numpy()
    b_train = train_bias.detach().cpu().numpy()

    X_unseen = unseen_embs.detach().cpu().numpy()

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

with open("sequence/unseen_protein.json") as f:
    PROTEIN_COLS = json.load(f)

df = pd.read_csv(CONFIG["csv"])
print(f"{df.shape}")

df["Size (TEM)"] = np.log1p(df["Size (TEM)"])
df["Size (DLS)"] = np.log1p(df["Size (DLS)"])
df["Incubation NP concentration (v/v)"] = np.log1p(df["Incubation NP concentration (v/v)"])

LABEL_MAP = {"0.0": 0, "1.0": 1}

category_maps = {}
for col in CATEGORICAL_COLS:
    df[col] = df[col].fillna("missing").astype("category")
    category_maps[col] = {
        code: cat
        for code, cat in enumerate(df[col].cat.categories)
    }
    df[col] = df[col].cat.codes

for p in PROTEIN_COLS:
    df[p] = df[p].astype(str).str.lower().map(LABEL_MAP).fillna(-1)

cat_vocab_sizes = {col: df[col].nunique() for col in CATEGORICAL_COLS}
print(f"{df.shape}")


def load_fold(fold_path, cat_vocab_sizes, train_protein_cols, unseen_protein_cols,
              train_protein_embs, unseen_protein_embs,
              cat_embed_dim=64, meta_hidden_dim=480, dropout=0.1, hidden=480):
    ckpt = torch.load(fold_path, map_location=DEVICE, weights_only=False)

    meta_encoder = MetaEncoder(
        cat_vocab_sizes, cat_embed_dim=cat_embed_dim,
        num_input_dim=len(NUMERICAL_COLS), meta_hidden_dim=meta_hidden_dim,
        depth=3, heads=8, dropout_rate=dropout
    ).to(DEVICE)
    meta_encoder.load_state_dict(ckpt["meta_encoder"])
    meta_encoder.eval()

    head_train = JointTransformerHead(
        protein_dim=hidden, meta_dim=meta_hidden_dim,
        num_proteins=len(train_protein_cols), num_layers=4, num_heads=16, dropout=dropout
    ).to(DEVICE)
    head_train.load_state_dict(ckpt["head"])
    head_train.eval()

    train_cls_weight = head_train.classifier_weight.detach()
    train_cls_bias = head_train.classifier_bias.detach()

    zs_weight, zs_bias = build_zero_shot_classifier_ridge(
        unseen_protein_embs, train_protein_embs,
        train_cls_weight, train_cls_bias,
        alpha=10
    )

    head_unseen = JointTransformerHead(
        protein_dim=hidden, meta_dim=meta_hidden_dim,
        num_proteins=len(unseen_protein_cols), num_layers=4, num_heads=16, dropout=dropout
    ).to(DEVICE)

    shared_keys = [
        k for k in ckpt["head"]
        if "classifier_weight" not in k
        and "classifier_bias" not in k
        and "protein_graph_emb" not in k
        and "protein_id" not in k
    ]
    shared_state = {k: ckpt["head"][k] for k in shared_keys}
    head_unseen.load_state_dict(shared_state, strict=False)

    with torch.no_grad():
        head_unseen.classifier_weight.copy_(zs_weight)
        head_unseen.classifier_bias.copy_(zs_bias)
        norm_unseen = F.normalize(unseen_protein_embs, dim=-1)

    head_unseen.eval()

    scaler = ckpt.get("scaler")
    if scaler is None or not hasattr(scaler, 'transform'):
        numerical_data = df[NUMERICAL_COLS].fillna(-1).values
        scaler = StandardScaler()
        scaler.fit(numerical_data)

    return meta_encoder, head_unseen, scaler

def load_all_folds(train_protein_embs, unseen_protein_embs):
    models = []
    for fold in CONFIG["folds"]:
        fold_path = os.path.join(CONFIG["run_dir"], f"fold_{fold}.pt")
        meta_encoder, head, scaler = load_fold(
            fold_path, cat_vocab_sizes, TRAIN_PROTEINS, PROTEIN_COLS,
            train_protein_embs, unseen_protein_embs,
            cat_embed_dim=CONFIG["cat_embed_dim"],
            meta_hidden_dim=CONFIG["meta_hidden_dim"],
            dropout=CONFIG["dropout"], hidden=hidden_size
        )
        models.append({"fold": fold, "meta_encoder": meta_encoder, "head": head, "scaler": scaler})
        print(f"Loaded fold {fold}")
    return models

def precompute_protein_embeddings(protein_cols):
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"], local_files_only=True)
    esm = AutoModel.from_pretrained(CONFIG["model_name"], local_files_only=True).to(DEVICE)
    esm.eval()
    embs = []
    with torch.no_grad():
        for i, name in enumerate(protein_cols):
            fasta_path = f"sequence/{name}.fasta"
            if i % 10 == 0:
                print(f"{i+1}/{len(protein_cols)}: {name}")
            with open(fasta_path) as f:
                lines = f.readlines()
            seq = "".join(l.strip() for l in lines[1:])
            tokens = tokenizer(seq, return_tensors="pt", truncation=True, max_length=1024)
            tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
            out = esm(**tokens)
            embs.append(out.last_hidden_state[:, 0, :].cpu())
    embs = torch.cat(embs, dim=0)
    norm_emb = F.normalize(embs, dim=-1)
    sim = torch.matmul(norm_emb, norm_emb.T).clamp(min=0) / 0.3
    sim = sim.unsqueeze(0).unsqueeze(0)
    return embs.to(DEVICE), sim.to(DEVICE)


def generate_lhs_samples(numerical_ranges_dict, n_samples, random_state=42):
    num_features = len(numerical_ranges_dict)
    feature_names = list(numerical_ranges_dict.keys())
    
    sampler = qmc.LatinHypercube(d=num_features, seed=random_state)
    samples = sampler.random(n=n_samples)
    
    num_combinations = []
    for i, feature in enumerate(feature_names):
        values = numerical_ranges_dict[feature]
        indices = np.floor(samples[:, i] * len(values)).astype(int)
        indices = np.clip(indices, 0, len(values) - 1)
        num_combinations.append(values[indices])
    
    combinations = list(zip(*num_combinations))
    return combinations

def analyze_subtype_conditions(
    models,
    protein_embs,
    protein_sim,
    protein_groups,
    dataset_params_path,
    fixed_subtype_code=None,
    top_percentile=5,
    n_steps_numerical=10,
    lhs_n_samples=1000,
    random_state=42,
    uncertainty_weight=2.0
):
    with open(dataset_params_path) as f:
        dataset_params = json.load(f)

    category_maps_local = dataset_params['category_maps']
    numerical_ranges = dataset_params['numerical_ranges']
    scaler_params = dataset_params['scaler']

    categorical_options = {}
    for col in CATEGORICAL_COLS:
        if col == "Subtype" and fixed_subtype_code is not None:
            categorical_options[col] = [fixed_subtype_code]
        else:
            if col in category_maps_local:
                categorical_options[col] = list(range(len(category_maps_local[col])))
            else:
                categorical_options[col] = sorted(df[col].unique())

    LOG_TRANSFORM = {"Size (TEM)", "Size (DLS)",
                     "Incubation NP concentration (v/v)"}
    numerical_ranges_dict = {}
    for col in NUMERICAL_COLS:
        if col not in numerical_ranges:
            valid = df[col].values[df[col].values != -1]
            values = np.percentile(valid, np.linspace(0, 100, n_steps_numerical))
        else:
            mn, mx = numerical_ranges[col]['min'], numerical_ranges[col]['max']
            if col in LOG_TRANSFORM:
                mn, mx = np.log1p(mn), np.log1p(mx)
            values = np.linspace(mn, mx, n_steps_numerical)
        numerical_ranges_dict[col] = values

    protein_name_to_id = {name: idx for idx, name in enumerate(PROTEIN_COLS)}
    group_protein_ids = {
        group: [protein_name_to_id[p] for p in proteins if p in protein_name_to_id]
        for group, proteins in protein_groups.items()
    }
    group_protein_ids = {k: v for k, v in group_protein_ids.items() if v}
    print(f"{len(group_protein_ids)}")

    print(f"LHS:{lhs_n_samples}")
    num_combinations = generate_lhs_samples(
        numerical_ranges_dict, lhs_n_samples, random_state
    )

    np.random.seed(random_state)
    cat_indices = []
    for col in CATEGORICAL_COLS:
        options = categorical_options[col]
        cat_indices.append(np.random.choice(options, size=lhs_n_samples))
    cat_combinations = list(zip(*cat_indices))

    combination_pairs = list(zip(cat_combinations, num_combinations))

    scaler_mean = np.array(scaler_params['mean'])
    scaler_scale = np.array(scaler_params['scale'])

    group_optimal_conditions = {}
    group_bottom_conditions = {}
    all_group_features = defaultdict(list)
    batch_size = 1024

    for group_name, protein_ids in group_protein_ids.items():
        print(f"\ngroup: {group_name} ({len(protein_ids)} proteins)")

        all_scores_mean = []
        all_scores_std = []
        all_scores_combined = []

        for batch_start in range(0, len(combination_pairs), batch_size):
            batch_pairs = combination_pairs[batch_start: batch_start + batch_size]

            cat_dict = {}
            for i, col in enumerate(CATEGORICAL_COLS):
                values = np.array([pair[0][i] for pair in batch_pairs], dtype=np.int64)
                cat_dict[col] = torch.tensor(values, dtype=torch.long, device=DEVICE)

            num_matrix = np.array([pair[1] for pair in batch_pairs], dtype=np.float32)
            num_matrix = (num_matrix - scaler_mean) / scaler_scale
            num_tensor = torch.tensor(num_matrix, dtype=torch.float32, device=DEVICE)

            all_fold_probs = []

            for model in models:
                with torch.no_grad():
                    meta_emb = model["meta_encoder"](cat_dict, num_tensor)
                    logits = model["head"](protein_embs, meta_emb)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    all_fold_probs.append(probs)

            all_fold_probs = np.stack(all_fold_probs, axis=0)

            mean_probs = all_fold_probs.mean(axis=0)  # (batch_size, n_proteins)
            std_probs = all_fold_probs.std(axis=0)    # (batch_size, n_proteins)

            group_mean = mean_probs[:, protein_ids].mean(axis=1)
            group_std = std_probs[:, protein_ids].mean(axis=1)

            # μ - 2σ
            group_combined = group_mean - uncertainty_weight * group_std

            all_scores_mean.extend(group_mean.tolist())
            all_scores_std.extend(group_std.tolist())
            all_scores_combined.extend(group_combined.tolist())

        all_scores_mean = np.array(all_scores_mean)
        all_scores_std = np.array(all_scores_std)
        all_scores_combined = np.array(all_scores_combined)

        top_n = max(1, int(len(all_scores_combined) * top_percentile / 100))
        sorted_idx = np.argsort(all_scores_combined)

        bottom_indices = sorted_idx[:top_n]
        top_indices = sorted_idx[-top_n:]

        print(f"  score (μ-{uncertainty_weight}σ): min={all_scores_combined.min():.4f}, "
              f"mean={all_scores_combined.mean():.4f}, max={all_scores_combined.max():.4f}")
        print(f"  μ: {all_scores_mean.mean():.4f}, mean_σ: {all_scores_std.mean():.4f}")
        print(f"  Top {top_percentile}% ({top_n}个) threshold: {all_scores_combined[top_indices[0]]:.4f}")

        optimal_conditions = {
            'top_mean_score': float(np.mean(all_scores_mean[top_indices])),
            'top_std_score': float(np.mean(all_scores_std[top_indices])),
            'top_combined_score': float(np.mean(all_scores_combined[top_indices])),
            'categorical': {},
            'numerical': {}
        }
        bottom_conditions = {
            'bottom_mean_score': float(np.mean(all_scores_mean[bottom_indices])),
            'bottom_std_score': float(np.mean(all_scores_std[bottom_indices])),
            'bottom_combined_score': float(np.mean(all_scores_combined[bottom_indices])),
            'categorical': {},
            'numerical': {}
        }
        overall_counter = {}
        for i, col in enumerate(CATEGORICAL_COLS):

            reverse_map = {
                v: k for k, v in category_maps_local.get(col, {}).items()
            }

            # Overall
            if col == "Surface Modification":
                all_cat_values = [
                    pair[0][i]
                    for pair in combination_pairs
                    if reverse_map.get(pair[0][i], "") != "missing"
                ]
            else:
                all_cat_values = [
                    pair[0][i]
                    for pair in combination_pairs
                ]

            overall_counter[col] = Counter(all_cat_values)
            if col == "Surface Modification":
                cat_values = [
                    combination_pairs[idx][0][i]
                    for idx in top_indices
                    if reverse_map.get(combination_pairs[idx][0][i], "") != "missing"
                ]
            else:
                cat_values = [
                    combination_pairs[idx][0][i]
                    for idx in top_indices
                ]

            counter = Counter(cat_values)
            reverse_map = {v: k for k, v in category_maps_local.get(col, {}).items()}

            if counter:
                top_freq = counter.most_common(1)[0][1] / top_n
                most_common_val = counter.most_common(1)[0][0]
                overall_freq = overall_counter[col][most_common_val] / len(combination_pairs)
                enrichment = top_freq / overall_freq if overall_freq > 0 else 0

                optimal_conditions['categorical'][col] = {
                    'value': int(most_common_val),
                    'name': reverse_map.get(most_common_val, str(most_common_val)),
                    'enrichment': float(enrichment),
                    'top3': [
                        {'value': int(v),
                         'name': reverse_map.get(v, str(v)),
                         'frequency': float(c / top_n)}
                        for v, c in counter.most_common(3)
                    ]
                }
                top_enrichment = {
                    reverse_map.get(v, str(v)):
                    (c/top_n) /
                    (overall_counter[col][v]/len(combination_pairs))
                    if overall_counter[col][v] > 0 else 0
                    for v, c in counter.items()
                }
                if col == "Surface Modification":
                    bottom_values = [
                        combination_pairs[idx][0][i]
                        for idx in bottom_indices
                        if reverse_map.get(combination_pairs[idx][0][i], "") != "missing"
                    ]
                else:
                    bottom_values = [
                        combination_pairs[idx][0][i]
                        for idx in bottom_indices
                    ]

                bottom_counter = Counter(bottom_values)
                bottom_enrichment = {
                    reverse_map.get(v, str(v)):
                    (c/top_n) /
                    (overall_counter[col][v]/len(combination_pairs))
                    if overall_counter[col][v] > 0 else 0
                    for v, c in bottom_counter.items()
                }
                all_group_features[col].append({
                    "group": group_name,
                    "top_enrichment": top_enrichment,
                    "bottom_enrichment": bottom_enrichment
                })

        LOG_TRANSFORM_DISPLAY = {"Size (TEM)", "Size (DLS)",
                                  "Incubation NP concentration (v/v)"}
        for i, col in enumerate(NUMERICAL_COLS):
            top_values = np.array([
                combination_pairs[idx][1][i]
                for idx in top_indices
            ])
            bottom_values = np.array([
                combination_pairs[idx][1][i]
                for idx in bottom_indices
            ])
            top_display = (
                np.expm1(top_values)
                if col in LOG_TRANSFORM_DISPLAY
                else top_values
            )
            bottom_display = (
                np.expm1(bottom_values)
                if col in LOG_TRANSFORM_DISPLAY
                else bottom_values
            )
            values = numerical_ranges_dict[col]
            display_values = np.expm1(values) if col in LOG_TRANSFORM_DISPLAY else values

            optimal_conditions['numerical'][col] = {
                'mean': float(np.mean(display_values)),
                'std': float(np.std(display_values)),
                'median': float(np.median(display_values)),
                'q25': float(np.percentile(display_values, 25)),
                'q75': float(np.percentile(display_values, 75)),
                'min_in_top': float(np.min(display_values)),
                'max_in_top': float(np.max(display_values))
            }
            bottom_conditions['numerical'][col] = {
                'mean': float(np.mean(bottom_display)),
                'std': float(np.std(bottom_display)),
                'median': float(np.median(bottom_display)),
                'q25': float(np.percentile(bottom_display, 25)),
                'q75': float(np.percentile(bottom_display, 75)),
                'min_in_bottom': float(np.min(bottom_display)),
                'max_in_bottom': float(np.max(bottom_display))
            }
            all_group_features[col].append({
                "group": group_name,
                "top_mean": float(np.mean(top_display)),
                "top_std": float(np.std(top_display)),
                "bottom_mean": float(np.mean(bottom_display)),
                "bottom_std": float(np.std(bottom_display))
            })

        group_optimal_conditions[group_name] = optimal_conditions
        group_bottom_conditions[group_name] = bottom_conditions
    return group_optimal_conditions, group_bottom_conditions, dict(all_group_features)

def plot_categorical_clustermap(
    all_group_features,
    save_path
):

    cat_features = [
        f for f in CATEGORICAL_COLS
        if f in all_group_features and f != "Subtype"
    ]

    groups = sorted(
        set(
            item["group"]
            for feature in cat_features
            for item in all_group_features[feature]
        )
    )

    feature_labels = []
    matrices = []

    for feature in cat_features:

        categories = sorted(
            set(
                cat
                for item in all_group_features[feature]
                for cat in item["top_enrichment"]
            )
        )

        for cat in categories:

            col_values = []

            for group in groups:

                matched = next(
                    item
                    for item in all_group_features[feature]
                    if item["group"] == group
                )

                top = matched["top_enrichment"].get(
                    cat,
                    1e-6
                )

                bottom = matched["bottom_enrichment"].get(
                    cat,
                    1e-6
                )

                score = np.log2(
                    (top + 1e-6)
                    /
                    (bottom + 1e-6)
                )

                col_values.append(score)

            matrices.append(col_values)

            feature_labels.append(
                f"{feature}\n{cat}"
            )

    matrix = np.array(matrices).T

    vmax = np.abs(matrix).max()

    heatmap_df = pd.DataFrame(
        matrix,
        index=groups,
        columns=feature_labels
    )

    fig_width = max(
        16,
        len(feature_labels) * 0.45
    )

    fig_height = max(
        8,
        len(groups) * 0.6
    )

    g = sns.clustermap(
        heatmap_df,

        row_cluster=True,
        col_cluster=True,

        method="ward",
        metric="euclidean",

        cmap="RdBu_r",
        center=0,

        vmin=-vmax,
        vmax=vmax,

        figsize=(
            fig_width,
            fig_height
        ),

        dendrogram_ratio=(0.05,0.25),

        cbar_kws={
            "label": "log₂(top/bottom enrichment)",
            "shrink": 0.8
        },

        cbar_pos=(
            1.02,
            0.25,
            0.03,
            0.5
        )
    )

    # g.ax_heatmap.set_xlabel(
    #     "Categorical Factors",
    #     fontsize=12,
    #     fontweight="bold"
    # )

    # g.ax_heatmap.set_ylabel(
    #     "Protein Functional Groups",
    #     fontsize=12,
    #     fontweight="bold"
    # )

    g.ax_heatmap.set_xticklabels(
        g.ax_heatmap.get_xticklabels(),
        rotation=90,
        fontsize=9
    )

    g.ax_heatmap.set_yticklabels(
        g.ax_heatmap.get_yticklabels(),
        rotation=0,
        fontsize=10
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    ordered_groups = [
        heatmap_df.index[i]
        for i in g.dendrogram_row.reordered_ind
    ]

    clusters = fcluster(
        g.dendrogram_row.linkage,
        t=4,
        criterion="maxclust"
    )

    cluster_df = pd.DataFrame({
        "Protein_Group": ordered_groups,
        "Cluster": clusters
    })

    cluster_df.to_csv(
        save_path.replace(
            ".png",
            "_zeroshot.csv"
        ),
        index=False
    )

    plt.close()

def plot_numerical_clustermap(
    all_group_features,
    save_path
):

    num_features = [
        f for f in NUMERICAL_COLS
        if f in all_group_features
    ]
    short_names = [name.replace("Incubation NP concentration", "NP conc.")
                     .replace("(v/v)", "").replace("(h)", "").strip()
                   for name in num_features]
    groups = sorted(
        set(
            item["group"]
            for feature in num_features
            for item in all_group_features[feature]
        )
    )

    matrix = np.zeros(
        (
            len(groups),
            len(num_features)
        )
    )

    for f_idx, feature in enumerate(
        num_features
    ):

        for item in all_group_features[feature]:

            g_idx = groups.index(
                item["group"]
            )

            pooled_std = np.sqrt(
                (
                    item["top_std"] ** 2
                    +
                    item["bottom_std"] ** 2
                ) / 2
            )

            if pooled_std < 1e-8:
                effect = 0
            else:
                effect = (
                    item["top_mean"]
                    -
                    item["bottom_mean"]
                ) / pooled_std

            matrix[g_idx, f_idx] = effect

    vmax = np.abs(matrix).max()

    heatmap_df = pd.DataFrame(
        matrix,
        index=groups,
        columns=num_features
    )

    fig_width = max(
        10,
        len(num_features) * 1.5
    )

    fig_height = max(
        8,
        len(groups) * 0.6
    )

    g = sns.clustermap(
        heatmap_df,

        row_cluster=True,
        col_cluster=True,

        method="ward",
        metric="euclidean",

        cmap="RdBu_r",
        center=0,

        vmin=-vmax,
        vmax=vmax,

        figsize=(
            fig_width,
            fig_height
        ),

        dendrogram_ratio=(0.10,0.10),

        cbar_kws={
            "label": "Cohen's d effect size",
            "shrink": 0.8
        },

        cbar_pos=(
            1.02,
            0.25,
            0.03,
            0.5
        )
    )

    col_order = [heatmap_df.columns[i] for i in g.dendrogram_col.reordered_ind]
    ordered_short_names = [short_names[list(num_features).index(col)] for col in col_order]
    
    g.ax_heatmap.set_xticklabels(
        ordered_short_names,  # short_names
        rotation=45,
        ha="right",
        fontsize=10
    )

    g.ax_heatmap.set_yticklabels(
        g.ax_heatmap.get_yticklabels(),
        rotation=0,
        fontsize=10
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    ordered_groups = [
        heatmap_df.index[i]
        for i in g.dendrogram_row.reordered_ind
    ]

    clusters = fcluster(
        g.dendrogram_row.linkage,
        t=1.15,
        criterion="inconsistent"
    )

    cluster_df = pd.DataFrame({
        "Protein_Group": ordered_groups,
        "Cluster": clusters
    })

    cluster_df.to_csv(
        save_path.replace(
            ".png",
            "_zeroshot.csv"
        ),
        index=False
    )

    plt.close()

if __name__ == "__main__":
    esm_model = AutoModel.from_pretrained(CONFIG["model_name"])
    hidden_size = esm_model.config.hidden_size
    with open("sequence/selected_protein.json") as f:
        TRAIN_PROTEINS = json.load(f)

    train_protein_embs, _ = precompute_protein_embeddings(TRAIN_PROTEINS)
    unseen_protein_embs, unseen_protein_sim = precompute_protein_embeddings(PROTEIN_COLS)
    models = load_all_folds(train_protein_embs, unseen_protein_embs)
    print(f" {len(models)} folds")

    scaler = models[0]["scaler"]
    protein_embs, protein_sim = precompute_protein_embeddings(PROTEIN_COLS)
    
    subtype_map = category_maps.get("Subtype", {})
    unique_subtypes = [name for name in subtype_map.values() if name != "missing"]

    overall_top_conds, overall_bottom_conds, overall_features = analyze_subtype_conditions(
        models=models,
        protein_embs=protein_embs,
        protein_sim=protein_sim,
        protein_groups=protein_groups,
        dataset_params_path="Datasets/data_config.json",
        fixed_subtype_code=None,
        top_percentile=5,
        n_steps_numerical=20,
        lhs_n_samples=CONFIG["lhs_samples"],
        random_state=42,
        uncertainty_weight=2.0
    )
    
    all_results = {
        "top_conditions": overall_top_conds,
        "bottom_conditions": overall_bottom_conds,
        "group_features": overall_features
    }

    cat_save_path = os.path.join(reverse_search_dir, "categorical_clustermap_215.png")
    num_save_path = os.path.join(reverse_search_dir, "numerical_clustermap_215.png")
    plot_categorical_clustermap(overall_features, cat_save_path)
    plot_numerical_clustermap(overall_features, num_save_path)
    
    final_path = os.path.join(reverse_search_dir, "optimal_conditions_215.json")
    with open(final_path, 'w') as f:
        json.dump(all_results, f, indent=2)