# NanoPCT

**Reformulating Protein Corona Prediction as Universal Protein-conditioned Learning**

---

## 📖 Overview

NanoPCT reformulates protein corona prediction from independent protein-specific prediction tasks into a unified protein-conditioned learning problem. By integrating nanoparticle physicochemical properties with protein sequence representations derived from protein language models, NanoPCT enables universal prediction, zero-shot generalization to unseen proteins, functional-group-level transfer, and interpretable inverse nanoparticle design.

The repository is organized into several experimental modules supporting:

- **Universal protein-conditioned learning** — a unified model for predicting nanoparticle–protein interactions across observed proteins and zero-shot generalization to unseen proteins.
- **Ablation studies** — systematic investigation of protein conditioning mechanisms and feature interaction strategies.
- **Functional-group-level transfer** — evaluation of biological generalization across held-out protein functional groups.
- **Inverse nanoparticle design** — in silico identification of nanoparticle physicochemical properties associated with desired protein adsorption preferences.

---

## 🖥️ Online Demo

An interactive online demo for **NanoPCT** is available on Huggingface. It will allow you to explore and test the model interactively in your browser—including predicting nanoparticle–protein corona adsorption, running zero-shot queries on unseen proteins.

👉 [Try the online demo](<[DEMO_URL](https://huggingface.co/spaces/Xinhe123456/NanoPCT)>)

---

## 📦 Data Availability

The processed datasets and associated data files will be released as assets under the GitHub **Releases** page

---

## 🧩 Experimental Modules

| Experiment / Task | Training / Execution Script(s) | Evaluation Script(s) | Dependency / Execution Order |
|---|---|---|---|
| **Universal Learning** | `train_NanoPCT_unilearn.py` | — | Standalone |
| **ML Universal Learning** | `train_lgbm_unilearn.py` / `train_xgboost_unilearn.py` | — | Standalone |
| **NanoPCT Training & Zero-Shot Eval** | `train_NanoPCT.py` | `eval_NanoPCT.py` | Run `train_*.py` first, then `eval_NanoPCT.py` |
| **Ablation Studies** | `ablation/train_NanoPCT_ab_*.py` | `ablation/eval_NanoPCT_ab_*.py` | Run each `train_*` script before its matching `eval_*` script |
| **Functional-Group-Level Transfer** | `train_eval_NanoPCT_groupsplit.py` | *(Included in script)* | Standalone (runs training & evaluation together) |
| **Inverse Design (Observed Proteins)** | `inverse_design_seen178.py` | — | Standalone (uses pretrained/saved checkpoints or data) |
| **Inverse Design (Unseen Proteins)** | `inverse_design_unseen215.py` | — | Standalone (uses pretrained/saved checkpoints or data) |

---

## 📂 Repository Structure

```text
NanoPCT_code/
│
├── ablation/                         # Independent ablation experiments (Train -> Eval per variant)
│   ├── train_NanoPCT_ab_wofilm.py
│   ├── train_NanoPCT_ab_crsattn.py
│   ├── train_NanoPCT_ab_directaddition.py
│   ├── train_NanoPCT_ab_mlp.py
│   ├── train_NanoPCT_ab_frozenIDemb.py
│   ├── train_NanoPCT_ab_trainableIDemb.py
│   └── eval_NanoPCT_ab_*.py          # Corresponding evaluation scripts
│
├── Datasets/                         # Processed datasets and input files
│
├── sequence/                         # Protein FASTA sequences and seen/unseen split files
│
├── visualization/                    # Visualization scripts (embedding clustering & ridge reconstruction)
│
├── train_NanoPCT.py                  # Main NanoPCT training script
├── eval_NanoPCT.py                   # Evaluation script for trained NanoPCT models (seen & zero-shot)
├── train_NanoPCT_unilearn.py         # Universal protein-conditioned learning training script
├── train_eval_NanoPCT_groupsplit.py  # Standalone functional-group-level zero-shot train & eval
├── inverse_design_seen178.py         # Standalone inverse design for observed proteins
├── inverse_design_unseen215.py       # Standalone inverse design for zero-shot proteins
├── train_lgbm_unilearn.py            # Standalone LightGBM universal learning baseline
├── train_xgboost_unilearn.py         # Standalone XGBoost universal learning baseline
└── requirements.txt                  # Python dependencies

```

---

## ⚙️ Setup

### 1. Requirements

The code was tested with Python 3.x and PyTorch-based environments. Required Python packages are listed in `requirements.txt`.

Install dependencies using:

```bash
conda create --name <env> --file requirements.txt

```

### 2. Protein Sequence Representations

Protein sequence representations are generated using pretrained [ESM-2](https://huggingface.co/facebook/esm2_t12_35M_UR50D) protein language model embeddings.

Pretrained weights will be downloaded automatically when running the scripts if not already cached locally (an active internet connection is required on first run).

---

## 🚀 Usage

Each subsection below corresponds to an **independent experiment** and can be run separately from the repository root.

### 1. Universal Learning

Run the standalone universal learning training script:

```bash
python train_NanoPCT_unilearn.py

```

---

### 2. Machine Learning Universal Learning Baselines

Run standalone tree-based universal learning baselines for comparison:

* **LightGBM:**

```bash
python train_lgbm_unilearn.py

```

* **XGBoost:**

```bash
python train_xgboost_unilearn.py

```

---

### 3. NanoPCT Training & Zero-Shot Evaluation

This experiment trains NanoPCT and evaluates both seen proteins and zero-shot generalization to unseen proteins. Follow the **Train → Eval** order:

**Step A — Train the model:**

```bash
python train_NanoPCT.py

```

**Step B — Evaluate the trained model (seen & unseen zero-shot proteins):**

```bash
python eval_NanoPCT.py

```

---

### 4. Ablation Studies

Ablation experiments systematically investigate the contributions of different conditioning mechanisms, feature interaction strategies, and protein representations. Each variant is independent and follows a **Train → Eval** order:

| Variant | Training Script | Evaluation Script |
| --- | --- | --- |
| Without FiLM conditioning | `ablation/train_NanoPCT_ab_wofilm.py` | `ablation/eval_NanoPCT_ab_wofilm.py` |
| Cross-attention replacement | `ablation/train_NanoPCT_ab_crsattn.py` | `ablation/eval_NanoPCT_ab_crsattn.py` |
| Direct vector addition | `ablation/train_NanoPCT_ab_directaddition.py` | `ablation/eval_NanoPCT_ab_directaddition.py` |
| MLP interaction module | `ablation/train_NanoPCT_ab_mlp.py` | `ablation/eval_NanoPCT_ab_mlp.py` |
| Frozen protein ID embedding | `ablation/train_NanoPCT_ab_frozenIDemb.py` | `ablation/eval_NanoPCT_ab_frozenIDemb.py` |
| Trainable protein ID embedding | `ablation/train_NanoPCT_ab_trainableIDemb.py` | `ablation/eval_NanoPCT_ab_trainableIDemb.py` |

**Example (running the w/o FiLM ablation from the repository root):**

```bash
# 1. Train
python ablation/train_NanoPCT_ab_wofilm.py

# 2. Evaluate
python ablation/eval_NanoPCT_ab_wofilm.py

```

---

### 5. Functional-Group-Level Transfer

To investigate biological transferability across unseen protein functional groups, run the standalone script (which includes both training and evaluation):

```bash
python train_eval_NanoPCT_groupsplit.py

```

---

### 6. Inverse Nanoparticle Design

Run standalone inverse nanoparticle design scripts to explore physicochemical properties associated with desired protein adsorption preferences:

* **Observed proteins:**

```bash
python inverse_design_seen178.py

```

* **Unseen proteins (zero-shot setting):**

```bash
python inverse_design_unseen215.py

```

---

## 📜 License

### Code

The original code in this repository is released under the **MIT License**. See [LICENSE](LICENSE) for the full text.

---

## 📚 Citation

If you use NanoPCT in your research, please cite our paper and ESM-2:

```bibtex
% our paper:
@article {Wu2026.10.09.752255,
	author = {Wu, Xinhe and Wang, Chen and Jin, Yadong and Zhao, Yuliang and Tang, Huan},
	title = {Reformulating Protein Corona Prediction as Universal Protein-conditioned Learning},
	elocation-id = {2026.10.09.752255},
	year = {2026},
	doi = {10.64898/2026.10.09.752255},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2026/10/12/2026.10.09.752255},
	eprint = {https://www.biorxiv.org/content/early/2026/10/12/2026.10.09.752255.full.pdf},
	journal = {bioRxiv}
}

% ESM-2:
@article{doi:10.1126/science.ade2574,
    author = {Zeming Lin  and Halil Akin  and Roshan Rao  and Brian Hie  and Zhongkai Zhu  and Wenting Lu  and Nikita Smetanin  and Robert Verkuil  and Ori Kabeli  and Yaniv Shmueli  and Allan dos Santos Costa  and Maryam Fazel-Zarandi  and Tom Sercu  and Salvatore Candido  and Alexander Rives },
    title = {Evolutionary-scale prediction of atomic-level protein structure with a language model},
    journal = {Science},
    volume = {379},
    number = {6637},
    pages = {1123-1130},
    year = {2023},
    doi = {10.1126/science.ade2574},
    URL = {https://www.science.org/doi/abs/10.1126/science.ade2574},
    eprint = {https://www.science.org/doi/pdf/10.1126/science.ade2574}
}
```
