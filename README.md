Here is the complete, unified `README.md` combining your customized header and overview with the full installation, quickstart usage, benchmark summary, XAI details, and license sections. I also removed the duplicate bold subtitle line at the top and closed the `Repository Structure` code block cleanly so it renders properly on GitHub:

```markdown
# BANANA-QSAR

**BANANA: Bcl-2 Activity and Numerical Analysis using Neural Architectures** — *An XAI-Integrated Hybrid Machine Learning and Deep Learning (ML/DL) Multi-Modal QSAR Framework for Bcl-2 Inhibitor Potency Prediction*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-Graph%20Neural%20Networks-ee4c2c.svg)](https://pytorch-geometric.readthedocs.io/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-green.svg)](https://www.rdkit.org/)
[![OECD Compliant](https://img.shields.io/badge/QSAR-OECD%20%20Principles%20Validated-brightgreen.svg)]()

---

## Overview

**BANANA** (**B**cl-2 **A**ctivity and **N**umerical **A**nalysis using **N**eural **A**rchitectures) is a reproducible, end-to-end cheminformatics and computational drug discovery framework built to predict equilibrium inhibition potency ($\text{p}K_i$) against the anti-apoptotic protein **Bcl-2 (`B-cell lymphoma-2`)**.

Rather than relying on a single molecular representation or an uncalibrated black-box network, BANANA unifies **three complementary molecular modalities** inside a leak-free, two-level stacked consensus architecture:
1. **Physicochemical & Topological Space:** Collinearity-pruned ($\vert{}r\vert{} \le 0.90$) RDKit 2D molecular descriptors.
2. **Substructural Multiplicity Space:** 2,048-bit count-based Morgan circular fingerprints (ECFP4, radius = 2).
3. **2D Molecular Graph Topology:** Direct atom-and-bond graphs (8 atom features, 4 bond features) learned end-to-end by three distinct Graph Neural Network architectures (**MolecularMPNN**, **MolecularGATv2**, and **MolecularGraphTransformer**).

Every prediction is accompanied by **Dual Applicability Domain (AD)** reliability tiers (Hat-matrix leverage $h^*$ + $k$-Nearest Neighbor Euclidean density $d^*$), calibrated **90% Split Conformal Prediction intervals**, and multi-modal **Explainable AI (XAI)** via **TreeSHAP** and **GNN Gradient $\times$ Input atomic saliency heatmaps**.

---

## Key Scientific & Engineering Highlights

- **Zero Data Leakage Pipeline:** Curates raw SMILES (salt stripping, charge neutralization, tautomer canonicalization) and enforces strict **Bemis–Murcko scaffold splitting** ($80\%$ train / $20\%$ external test). All variance filters, pairwise collinearity pruning, `RobustScaler` parameters, and multi-seed consensus feature selectors are fit strictly on the training scaffold split.
- **Multi-Modal Bayesian HPO (Optuna TPE):** Uses Tree-structured Parzen Estimator (TPE) Bayesian optimization for tabular regressors (`ExtraTrees`, `HistGradientBoosting`, `RandomForest`, `SVR_RBF`) and `MedianPruner`-accelerated GPU tuning with best-epoch checkpointing for all three GNN families.
- **Non-Negative Regularized Consensus (`RidgeCV`):** Fuses out-of-fold predictions from both tabular ML learners and deep GNNs into an L2-regularized non-negative meta-stacker.
- **Dual Benchmarking (Classical vs. Multi-Modal):** Automatically fits a transparent, VIF-controlled ($\text{VIF} < 5.0$) stepwise **OLS Multiple Linear Regression (MLR)** equation alongside the multi-modal ML/DL consensus model for head-to-head comparison.
- **Full OECD & Gramatica Validation Suite:** Reports $Q^2_{\text{CV}}$, $R^2_{\text{ext}}$, $Q^2_{F1}$, $Q^2_{F2}$, $Q^2_{F3}$, Lin's Concordance Correlation Coefficient ($\text{CCC}_{\text{ext}}$), Roy's $\overline{r_m^2}$ and $\Delta r_m^2$, Golbraikh–Tropsha origin slopes ($k, k'$), Todeschini's QUIK rule ($\Delta K > 0$), and BH3-mimetic active/inactive classification metrics ($\text{p}K_i \ge 7.0$, $K_i \le 100\text{ nM}$).

---

## Repository Structure

```text
BANANA-QSAR/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── Scripts/
    ├── qsar_core.py                   # Chemical curation, descriptors, GNNs, Dual AD, conformal & OECD metrics
    ├── train_qsar.py                  # Full training, Optuna HPO, MLR vs. ML/GNN benchmarking & model export
    ├── Banana_Evaluate.py             # Locked-artifact external validation & blind virtual screening engine
    ├── banana_multimodal_bundle.pkl   # Pre-trained tabular models, scaler, MLR equation, AD & conformal bundle
    └── banana_gnn_models.pt           # Pre-trained PyTorch Geometric weights (MPNN, GATv2, GraphTransformer)

```

---

## Installation

### 1. Clone the Repository

```bash
git clone [https://github.com/YBioNexus/BANANA-QSAR.git](https://github.com/YBioNexus/BANANA-QSAR.git)
cd BANANA-QSAR

```

### 2. Create Conda Environment & Install Dependencies

```bash
conda create -n qsar_xai python=3.11 -y
conda activate qsar_xai
pip install -r requirements.txt

```

*(For NVIDIA GPU acceleration with PyTorch and PyTorch Geometric, install the CUDA-matched builds of `torch` and `torch_geometric` from [pytorch.org](https://pytorch.org/) prior to running `pip install -r requirements.txt`.)*

---

## Quickstart Usage

### Mode A: Virtual Screening & External Validation (Using Locked Pre-Trained Models)

Run `Banana_Evaluate.py` to screen unlabeled SMILES libraries or validate against an external experimental test set without retraining:

```bash
python Scripts/Banana_Evaluate.py

```

**Interactive Workflow:**

1. Automatically detects and loads `banana_multimodal_bundle.pkl` and `banana_gnn_models.pt` from `Scripts/`.
2. Prompts you to choose the prediction engine:
* `[1]` **Classical MLR Only** (Transparent VIF < 5.0 linear QSAR equation)
* `[2]` **Multi-Modal ML/GNN Only** (Optuna-tuned Tabular Ensemble + Deep GNNs)
* `[3]` **Both** (Side-by-side MLR vs. Multi-Modal ML/GNN comparison)


3. Supports **Bash-style `Tab` auto-completion** to select any `.csv` file in your workspace.
4. Outputs ranked predictions (`banana_predictions_<mode>.csv`) containing predicted $\text{p}K_i$, predicted $K_i\text{ (nM)}$, 90% conformal bounds, pharmacological BH3-mimetic potency tiers, Dual AD reliability flags, local TreeSHAP drivers, and GNN atomic saliency heatmaps.

---

### Mode B: Retraining from Scratch with Optuna Bayesian HPO

To train BANANA on your own curated SMILES-activity dataset (`SMILES` and `BA` / `Ki` columns):

```bash
python Scripts/train_qsar.py

```

`train_qsar.py` performs Bemis–Murcko scaffold splitting, consensus feature selection, Optuna Bayesian HPO across tabular and GPU GNN learners, OECD validation reporting, global TreeSHAP plotting, and automatically synchronizes the updated `.pkl` and `.pt` artifacts into `Scripts/`.

---

## Benchmark Summary (Bcl-2 `CHEMBL4860`, Scaffold Split)

Evaluated on $N = 1,066$ curated human Bcl-2 inhibitors ($853$ training / $213$ external scaffold-split test compounds; $\text{p}K_i$ range $3.27\text{–}11.70$):

| Model / Architecture | Modality | $Q^2_{\text{CV}}$ (5-Fold) | $\text{RMSE}_{\text{ext}}$ ($\text{p}K_i$) | Notes |
| --- | --- | --- | --- | --- |
| **Classical OLS-MLR (`VIF < 5.0`)** | Linear Tabular (10 descriptors) | `0.8463` | `0.8731` | Transparent baseline ($85:1$ compound-to-descriptor ratio) |
| **MolecularGATv2** | Deep 2D Graph (Attention) | `0.7540` | `1.0475` | Dynamic graph attention network |
| **GraphTransformer (GPSConv)** | Deep 2D Graph (Local+Global) | `0.8615` | `0.8489` | Message-passing + global multi-head self-attention |
| **MolecularMPNN** | Deep 2D Graph (Edge-NNConv) | `0.8788` | `0.8058` | Edge-conditioned message passing + dual pooling |
| **SVR (RBF Kernel)** | Non-Linear Tabular | `0.8731` | `0.7802` | Radial basis kernel regression |
| **HistGradientBoosting** | Non-Linear Tabular | `0.8836` | `0.7684` | L2-regularized histogram gradient boosting |
| **RandomForest** | Non-Linear Tabular | `0.8874` | `0.7626` | Bagged decision tree ensemble |
| **ExtraTrees** | Non-Linear Tabular | `0.8958` | `0.6956` | Randomized split tree ensemble |
| **BANANA Multi-Modal Stack** | **Hybrid ML + Deep GNN Consensus** | **`0.8961`** | **`0.6683`** | **Out-of-fold `RidgeCV` stacker (`91.1%` external Dual AD coverage)** |

---

## Explainable AI (XAI) & Interpretability

BANANA provides complementary explanations across both chemical modalities:

1. **Global & Local TreeSHAP:** Quantifies exact $\Delta\text{p}K_i$ contributions of physicochemical descriptors (e.g., `MolLogP`, `TPSA`, `PEOE_VSA`, `BCUT2D`) and count-based ECFP4 pharmacophore bits relevant to the **Bcl-2 BH3 hydrophobic binding groove (P2/P4 pockets)**.
2. **GNN Atomic Saliency Heatmaps:** Computes Gradient $\times$ Input attributions from the highest-weighted PyTorch Geometric model and renders 2D RDKit molecular heatmaps highlighting key heavy atoms driving predicted affinity.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

```

```
