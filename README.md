# BANANA-QSAR
BANANA: Bcl-2 Activity and Numerical Analysis using Neural Architectures — An XAI integrated Hybrid Machine Learning and Deep Learning (ML/DL) multi-modal QSAR framework for Bcl-2 Inhibitor Potency Prediction

**An XAI-Integrated Hybrid Machine Learning and Deep Learning (ML/DL) Multi-Modal QSAR Framework for Bcl-2 Inhibitor Potency Prediction**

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

* **Zero Data Leakage Pipeline:** Curates raw SMILES (salt stripping, charge neutralization, tautomer canonicalization) and enforces strict **Bemis–Murcko scaffold splitting** ($80\%$ train / $20\%$ external test). All variance filters, pairwise collinearity pruning, `RobustScaler` parameters, and multi-seed consensus feature selectors are fit strictly on the training scaffold split.
* **Multi-Modal Bayesian HPO (Optuna TPE):** Uses Tree-structured Parzen Estimator (TPE) Bayesian optimization for tabular regressors (`ExtraTrees`, `HistGradientBoosting`, `RandomForest`, `SVR_RBF`) and `MedianPruner`-accelerated GPU tuning with best-epoch checkpointing for all three GNN families.
* **Non-Negative Regularized Consensus (`RidgeCV`):** Fuses out-of-fold predictions from both tabular ML learners and deep GNNs into an L2-regularized non-negative meta-stacker.
* **Dual Benchmarking (Classical vs. Multi-Modal):** Automatically fits a transparent, VIF-controlled ($\text{VIF} < 5.0$) stepwise **OLS Multiple Linear Regression (MLR)** equation alongside the multi-modal ML/DL consensus model for head-to-head comparison.
* **Full OECD & Gramatica Validation Suite:** Reports $Q^2_{\text{CV}}$, $R^2_{\text{ext}}$, $Q^2_{F1}$, $Q^2_{F2}$, $Q^2_{F3}$, Lin's Concordance Correlation Coefficient ($\text{CCC}_{\text{ext}}$), Roy's $\overline{r_m^2}$ and $\Delta r_m^2$, Golbraikh–Tropsha origin slopes ($k, k'$), Todeschini's QUIK rule ($\Delta K > 0$), and BH3-mimetic active/inactive classification metrics ($\text{p}K_i \ge 7.0$, $K_i \le 100\text{ nM}$).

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
