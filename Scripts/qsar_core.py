import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from collections import defaultdict
from scipy import stats

# RDKit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Scoring import Scoring
RDLogger.DisableLog('rdApp.*')

# Scikit-Learn
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    roc_auc_score, average_precision_score, precision_score,
    accuracy_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
)

# PyTorch & PyTorch Geometric
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import (
    NNConv, GATv2Conv, GINEConv, GPSConv,
    global_mean_pool, global_add_pool, global_max_pool
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. CHEMICAL CURATION & TARGET TRANSFORMATION
# ==============================================================================
def curate_smiles(smi):
    try:
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is None:
            return None
        try:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        except Exception:
            pass
        try:
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        except Exception:
            pass
        try:
            mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        except Exception:
            pass
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return None


def load_and_curate_dataset(csv_path, smiles_col="SMILES", ki_col="BA", ki_unit="nM", require_activity=True):
    df = pd.read_csv(csv_path)
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' not found in {csv_path}. Available: {list(df.columns)}")

    has_activity = (ki_col is not None) and (ki_col in df.columns)
    if require_activity and not has_activity:
        raise ValueError(f"Activity column '{ki_col}' not found in {csv_path}.")

    if has_activity:
        df = df.dropna(subset=[smiles_col, ki_col]).copy()
        df[ki_col] = pd.to_numeric(
            df[ki_col].astype(str).str.replace(r"[<>~=]", "", regex=True).str.strip(),
            errors="coerce"
        )
        df = df.dropna(subset=[ki_col])
        df = df[df[ki_col] > 0].copy()

        unit_offsets = {"M": 0.0, "mM": 3.0, "uM": 6.0, "nM": 9.0, "pM": 12.0, "pKi": 0.0}
        if ki_unit == "pKi":
            df["pKi"] = df[ki_col].astype(float)
        else:
            df["pKi"] = unit_offsets[ki_unit] - np.log10(df[ki_col].astype(float))
    else:
        df = df.dropna(subset=[smiles_col]).copy()

    df["Clean_SMILES"] = df[smiles_col].apply(curate_smiles)
    df = df.dropna(subset=["Clean_SMILES"]).copy()

    if has_activity:
        df = df.groupby("Clean_SMILES", as_index=False).agg({"pKi": "median"})
    else:
        df = df.drop_duplicates(subset=["Clean_SMILES"]).reset_index(drop=True)
    return df, has_activity


# ==============================================================================
# 2. SCAFFOLD SPLITTING & HYBRID FEATURIZATION
# ==============================================================================
def scaffold_split(df, smiles_col="Clean_SMILES", test_size=0.20, seed=SEED):
    rng = np.random.RandomState(seed)
    scaffolds = defaultdict(list)
    for idx, smi in enumerate(df[smiles_col]):
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi), includeChirality=False)
        scaffolds[scaf].append(idx)

    scaf_lists = list(scaffolds.values())
    rng.shuffle(scaf_lists)
    scaf_lists.sort(key=len, reverse=True)

    train_idx, test_idx = [], []
    n_test_target = int(len(df) * test_size)
    for group in scaf_lists:
        if len(test_idx) + len(group) <= n_test_target:
            test_idx.extend(group)
        else:
            train_idx.extend(group)

    y = df["pKi"].values
    for ext_i in [np.argmin(y), np.argmax(y)]:
        if ext_i in test_idx:
            test_idx.remove(ext_i)
            train_idx.append(ext_i)

    return np.array(train_idx), np.array(test_idx)


def compute_hybrid_descriptors(smiles_list, fp_radius=2, fp_bits=1024):
    desc_names = [name for name, _ in Descriptors._descList]
    desc_funcs = [func for _, func in Descriptors._descList]
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        d_vals = []
        for func in desc_funcs:
            try:
                val = func(mol)
                d_vals.append(val if np.isfinite(val) else np.nan)
            except Exception:
                d_vals.append(np.nan)

        fp = AllChem.GetHashedMorganFingerprint(mol, radius=fp_radius, nBits=fp_bits)
        fp_arr = np.zeros((fp_bits,), dtype=np.float32)
        for bit_id, count in fp.GetNonzeroElements().items():
            fp_arr[bit_id] = count
        rows.append(np.concatenate([d_vals, fp_arr]))

    return pd.DataFrame(rows, columns=desc_names + [f"MorganCount_{i}" for i in range(fp_bits)])


def mol_to_pyg_graph(smi, y_val=None):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    atom_features = [[
        atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
        int(atom.GetHybridization()), int(atom.GetIsAromatic()),
        atom.GetTotalNumHs(), int(atom.IsInRing()), atom.GetMass() * 0.01
    ] for atom in mol.GetAtoms()]
    x = torch.tensor(atom_features, dtype=torch.float)

    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        b_feat = [bond.GetBondTypeAsDouble(), int(bond.GetIsConjugated()), int(bond.IsInRing()), int(bond.GetStereo())]
        edge_indices.extend([[i, j], [j, i]])
        edge_attrs.extend([b_feat, b_feat])

    if len(edge_indices) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 4), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y_val is not None:
        data.y = torch.tensor([y_val], dtype=torch.float)
    return data


# ==============================================================================
# 3. CLASSICAL STEPWISE OLS-MLR (WITH VIF < 5 & TOPLISS-COSTELLO RATIO)
# ==============================================================================
def _compute_vif(X_mat):
    """Computes Variance Inflation Factor (VIF) for every column in X_mat."""
    n_cols = X_mat.shape[1]
    if n_cols <= 1:
        return np.ones(n_cols)
    vifs = []
    for j in range(n_cols):
        y_j = X_mat[:, j]
        X_other = np.delete(X_mat, j, axis=1)
        reg = LinearRegression().fit(X_other, y_j)
        r2_j = reg.score(X_other, y_j)
        vifs.append(1.0 / max(1e-8, 1.0 - r2_j))
    return np.array(vifs)


def fit_classical_mlr(X_train_pool, y_train, feature_names_pool, max_mlr_terms=None, vif_cutoff=5.0):
    """
    Fits an OECD/Gramatica-compliant Stepwise Ordinary Least Squares (OLS) MLR model:
    - Enforces Topliss-Costello / Gramatica sample-to-descriptor ratio (>= 15:1, capped at 12)
    - Enforces Variance Inflation Factor (VIF < 5.0) to prevent collinear coefficient explosion
    - Computes exact regression coefficients, t-statistics, p-values, and 5-fold CV Q2
    """
    n_samples, n_candidates = X_train_pool.shape
    if max_mlr_terms is None:
        max_mlr_terms = max(4, min(12, n_samples // 15))

    selected_idx = []
    remaining_idx = list(range(n_candidates))
    best_cv_q2 = -np.inf

    for _ in range(max_mlr_terms):
        best_cand = None
        best_cand_q2 = best_cv_q2

        for cand in remaining_idx:
            trial_idx = selected_idx + [cand]
            X_trial = X_train_pool[:, trial_idx]

            # Check VIF < vif_cutoff
            if np.max(_compute_vif(X_trial)) >= vif_cutoff:
                continue

            oof = cross_val_predict(LinearRegression(), X_trial, y_train, cv=5)
            q2 = r2_score(y_train, oof)
            if q2 > best_cand_q2 + 1e-4:
                best_cand_q2 = q2
                best_cand = cand

        if best_cand is None:
            break
        selected_idx.append(best_cand)
        remaining_idx.remove(best_cand)
        best_cv_q2 = best_cand_q2

    X_mlr = X_train_pool[:, selected_idx]
    mlr_model = LinearRegression().fit(X_mlr, y_train)
    mlr_oof = cross_val_predict(LinearRegression(), X_mlr, y_train, cv=5)

    # Statistical summary (coefficients, std errors, t-stats, p-values, VIF)
    X_design = np.column_stack([np.ones(n_samples), X_mlr])
    residuals = y_train - mlr_model.predict(X_mlr)
    dof = max(1, n_samples - X_design.shape[1])
    mse_resid = np.sum(residuals ** 2) / dof
    cov_beta = mse_resid * np.linalg.pinv(X_design.T @ X_design)
    se_beta = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))

    betas = np.concatenate([[mlr_model.intercept_], mlr_model.coef_])
    t_stats = betas / np.maximum(1e-12, se_beta)
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=dof))
    vifs = np.concatenate([[np.nan], _compute_vif(X_mlr)])
    mlr_features = [feature_names_pool[i] for i in selected_idx]

    summary_df = pd.DataFrame({
        "Term": ["Intercept"] + mlr_features,
        "Coefficient": np.round(betas, 4),
        "Std_Error": np.round(se_beta, 4),
        "t_Stat": np.round(t_stats, 3),
        "p_Value": np.round(p_vals, 5),
        "VIF": np.round(vifs, 3),
    })

    return {
        "model": mlr_model,
        "selected_idx": selected_idx,
        "selected_features": mlr_features,
        "oof_preds": mlr_oof,
        "summary_table": summary_df,
    }


def predict_classical_mlr(X_pool, mlr_bundle):
    X_sub = X_pool[:, mlr_bundle["selected_idx"]]
    return mlr_bundle["model"].predict(X_sub)


# ==============================================================================
# 4. GRAPH NEURAL NETWORK ARCHITECTURES (MPNN + GATv2 + GraphTransformer)
# ==============================================================================
class MolecularMPNN(nn.Module):
    def __init__(self, node_dim=8, edge_dim=4, hidden_dim=128, dropout=0.15):
        super().__init__()
        self.node_emb = nn.Linear(node_dim, hidden_dim)
        edge_net1 = nn.Sequential(nn.Linear(edge_dim, 64), nn.ReLU(), nn.Linear(64, hidden_dim * hidden_dim))
        self.conv1 = NNConv(hidden_dim, hidden_dim, edge_net1, aggr="mean")
        edge_net2 = nn.Sequential(nn.Linear(edge_dim, 64), nn.ReLU(), nn.Linear(64, hidden_dim * hidden_dim))
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_net2, aggr="mean")
        self.bn1, self.bn2 = nn.BatchNorm1d(hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )

    def forward(self, data):
        h = F.silu(self.node_emb(data.x))
        h = F.silu(self.bn1(self.conv1(h, data.edge_index, data.edge_attr)))
        h = h + F.silu(self.bn2(self.conv2(h, data.edge_index, data.edge_attr)))
        g = torch.cat([global_mean_pool(h, data.batch), global_add_pool(h, data.batch) * 0.1], dim=1)
        return self.head(g).squeeze(-1)


class MolecularGATv2(nn.Module):
    def __init__(self, node_dim=8, edge_dim=4, hidden_dim=128, heads=4, dropout=0.15):
        super().__init__()
        self.node_emb = nn.Linear(node_dim, hidden_dim)
        self.gat1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.gat2 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.bn1, self.bn2 = nn.BatchNorm1d(hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )

    def forward(self, data):
        h = F.silu(self.node_emb(data.x))
        h = F.silu(self.bn1(self.gat1(h, data.edge_index, data.edge_attr)))
        h = h + F.silu(self.bn2(self.gat2(h, data.edge_index, data.edge_attr)))
        g = torch.cat([
            global_mean_pool(h, data.batch),
            global_max_pool(h, data.batch),
            global_add_pool(h, data.batch) * 0.1
        ], dim=1)
        return self.head(g).squeeze(-1)


class MolecularGraphTransformer(nn.Module):
    def __init__(self, node_dim=8, edge_dim=4, hidden_dim=128, heads=4, dropout=0.15):
        super().__init__()
        self.node_emb = nn.Linear(node_dim, hidden_dim)
        self.edge_emb = nn.Linear(edge_dim, hidden_dim)

        nn1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        nn2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.gps1 = GPSConv(hidden_dim, GINEConv(nn1), heads=heads, dropout=dropout)
        self.gps2 = GPSConv(hidden_dim, GINEConv(nn2), heads=heads, dropout=dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )

    def forward(self, data):
        h = F.silu(self.node_emb(data.x))
        e = F.silu(self.edge_emb(data.edge_attr))
        h = self.gps1(h, data.edge_index, data.batch, edge_attr=e)
        h = self.gps2(h, data.edge_index, data.batch, edge_attr=e)
        g = torch.cat([global_mean_pool(h, data.batch), global_add_pool(h, data.batch) * 0.1], dim=1)
        return self.head(g).squeeze(-1)


GNN_REGISTRY = {
    "MPNN_Graph_Net": MolecularMPNN,
    "GATv2_Attention_Net": MolecularGATv2,
    "Graph_Transformer_GPS": MolecularGraphTransformer,
}


# ==============================================================================
# 5. DUAL APPLICABILITY DOMAIN (HAT LEVERAGE + kNN) & CONFORMAL UNCERTAINTY
# ==============================================================================
def fit_dual_applicability_domain(X_train, y_train, y_train_oof, k_neighbors=5, percentile=95.0):
    X_tr_aug = np.column_stack([np.ones(len(X_train)), X_train])
    xtx_inv = np.linalg.pinv(X_tr_aug.T @ X_tr_aug)
    h_train = np.sum((X_tr_aug @ xtx_inv) * X_tr_aug, axis=1)
    h_star = (3.0 * X_tr_aug.shape[1]) / len(X_train)

    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="euclidean", n_jobs=-1)
    nn_model.fit(X_train)
    dists_tr, _ = nn_model.kneighbors(X_train)
    mean_knn_tr = np.mean(dists_tr[:, 1:], axis=1)
    d_star = float(np.percentile(mean_knn_tr, percentile))

    abs_oof_residuals = np.abs(y_train - y_train_oof)
    n = len(abs_oof_residuals)
    q_level = min(1.0, np.ceil((n + 1) * 0.90) / n)
    conformal_q90 = float(np.quantile(abs_oof_residuals, q_level))

    return {
        "xtx_inv": xtx_inv,
        "h_star": float(h_star),
        "h_train": h_train,
        "X_train_ref": X_train,
        "k_neighbors": int(k_neighbors),
        "d_star": d_star,
        "mean_knn_train": mean_knn_tr,
        "conformal_q90": conformal_q90,
        "resid_std": float(np.std(y_train - y_train_oof)),
    }


def evaluate_dual_ad_and_uncertainty(X_query, base_preds_matrix, ad_bundle):
    X_aug = np.column_stack([np.ones(len(X_query)), X_query])
    h_vals = np.sum((X_aug @ ad_bundle["xtx_inv"]) * X_aug, axis=1)
    in_lev_ad = h_vals <= ad_bundle["h_star"]

    nn_model = NearestNeighbors(n_neighbors=ad_bundle["k_neighbors"], metric="euclidean", n_jobs=-1)
    nn_model.fit(ad_bundle["X_train_ref"])
    dists_q, _ = nn_model.kneighbors(X_query)
    knn_dists = np.mean(dists_q, axis=1)
    in_knn_ad = knn_dists <= ad_bundle["d_star"]

    in_both = in_lev_ad & in_knn_ad
    in_either = in_lev_ad | in_knn_ad
    reliability = np.where(
        in_both, "HIGH_RELIABILITY (IN_DUAL_AD)",
        np.where(in_either, "MODERATE_RELIABILITY (PARTIAL_AD)", "LOW_RELIABILITY (OUT_OF_DOMAIN)")
    )

    epistemic_std = np.std(base_preds_matrix, axis=1, ddof=1)
    conformal_half_width = ad_bundle["conformal_q90"]

    return {
        "h_vals": h_vals,
        "in_lev_ad": in_lev_ad,
        "knn_dists": knn_dists,
        "in_knn_ad": in_knn_ad,
        "in_dual_ad": in_both,
        "reliability": reliability,
        "epistemic_std": epistemic_std,
        "conformal_half_width": conformal_half_width,
    }


# ==============================================================================
# 6. FULL VALIDATION SUITE & COMPARISON TABLE BUILDER
# ==============================================================================
def compute_full_validation_suite(y_true, y_pred, y_train_mean=None, y_train_tss=None, n_train=None,
                                  conformal_hw=None, active_cutoff_pki=7.0, q2_cv=None):
    metrics = {}
    if q2_cv is not None:
        metrics["Q2_CV (5-Fold Internal)"] = round(float(q2_cv), 4)

    r2_ext = np.corrcoef(y_true, y_pred)[0, 1] ** 2 if len(y_true) > 1 else np.nan
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    metrics["R2_ext"] = round(float(r2_ext), 4)
    metrics["RMSE_ext"] = round(float(rmse), 4)
    metrics["MAE_ext"] = round(float(mae), 4)

    press = np.sum((y_true - y_pred) ** 2)
    tss_f2 = np.sum((y_true - np.mean(y_true)) ** 2)
    q2_f2 = 1.0 - (press / tss_f2) if tss_f2 > 0 else np.nan
    metrics["Q2_F2 (>0.70)"] = round(float(q2_f2), 4)

    if y_train_mean is not None:
        tss_f1 = np.sum((y_true - y_train_mean) ** 2)
        metrics["Q2_F1 (>0.70)"] = round(float(1.0 - press / tss_f1), 4)
    if y_train_tss is not None and n_train is not None:
        metrics["Q2_F3 (>0.70)"] = round(float(1.0 - (press / len(y_true)) / (y_train_tss / n_train)), 4)

    y_m, yp_m = np.mean(y_true), np.mean(y_pred)
    cov = np.sum((y_true - y_m) * (y_pred - yp_m))
    ccc = (2.0 * cov) / (tss_f2 + np.sum((y_pred - yp_m) ** 2) + len(y_true) * (y_m - yp_m) ** 2)
    metrics["CCC_ext (>0.85)"] = round(float(ccc), 4)

    k = np.sum(y_true * y_pred) / np.sum(y_pred ** 2)
    k_prime = np.sum(y_true * y_pred) / np.sum(y_true ** 2)
    r0_sq = 1.0 - np.sum((y_true - k * y_pred) ** 2) / tss_f2
    r0_p_sq = 1.0 - np.sum((y_pred - k_prime * y_true) ** 2) / np.sum((y_pred - yp_m) ** 2)
    rm2 = r2_ext * (1.0 - np.sqrt(max(0.0, r2_ext - r0_sq)))
    rm2_p = r2_ext * (1.0 - np.sqrt(max(0.0, r2_ext - r0_p_sq)))
    metrics["Avg_rm2 (>0.65)"] = round(float(0.5 * (rm2 + rm2_p)), 4)
    metrics["Delta_rm2 (<0.20)"] = round(float(abs(rm2 - rm2_p)), 4)
    metrics["Slope_k (0.85-1.15)"] = round(float(k), 4)
    metrics["Slope_k' (0.85-1.15)"] = round(float(k_prime), 4)

    if conformal_hw is not None:
        covered = np.mean((y_true >= (y_pred - conformal_hw)) & (y_true <= (y_pred + conformal_hw))) * 100.0
        metrics["Conformal_90%_Coverage (%)"] = round(float(covered), 2)

    y_bin_true = (y_true >= active_cutoff_pki).astype(int)
    y_bin_pred = (y_pred >= active_cutoff_pki).astype(int)

    if len(np.unique(y_bin_true)) == 2:
        metrics[f"ROC_AUC (pKi>={active_cutoff_pki})"] = round(float(roc_auc_score(y_bin_true, y_pred)), 4)
        metrics[f"PR_AUC / RUC (pKi>={active_cutoff_pki})"] = round(float(average_precision_score(y_bin_true, y_pred)), 4)

        order = np.argsort(y_pred)[::-1]
        scores_sorted = [[float(y_pred[i]), int(y_bin_true[i])] for i in order]
        bedroc_20 = Scoring.CalcBEDROC(scores_sorted, col=1, alpha=20.0)
        ef_1, ef_5 = Scoring.CalcEnrichment(scores_sorted, col=1, fractions=[0.01, 0.05])
        metrics["BEDROC (alpha=20.0)"] = round(float(bedroc_20), 4)
        metrics["Enrichment_Factor_1%"] = round(float(ef_1), 4)
        metrics["Enrichment_Factor_5%"] = round(float(ef_5), 4)

        tn, fp, fn, tp = confusion_matrix(y_bin_true, y_bin_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics["Classification_Accuracy"] = round(float(accuracy_score(y_bin_true, y_bin_pred)), 4)
        metrics["Classification_Precision"] = round(float(precision_score(y_bin_true, y_bin_pred, zero_division=0)), 4)
        metrics["Classification_Recall (Sens)"] = round(float(recall_score(y_bin_true, y_bin_pred, zero_division=0)), 4)
        metrics["Classification_Specificity"] = round(float(specificity), 4)
        metrics["Classification_F1_Score"] = round(float(f1_score(y_bin_true, y_bin_pred, zero_division=0)), 4)
        metrics["Matthews_Corr_Coef (MCC)"] = round(float(matthews_corrcoef(y_bin_true, y_bin_pred)), 4)

    return metrics


def build_mlr_vs_ml_comparison_table(mlr_metrics, ml_metrics):
    """Builds a side-by-side comparison DataFrame highlighting deltas between Multi-Modal ML and Classical MLR."""
    lower_is_better = {"RMSE_ext", "MAE_ext", "Delta_rm2 (<0.20)"}
    rows = []
    for metric_name in ml_metrics.keys():
        if metric_name not in mlr_metrics:
            continue
        v_mlr = mlr_metrics[metric_name]
        v_ml = ml_metrics[metric_name]
        delta = round(v_ml - v_mlr, 4)

        if metric_name in lower_is_better:
            advantage = "Multi-Modal ML" if v_ml < v_mlr else ("Classical MLR" if v_mlr < v_ml else "Tie")
        elif "Slope_k" in metric_name:
            advantage = "Multi-Modal ML" if abs(1.0 - v_ml) < abs(1.0 - v_mlr) else "Classical MLR"
        elif "Conformal" in metric_name:
            advantage = "N/A (ML Conformal)"
        else:
            advantage = "Multi-Modal ML" if v_ml > v_mlr else ("Classical MLR" if v_mlr > v_ml else "Tie")

        rows.append({
            "Validation_Metric": metric_name,
            "Classical_MLR_OLS": v_mlr,
            "MultiModal_ML_GNN": v_ml,
            "Delta (ML - MLR)": f"{delta:+.4f}",
            "Superior_Approach": advantage,
        })
    return pd.DataFrame(rows)


def visualize_gnn_atom_attributions(gnn_model, smi, save_path):
    gnn_model.eval()
    graph = mol_to_pyg_graph(smi)
    graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
    graph = graph.to(DEVICE)
    graph.x.requires_grad_(True)

    pred = gnn_model(graph)
    gnn_model.zero_grad()
    pred.backward()

    mol_with_h = Chem.AddHs(Chem.MolFromSmiles(smi))
    mol_no_h = Chem.RemoveHs(mol_with_h)
    atom_grad_imp = (graph.x.grad * graph.x).sum(dim=1).detach().cpu().numpy()
    heavy_scores = [float(atom_grad_imp[a.GetIdx()]) for a in mol_with_h.GetAtoms() if a.GetAtomicNum() > 1]
    max_abs = max(np.max(np.abs(heavy_scores)), 1e-6)
    norm_scores = [s / max_abs for s in heavy_scores]

    cmap = matplotlib.colormaps["coolwarm_r"]
    atom_colors = {idx: (*cmap(0.5 + 0.5 * s)[:3], 0.85) for idx, s in enumerate(norm_scores)}
    drawer = rdMolDraw2D.MolDraw2DCairo(500, 350)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol_no_h, highlightAtoms=list(range(mol_no_h.GetNumAtoms())), highlightAtomColors=atom_colors)
    drawer.FinishDrawing()
    with open(save_path, "wb") as f:
        f.write(drawer.GetDrawingText())