#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore")

import os
import sys
import glob
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

try:
    import readline
except ImportError:
    readline = None

from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, matthews_corrcoef
)
import torch
from torch_geometric.loader import DataLoader

# Anchor paths automatically to the directory containing this script (Scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_WORKING_DIR = os.path.join(PARENT_DIR, "working")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qsar_core import (
    DEVICE, load_and_curate_dataset, compute_hybrid_descriptors,
    mol_to_pyg_graph, GNN_REGISTRY, predict_classical_mlr,
    evaluate_dual_ad_and_uncertainty, compute_full_validation_suite,
    build_mlr_vs_ml_comparison_table, visualize_gnn_atom_attributions
)


# ==============================================================================
# TAB-COMPLETION & INTERACTIVE FILE PROMPT HELPERS
# ==============================================================================
def enable_workspace_tab_completion(search_dirs):
    """Enables Bash-like Tab auto-completion for filenames across current dir & working/."""
    if readline is None:
        return

    def path_completer(text, state):
        candidates = set()
        for m in glob.glob(text + "*"):
            candidates.add(m + ("/" if os.path.isdir(m) else ""))
        for d in search_dirs:
            if d and os.path.isdir(d):
                for m in glob.glob(os.path.join(d, text + "*")):
                    rel_name = os.path.basename(m) + ("/" if os.path.isdir(m) else "")
                    candidates.add(rel_name)
        sorted_matches = sorted(candidates)
        return sorted_matches[state] if state < len(sorted_matches) else None

    readline.set_completer_delims(" \t\n;")
    readline.parse_and_bind("tab: complete")
    readline.set_completer(path_completer)


def disable_tab_completion():
    """Restores default input behavior after file selection."""
    if readline is not None:
        readline.set_completer(None)


def locate_locked_artifacts(scripts_dir):
    """
    Automatically locates pre-trained .pkl and .pt files inside Scripts/
    (or Scripts/BANANA_saved_model/ if saved there).
    """
    candidate_dirs = [
        scripts_dir,
        os.path.join(scripts_dir, "BANANA_saved_model"),
        os.path.join(os.getcwd(), "BANANA_saved_model"),
    ]

    pkl_priority = [
        "banana_multimodal_bundle.pkl",
        "bcl2_multimodal_bundle.pkl",
        "qsar_multimodal_bundle.pkl",
    ]
    pt_priority = [
        "banana_gnn_models.pt",
        "bcl2_gnn_models.pt",
        "qsar_gnn_models.pt",
    ]

    pkl_path, pt_path = None, None
    for d in candidate_dirs:
        if not os.path.isdir(d):
            continue
        pkl_files = sorted([f for f in os.listdir(d) if f.endswith(".pkl")])
        if pkl_files:
            chosen_pkl = next((p for p in pkl_priority if p in pkl_files), pkl_files[0])
            pkl_path = os.path.join(d, chosen_pkl)

            pt_files = sorted([f for f in os.listdir(d) if f.endswith(".pt")])
            if pt_files:
                chosen_pt = next((p for p in pt_priority if p in pt_files), pt_files[0])
                pt_path = os.path.join(d, chosen_pt)
            break

    if pkl_path is None:
        raise FileNotFoundError(
            f"Pre-trained .pkl model bundle not found in '{scripts_dir}'. "
            "Ensure 'banana_multimodal_bundle.pkl' and 'banana_gnn_models.pt' are placed inside Scripts/."
        )

    return pkl_path, pt_path


def prompt_for_test_csv(search_dirs):
    """
    Prompts for the test CSV with Tab auto-completion.
    If not found, warns the user, lists available CSVs, and re-prompts instead of exiting.
    """
    enable_workspace_tab_completion(search_dirs)
    try:
        while True:
            available = []
            for d in search_dirs:
                if d and os.path.isdir(d):
                    for f in sorted(os.listdir(d)):
                        if f.lower().endswith(".csv") and f not in available:
                            available.append(f)

            default_csv = available[0] if available else None
            if available:
                print(f"\n[Available CSVs (press Tab to auto-complete)] -> {', '.join(available)}")
            else:
                print("\n[Info] No .csv files auto-detected yet. Type path or press Tab to browse.")

            prompt_str = (
                f"Enter test CSV filename for BANANA Prediction [default='{default_csv}']: "
                if default_csv
                else "Enter test CSV filename/path for BANANA Prediction: "
            )
            raw_in = input(prompt_str).strip() or default_csv

            if not raw_in:
                print("[Warning] No filename entered. Please type a valid CSV filename.")
                continue

            if os.path.isfile(raw_in):
                return os.path.abspath(raw_in)

            found_path = None
            for d in search_dirs:
                if d and os.path.isdir(d):
                    cand = os.path.join(d, raw_in)
                    if os.path.isfile(cand):
                        found_path = os.path.abspath(cand)
                        break

            if found_path:
                return found_path

            print(f"[CSV Not Found] Could not locate '{raw_in}' in current directory or working/. Please try again.")
    finally:
        disable_tab_completion()


def classify_bcl2_potency_tier(pki_arr):
    """Classifies predicted Bcl-2 potency into pharmacological BH3-mimetic tiers."""
    return np.where(
        pki_arr >= 8.0, "POTENT_LEAD (Ki <= 10 nM)",
        np.where(
            pki_arr >= 7.0, "ACTIVE_BH3_MIMETIC (10-100 nM)",
            np.where(pki_arr > 6.0, "BUFFER_MODERATE (100-1000 nM)", "WEAK_INACTIVE (> 1000 nM)")
        )
    )


def compute_bcl2_buffer_classification(y_true, y_pred, active_min=7.0, inactive_max=6.0):
    mask = (y_true >= active_min) | (y_true <= inactive_max)
    if np.sum(mask) < 5:
        return {}
    yt_buf = (y_true[mask] >= active_min).astype(int)
    yp_buf = (y_pred[mask] >= active_min).astype(int)
    if len(np.unique(yt_buf)) < 2:
        return {}
    return {
        f"Bcl2_Buffer_Zone_N (pKi>={active_min} vs <={inactive_max})": int(np.sum(mask)),
        "Bcl2_Buffer_Accuracy": round(float(accuracy_score(yt_buf, yp_buf)), 4),
        "Bcl2_Buffer_Precision": round(float(precision_score(yt_buf, yp_buf, zero_division=0)), 4),
        "Bcl2_Buffer_Recall": round(float(recall_score(yt_buf, yp_buf, zero_division=0)), 4),
        "Bcl2_Buffer_MCC": round(float(matthews_corrcoef(yt_buf, yp_buf)), 4),
    }


def prompt_prediction_choice():
    print("\nSelect Your Desired BANANA Prediction Engine:")
    print("  [1] Classical MLR Only (Transparent Linear QSAR Equation)")
    print("  [2] Multi-Modal ML/GNN Only (Optuna-Tuned Tabular Ensemble + Deep GNNs)")
    print("  [3] Both (MLR + Multi-Modal ML/GNN with Side-by-Side Comparison)")
    while True:
        choice = input("Enter choice (1, 2, or 3) [default='3']: ").strip() or "3"
        if choice == "1":
            return "mlr"
        if choice == "2":
            return "ml"
        if choice == "3":
            return "both"
        print("Invalid selection. Please enter 1, 2, or 3.")


class DualLogger:
    """Mirrors all stdout/stderr console output to both the terminal and a .log file."""
    def __init__(self, log_file_path):
        self.terminal_out = sys.stdout
        self.terminal_err = sys.stderr
        self.log = open(log_file_path, "a", encoding="utf-8")

    def write(self, message):
        self.terminal_out.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal_out.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def infer_fp_bits_from_scaler(scaler, bundle):
    """Automatically detects whether the saved model was trained with 1024 or 2048 Morgan bits."""
    if "fp_bits" in bundle:
        return int(bundle["fp_bits"])
    scaler_cols = list(getattr(scaler, "feature_names_in_", []))
    morgan_indices = [
        int(c.split("_")[1]) for c in scaler_cols
        if isinstance(c, str) and c.startswith("MorganCount_")
    ]
    if morgan_indices and max(morgan_indices) >= 1024:
        return 2048
    return 1024


def run_locked_bcl2_evaluation():
    print("\n======================================================================")
    print("  BANANA: Bcl-2 Activity and Numerical Analysis using Neural Architectures")
    print("======================================================================")

    # 1. Silently load locked pre-trained .pkl and .pt artifacts from Scripts/
    pkl_path, pt_path = locate_locked_artifacts(SCRIPT_DIR)
    bundle = joblib.load(pkl_path)

    meta_model = bundle.get("meta_model")
    tabular_models = bundle.get("tabular_models")
    mlr_bundle = bundle.get("mlr_bundle")
    gnn_names = bundle.get("gnn_names", [])
    gnn_configs = bundle.get("gnn_configs", {})
    learner_names = bundle.get("learner_names", [])
    scaler = bundle["scaler"]
    selected_features = bundle["selected_features"]
    ad_bundle = bundle["ad_bundle"]
    train_stats = bundle["train_stats"]
    active_cutoff = float(train_stats.get("active_cutoff_pki", 7.0))
    fp_bits = infer_fp_bits_from_scaler(scaler, bundle)

    print(f"[Selected BANANA Model Loaded] {os.path.basename(pkl_path)} (Target: {bundle.get('target', 'Bcl-2')} | Morgan={fp_bits}-bit)")

    # 2. Prompt user for prediction mode (MLR, ML, or Both)
    model_choice = prompt_prediction_choice()

    if model_choice in ("mlr", "both") and mlr_bundle is None:
        raise ValueError("The pre-trained bundle in Scripts/ does not contain an MLR model.")
    if model_choice in ("ml", "both") and (meta_model is None or tabular_models is None):
        raise ValueError("The pre-trained bundle in Scripts/ does not contain ML/GNN models.")

    gnn_models = {}
    if model_choice in ("ml", "both") and len(gnn_names) > 0:
        if pt_path is None:
            raise FileNotFoundError(f"Pre-trained .pt GNN weights file missing in '{SCRIPT_DIR}'.")
        gnn_state_dicts = torch.load(pt_path, map_location=DEVICE)
        for name in gnn_names:
            cfg = gnn_configs.get(name, {})
            dropout_val = float(cfg.get("dropout", 0.15))
            m = GNN_REGISTRY[name](hidden_dim=128, dropout=dropout_val).to(DEVICE)
            m.load_state_dict(gnn_state_dicts[name])
            m.eval()
            gnn_models[name] = m

    # 3. Locate user's external test CSV with Tab completion & retry loop
    os.makedirs(DEFAULT_WORKING_DIR, exist_ok=True)
    search_dirs = [os.getcwd(), DEFAULT_WORKING_DIR]
    test_csv_path = prompt_for_test_csv(search_dirs)

    smiles_col = input("Enter SMILES column name [default='SMILES']: ").strip() or "SMILES"

    # Optional external validation labels (skipped by default for pure screening)
    has_exp_ans = input("Does this CSV include known experimental activity values for validation? (y/n) [default='n']: ").strip().lower()
    ki_col, ki_unit = None, "nM"
    if has_exp_ans == "y":
        ki_col = input("  -> Enter experimental activity column name [default='BA']: ").strip() or "BA"
        ki_unit = input("  -> Enter activity unit (nM, uM, mM, M, pM, pKi) [default='nM']: ").strip() or "nM"

    out_dir = os.path.join(os.path.dirname(test_csv_path), f"banana_eval_{model_choice}_results")
    os.makedirs(out_dir, exist_ok=True)

    # Start capturing all stdout & stderr output to a timestamped .log file
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(out_dir, f"BANANA_evaluation_{model_choice}_{ts}.log")
    dual_log = DualLogger(log_path)
    sys.stdout = dual_log
    sys.stderr = dual_log

    try:
        print(f"\n[Log Started] Recording full BANANA execution log -> {log_path}")
        print(f"[Run Config] Model={os.path.basename(pkl_path)} | Device={DEVICE} | Mode={model_choice} | Input={test_csv_path}")

        # 4. Curate SMILES & compute locked descriptor space matching training bit-length
        df_new, has_labels = load_and_curate_dataset(
            test_csv_path, smiles_col=smiles_col, ki_col=ki_col, ki_unit=ki_unit, require_activity=False
        )
        print(f"\n[Test Set Curated] Valid unique molecules: {len(df_new)} | Experimental labels: {has_labels}")

        X_raw = compute_hybrid_descriptors(df_new["Clean_SMILES"].tolist(), fp_radius=2, fp_bits=fp_bits)
        scaler_cols = list(scaler.feature_names_in_)
        X_scaled = scaler.transform(X_raw[scaler_cols])
        X_sel = X_scaled[:, [scaler_cols.index(f) for f in selected_features]]

        # 5. Execute chosen prediction engine(s)
        mlr_pred_pki = predict_classical_mlr(X_sel, mlr_bundle) if model_choice in ("mlr", "both") else None

        ml_pred_pki, base_preds_matrix = None, None
        if model_choice in ("ml", "both"):
            base_preds_list = [model.predict(X_sel) for model in tabular_models.values()]
            graphs = [mol_to_pyg_graph(s) for s in df_new["Clean_SMILES"]]
            for g_name, g_model in gnn_models.items():
                g_bs = int(gnn_configs.get(g_name, {}).get("batch_size", 32))
                loader = DataLoader(graphs, batch_size=g_bs, shuffle=False)
                g_preds = []
                with torch.no_grad():
                    for batch in loader:
                        g_preds.append(g_model(batch.to(DEVICE)).cpu().numpy())
                base_preds_list.append(np.concatenate(g_preds))
            base_preds_matrix = np.column_stack(base_preds_list)
            ml_pred_pki = meta_model.predict(base_preds_matrix)

        # 6. Dual Applicability Domain & Split Conformal Uncertainty
        ref_matrix = base_preds_matrix if base_preds_matrix is not None else mlr_pred_pki.reshape(-1, 1)
        ad_eval = evaluate_dual_ad_and_uncertainty(X_sel, ref_matrix, ad_bundle)
        hw = ad_eval["conformal_half_width"]

        results_dict = {
            "Molecule_ID": [f"BANANA_Cand_{i+1}" for i in range(len(df_new))],
            "Clean_SMILES": df_new["Clean_SMILES"],
        }

        if ml_pred_pki is not None:
            results_dict["ML_Predicted_pKi"] = np.round(ml_pred_pki, 4)
            results_dict["ML_Conformal_90_Lower"] = np.round(ml_pred_pki - hw, 4)
            results_dict["ML_Conformal_90_Upper"] = np.round(ml_pred_pki + hw, 4)
            results_dict["ML_Predicted_Ki_nM"] = np.round((10.0 ** (-ml_pred_pki)) * 1e9, 4)
            results_dict["ML_Potency_Tier"] = classify_bcl2_potency_tier(ml_pred_pki)
            results_dict["Epistemic_Uncertainty_Std"] = np.round(ad_eval["epistemic_std"], 4)

        if mlr_pred_pki is not None:
            results_dict["MLR_Predicted_pKi"] = np.round(mlr_pred_pki, 4)
            results_dict["MLR_Predicted_Ki_nM"] = np.round((10.0 ** (-mlr_pred_pki)) * 1e9, 4)
            results_dict["MLR_Potency_Tier"] = classify_bcl2_potency_tier(mlr_pred_pki)

        if (ml_pred_pki is not None) and (mlr_pred_pki is not None):
            results_dict["ML_vs_MLR_Diff_pKi"] = np.round(ml_pred_pki - mlr_pred_pki, 4)

        results_dict.update({
            "Leverage_h": np.round(ad_eval["h_vals"], 4),
            "In_Leverage_AD": ad_eval["in_lev_ad"],
            "Mean_kNN_Distance": np.round(ad_eval["knn_dists"], 4),
            "In_kNN_AD": ad_eval["in_knn_ad"],
            "Reliability_Tier": ad_eval["reliability"],
            "_orig_idx": np.arange(len(df_new)),
        })

        results_df = pd.DataFrame(results_dict)
        if has_labels:
            results_df["Observed_pKi"] = np.round(df_new["pKi"].values, 4)
            if ml_pred_pki is not None:
                results_df["ML_Residual"] = np.round(results_df["Observed_pKi"] - results_df["ML_Predicted_pKi"], 4)
            if mlr_pred_pki is not None:
                results_df["MLR_Residual"] = np.round(results_df["Observed_pKi"] - results_df["MLR_Predicted_pKi"], 4)

        sort_col = "ML_Predicted_pKi" if ml_pred_pki is not None else "MLR_Predicted_pKi"
        results_sorted = results_df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)
        pred_csv_path = os.path.join(out_dir, f"banana_predictions_{model_choice}.csv")
        results_sorted.drop(columns=["_orig_idx"]).to_csv(pred_csv_path, index=False)
        print(f"\n[Predictions Saved] -> {pred_csv_path}")

        preview_cols = ["Molecule_ID", sort_col, sort_col.replace("Predicted_pKi", "Predicted_Ki_nM"), "Reliability_Tier"]
        if model_choice == "both":
            preview_cols.insert(2, "MLR_Predicted_pKi")
        print("\n--- Top Ranked BANANA Bcl-2 Predictions ---")
        print(results_sorted[preview_cols].head(10).to_string(index=False))

        # 7. External Validation & Comparison (only when experimental labels are provided)
        if has_labels:
            y_true = df_new["pKi"].values
            ml_metrics, mlr_metrics = None, None

            if ml_pred_pki is not None:
                ml_metrics = compute_full_validation_suite(
                    y_true=y_true, y_pred=ml_pred_pki,
                    y_train_mean=train_stats.get("y_train_mean"),
                    y_train_tss=train_stats.get("y_train_tss"),
                    n_train=train_stats.get("n_train"),
                    conformal_hw=hw, active_cutoff_pki=active_cutoff
                )
                ml_metrics.update(compute_bcl2_buffer_classification(y_true, ml_pred_pki))

            if mlr_pred_pki is not None:
                mlr_metrics = compute_full_validation_suite(
                    y_true=y_true, y_pred=mlr_pred_pki,
                    y_train_mean=train_stats.get("y_train_mean"),
                    y_train_tss=train_stats.get("y_train_tss"),
                    n_train=train_stats.get("n_train"),
                    conformal_hw=None, active_cutoff_pki=active_cutoff
                )
                mlr_metrics.update(compute_bcl2_buffer_classification(y_true, mlr_pred_pki))

            if model_choice == "both":
                comp_df = build_mlr_vs_ml_comparison_table(mlr_metrics, ml_metrics)
                print("\n======================================================================")
                print("  BANANA: EXTERNAL VALIDATION COMPARISON: CLASSICAL MLR vs. MULTI-MODAL ML/GNN")
                print("======================================================================")
                print(comp_df.to_string(index=False))
                comp_df.to_csv(os.path.join(out_dir, "BANANA_MLR_vs_Multimodal_Comparison.csv"), index=False)
            elif model_choice == "mlr":
                print("\n--- Classical MLR External Validation Metrics ---")
                for k_name, val in mlr_metrics.items():
                    print(f"  {k_name:34s}: {val}")
                pd.DataFrame([mlr_metrics]).to_csv(os.path.join(out_dir, "BANANA_MLR_Validation_Metrics.csv"), index=False)
            else:
                print("\n--- Multi-Modal ML/GNN External Validation Metrics ---")
                for k_name, val in ml_metrics.items():
                    print(f"  {k_name:34s}: {val}")
                pd.DataFrame([ml_metrics]).to_csv(os.path.join(out_dir, "BANANA_ML_Validation_Metrics.csv"), index=False)

            # Save External Validation Plots
            fig, axes = plt.subplots(1, 3, figsize=(17, 5))
            if mlr_pred_pki is not None:
                axes[0].scatter(y_true, mlr_pred_pki, alpha=0.65, marker="^", color="#ff7f0e", label="Classical MLR")
            if ml_pred_pki is not None:
                axes[0].scatter(y_true, ml_pred_pki, alpha=0.85, marker="o", color="#1f77b4", label="Multi-Modal ML/GNN")
            all_preds = ml_pred_pki if ml_pred_pki is not None else mlr_pred_pki
            lims = [min(y_true.min(), all_preds.min()) - 0.5, max(y_true.max(), all_preds.max()) + 0.5]
            axes[0].plot(lims, lims, "k--")
            axes[0].set_xlabel("Observed Bcl-2 pKi")
            axes[0].set_ylabel("Predicted Bcl-2 pKi")
            axes[0].set_title("BANANA External Parity Plot")
            axes[0].legend()

            y_bin = (y_true >= active_cutoff).astype(int)
            if len(np.unique(y_bin)) == 2:
                if mlr_pred_pki is not None:
                    fpr_r, tpr_r, _ = roc_curve(y_bin, mlr_pred_pki)
                    axes[1].plot(fpr_r, tpr_r, linestyle="--", lw=2, color="#ff7f0e", label="Classical MLR")
                if ml_pred_pki is not None:
                    fpr, tpr, _ = roc_curve(y_bin, ml_pred_pki)
                    axes[1].plot(fpr, tpr, lw=2, color="#2ca02c", label="Multi-Modal ML/GNN")
                axes[1].plot([0, 1], [0, 1], "k:")
                axes[1].set_title("Bcl-2 ROC Curve")
                axes[1].set_xlabel("FPR")
                axes[1].set_ylabel("TPR")
                axes[1].legend()

                if mlr_pred_pki is not None:
                    pr_r, rc_r, _ = precision_recall_curve(y_bin, mlr_pred_pki)
                    axes[2].plot(rc_r, pr_r, linestyle="--", lw=2, color="#ff7f0e", label="Classical MLR")
                if ml_pred_pki is not None:
                    prec, rec, _ = precision_recall_curve(y_bin, ml_pred_pki)
                    axes[2].plot(rec, prec, lw=2, color="#9467bd", label="Multi-Modal ML/GNN")
                axes[2].set_title("Bcl-2 Precision-Recall (RUC) Curve")
                axes[2].set_xlabel("Recall")
                axes[2].set_ylabel("Precision")
                axes[2].legend()

            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"BANANA_Evaluation_Plots_{model_choice}.png"), dpi=300)
            plt.close("all")

        # 8. Local XAI on Top 3 In-Domain Candidates (using highest-weighted GNN in meta-learner)
        if model_choice in ("ml", "both"):
            top_hits = results_sorted[results_sorted["In_Leverage_AD"] | results_sorted["In_kNN_AD"]].head(3)
            if len(top_hits) > 0 and len(gnn_models) > 0:
                explainer = shap.TreeExplainer(tabular_models["ExtraTrees"])

                # Select the GNN family with the largest consensus weight in meta_model
                best_gnn_name = list(gnn_models.keys())[0]
                if learner_names and hasattr(meta_model, "coef_"):
                    gnn_weights = {
                        n: float(w) for n, w in zip(learner_names, meta_model.coef_) if n in gnn_models
                    }
                    if gnn_weights:
                        best_gnn_name = max(gnn_weights, key=gnn_weights.get)
                primary_gnn = gnn_models[best_gnn_name]

                print(f"\n[BANANA XAI] Generating TreeSHAP drivers & {best_gnn_name} atom heatmaps for top {len(top_hits)} hits:")
                for _, row in top_hits.iterrows():
                    mid, smi, orig_i = row["Molecule_ID"], row["Clean_SMILES"], int(row["_orig_idx"])
                    mol_shap = explainer.shap_values(X_sel[orig_i : orig_i + 1])[0]
                    top_f = np.argsort(np.abs(mol_shap))[::-1][:3]
                    drivers = ", ".join([f"{selected_features[i]} ({mol_shap[i]:+.3f})" for i in top_f])
                    mlr_str = f" | MLR={row['MLR_Predicted_pKi']}" if "MLR_Predicted_pKi" in row else ""
                    print(f"  - {mid} | ML Pred={row['ML_Predicted_pKi']} ± {hw:.2f}{mlr_str} | Drivers: {drivers}")
                    visualize_gnn_atom_attributions(
                        primary_gnn, smi, os.path.join(out_dir, f"BANANA_XAI_{mid}_{best_gnn_name}_Heatmap.png")
                    )

        print(f"\n[Done] All BANANA outputs and execution log saved inside: {out_dir}")

    finally:
        sys.stdout = dual_log.terminal_out
        sys.stderr = dual_log.terminal_err
        dual_log.close()


if __name__ == "__main__":
    run_locked_bcl2_evaluation()
