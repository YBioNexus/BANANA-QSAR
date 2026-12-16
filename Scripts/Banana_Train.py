#!/usr/bin/env python3
import os
import warnings

# Propagate warning suppression to all joblib worker subprocesses
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore")
warnings.filterwarnings(
    "ignore",
    message=r".*sklearn\.utils\.parallel\.delayed.*",
    category=UserWarning,
)

import sys
import copy
import glob
import shutil
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

try:
    import readline
except ImportError:
    readline = None

from sklearn.base import clone
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict
from sklearn.metrics import (
    r2_score, mean_squared_error, roc_curve,
    accuracy_score, precision_score, recall_score, matthews_corrcoef
)

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

# Anchor paths automatically to Scripts/ and sibling working/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_WORKING_DIR = os.path.join(PARENT_DIR, "working")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qsar_core import (
    SEED, DEVICE, load_and_curate_dataset, scaffold_split,
    compute_hybrid_descriptors, mol_to_pyg_graph, GNN_REGISTRY,
    fit_classical_mlr, predict_classical_mlr,
    fit_dual_applicability_domain, evaluate_dual_ad_and_uncertainty,
    compute_full_validation_suite, build_mlr_vs_ml_comparison_table
)