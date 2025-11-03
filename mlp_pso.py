# -*- coding: utf-8 -*-
"""
Train Multilayer Perceptron using Particle Swarm Optimization (PSO)
for predicting Benzene concentration (AirQualityUCI dataset)
with configuration from YAML file.

- รองรับไฟล์ .csv และ .xlsx
- ใช้ config.yaml ตั้งค่า:
    - path dataset
    - input attributes
    - target attribute
    - horizons (วันล่วงหน้า)
    - architectures ของ MLP
    - PSO parameters
    - จำนวน folds สำหรับ cross-validation
"""

import argparse
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import yaml


# =========================================================
# Utility functions
# =========================================================

def set_seed(seed: int = 42):
    np.random.seed(seed)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))


# =========================================================
# Data loading & preprocessing
# =========================================================

def load_airquality(
    path: str,
    input_idxs: List[int],
    target_idx: int,
    sheet_name: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load AirQualityUCI dataset (รองรับทั้ง CSV และ Excel).

    Parameters
    ----------
    path : str
        Path ไปยังไฟล์ AirQualityUCI (.csv หรือ .xlsx)
    input_idxs : List[int]
        list ของ index คอลัมน์ที่จะใช้เป็น input (0-based)
    target_idx : int
        index ของคอลัมน์ target (0-based)
    sheet_name : Optional[str]
        ถ้าเป็น Excel และต้องการระบุชื่อ sheet

    Returns
    -------
    X_raw : np.ndarray, shape (N, D)
        ข้อมูล input
    y_raw : np.ndarray, shape (N,)
        ข้อมูล target (Benzene)
    """
    # เลือกวิธีอ่านตามนามสกุล
    if path.lower().endswith(".xlsx"):
        if sheet_name is not None:
            df = pd.read_excel(path, sheet_name=sheet_name)
        else:
            df = pd.read_excel(path)
    elif path.lower().endswith(".csv"):
        # AirQualityUCI ปกติเป็น ; คั่นคอลัมน์ และใช้ , เป็น decimal
        df = pd.read_csv(path, sep=";", decimal=",")
    else:
        raise ValueError("Unsupported file format: ต้องเป็น .csv หรือ .xlsx")

    # ลบคอลัมน์ Unnamed ที่มักจะเป็นคอลัมน์ว่างท้าย ๆ
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # แทน missing value -200 ด้วย NaN แล้วจัดการทีหลัง
    df.replace(-200, np.nan, inplace=True)

    # เลือกคอลัมน์ input และ target ตาม index (0-based)
    X_raw = df.iloc[:, input_idxs].to_numpy(dtype=float)
    y_raw = df.iloc[:, target_idx].to_numpy(dtype=float)

    return X_raw, y_raw


def make_supervised(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    horizon_days: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert time-series to supervised learning with given horizon in days.
    สมมติข้อมูลเป็นรายชั่วโมง -> 24 samples ต่อวัน

    X(t) -> y(t + horizon_days * 24)
    """
    steps = horizon_days * 24
    N = len(y_raw)
    if N <= steps:
        raise ValueError("Not enough samples for the requested horizon.")

    # Align input (t) กับ output (t + steps)
    X = X_raw[: N - steps]
    y = y_raw[steps:]

    # ตัดแถวที่มี NaN ทั้งใน X และ y
    mask = (~np.isnan(X).any(axis=1)) & (~np.isnan(y))
    X = X[mask]
    y = y[mask]

    return X, y


def standardize_train_val(
    X_train: np.ndarray,
    X_val: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standardization: z = (x - mean) / std
    fit บน train แล้ว apply กับ val
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0.0] = 1.0

    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std
    return X_train_n, X_val_n


# =========================================================
# MLP Model (forward only)
# =========================================================

class MLPStructure:
    def __init__(self, layer_sizes: List[int]):
        """
        layer_sizes: [input_dim, h1, h2, ..., output_dim]
        """
        self.layer_sizes = list(layer_sizes)
        self.weight_shapes = []
        self.bias_shapes = []

        # บันทึก shape ของ weight/bias สำหรับแต่ละ layer
        for i in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[i]
            out_dim = layer_sizes[i + 1]
            self.weight_shapes.append((in_dim, out_dim))
            self.bias_shapes.append((out_dim,))

        # เตรียม slice index สำหรับ decode vector -> (W, b)
        self.slices = []
        offset = 0
        for (in_dim, out_dim), b_shape in zip(
            self.weight_shapes,
            self.bias_shapes
        ):
            w_size = in_dim * out_dim
            b_size = b_shape[0]
            self.slices.append(
                (offset, offset + w_size, offset + w_size, offset + w_size + b_size)
            )
            offset += w_size + b_size

        # จำนวนพารามิเตอร์ทั้งหมดของ MLP
        self.total_params = offset

    def decode(self, position: np.ndarray):
        """แปลง vector 1D เป็น list ของ (W, b) ตามแต่ละ layer"""
        params = []
        for (in_dim, out_dim), (sw, ew, sb, eb) in zip(
            self.weight_shapes,
            self.slices
        ):
            W = position[sw:ew].reshape((in_dim, out_dim))
            b = position[sb:eb].reshape((out_dim,))
            params.append((W, b))
        return params

    def forward(self, X: np.ndarray, position: np.ndarray) -> np.ndarray:
        """feed-forward MLP ด้วยน้ำหนักใน vector position"""
        params = self.decode(position)
        a = X
        for layer_idx, (W, b) in enumerate(params):
            z = a @ W + b
            if layer_idx < len(params) - 1:
                # Hidden layers -> tanh activation
                a = np.tanh(z)
            else:
                # Output layer -> linear (regression)
                a = z
        return a


# =========================================================
# PSO
# =========================================================

@dataclass
class PSOParams:
    swarm_size: int = 30
    max_iters: int = 50
    w: float = 0.72    # inertia weight
    c1: float = 1.49   # cognitive coeff
    c2: float = 1.49   # social coeff
    v_max: float = 0.3 # จำกัดความเร็วของ particle


def pso_optimize_mlp(
    mlp: MLPStructure,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pso_params: PSOParams,
    random_state: int = 0,
    verbose: bool = False
):
    """
    Train MLP ด้วย PSO:
    - แต่ละ particle แทนชุดน้ำหนักเต็ม ๆ ของ MLP
    - objective = MAE บน training set
    """
    rng = np.random.RandomState(random_state)
    dim = mlp.total_params
    S = pso_params.swarm_size

    # Initial positions และ velocities
    pos = rng.uniform(-1.0, 1.0, size=(S, dim))
    vel = rng.uniform(-0.1, 0.1, size=(S, dim))

    # personal best และ global best
    pbest_pos = pos.copy()
    pbest_fit = np.full(S, np.inf)
    gbest_pos = pos[0].copy()
    gbest_fit = np.inf

    history = []

    for it in range(pso_params.max_iters):
        for i in range(S):
            y_pred = mlp.forward(X_train, pos[i]).reshape(-1)
            fit = mae(y_train, y_pred)

            # personal best
            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = pos[i].copy()

            # global best
            if fit < gbest_fit:
                gbest_fit = fit
                gbest_pos = pos[i].copy()

        history.append(gbest_fit)

        if verbose and (it % 10 == 0 or it == pso_params.max_iters - 1):
            print(
                f"    Iter {it+1:3d}/{pso_params.max_iters}, "
                f"best train MAE = {gbest_fit:.4f}"
            )

        # Update velocity & position
        r1 = rng.rand(S, dim)
        r2 = rng.rand(S, dim)
        vel = (
            pso_params.w * vel
            + pso_params.c1 * r1 * (pbest_pos - pos)
            + pso_params.c2 * r2 * (gbest_pos - pos)
        )

        # Clip velocity
        vel = np.clip(vel, -pso_params.v_max, pso_params.v_max)

        # Update position
        pos = pos + vel

    return gbest_pos, gbest_fit, history


# =========================================================
# K-fold cross-validation
# =========================================================

def make_kfold_indices(
    n_samples: int,
    k: int,
    shuffle: bool = True,
    random_state: int = 0
):
    """แบ่ง index เป็น k folds"""
    idx = np.arange(n_samples)
    if shuffle:
        rng = np.random.RandomState(random_state)
        rng.shuffle(idx)

    fold_sizes = np.full(k, n_samples // k, dtype=int)
    fold_sizes[: n_samples % k] += 1

    folds = []
    current = 0
    for fs in fold_sizes:
        folds.append(idx[current: current + fs])
        current += fs
    return folds


def cross_validate_pso_mlp(
    X: np.ndarray,
    y: np.ndarray,
    layer_sizes: List[int],
    pso_params: PSOParams,
    k: int = 10,
    random_state: int = 0,
    verbose: bool = True
):
    """
    ทำ k-fold cross-validation สำหรับ MLP+PSO
    """
    n_samples = X.shape[0]
    folds = make_kfold_indices(
        n_samples,
        k,
        shuffle=True,
        random_state=random_state
    )
    mlp = MLPStructure(layer_sizes)

    fold_maes = []

    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        train_idx = np.hstack(
            [folds[i] for i in range(k) if i != fold_idx]
        )

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Standardization
        X_train_n, X_val_n = standardize_train_val(X_train, X_val)

        if verbose:
            print(
                f"  Fold {fold_idx+1}/{k} "
                f"(train {len(train_idx)}, val {len(val_idx)})"
            )

        # Train ด้วย PSO บน train fold
        best_pos, best_fit, history = pso_optimize_mlp(
            mlp,
            X_train_n,
            y_train,
            pso_params=pso_params,
            random_state=random_state + fold_idx,
            verbose=verbose,
        )

        # Evaluate บน validation fold
        y_val_pred = mlp.forward(X_val_n, best_pos).reshape(-1)
        val_mae = mae(y_val, y_val_pred)
        fold_maes.append(val_mae)

        if verbose:
            print(f"    -> Fold val MAE = {val_mae:.4f}\n")

    fold_maes = np.array(fold_maes)
    return fold_maes, float(fold_maes.mean()), float(fold_maes.std())


# =========================================================
# Config loading
# =========================================================

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# =========================================================
# Main experiment (จาก config)
# =========================================================

def run_experiments_from_config(config: dict):
    # ตั้งค่า random seed
    seed = config.get("random_seed", 42)
    set_seed(seed)

    # ดึงส่วนต่าง ๆ จาก config
    data_cfg = config["dataset"]
    mlp_cfg = config["mlp"]
    pso_cfg = config["pso"]

    data_path = data_cfg["path"]
    input_attrs = data_cfg["input_attrs"]     # list of indices (0-based)
    target_attr = data_cfg["target_attr"]     # single index (0-based)
    horizons = data_cfg["horizons_days"]      # list ของวันล่วงหน้า
    n_folds = data_cfg["cross_validation_folds"]
    sheet_name = data_cfg.get("sheet_name", None)

    architectures = mlp_cfg["architectures"]  # list ของ [in, h1, ..., out]

    pso_params = PSOParams(
        swarm_size=pso_cfg["swarm_size"],
        max_iters=pso_cfg["max_iters"],
        w=pso_cfg["inertia_weight"],
        c1=pso_cfg["c1"],
        c2=pso_cfg["c2"],
        v_max=pso_cfg["v_max"],
    )

    print("========== CONFIG SUMMARY ==========")
    print(f"Dataset path        : {data_path}")
    print(f"Input attributes    : {input_attrs}")
    print(f"Target attribute    : {target_attr}")
    print(f"Horizons (days)     : {horizons}")
    print(f"Cross-val folds     : {n_folds}")
    print(f"Architectures       : {architectures}")
    print(f"PSO params          : {pso_params}")
    print(f"Random seed         : {seed}")
    if sheet_name is not None:
        print(f"Excel sheet name    : {sheet_name}")
    print("====================================\n")

    # โหลดข้อมูลดิบ
    X_raw, y_raw = load_airquality(
        path=data_path,
        input_idxs=input_attrs,
        target_idx=target_attr,
        sheet_name=sheet_name,
    )

    # รันแต่ละ horizon
    for horizon in horizons:
        print("=" * 70)
        print(f"Forecast horizon: {horizon} days ahead")

        # แปลงเป็น supervised สำหรับ horizon นี้
        X, y = make_supervised(X_raw, y_raw, horizon_days=horizon)
        print(f"  After preprocessing: {X.shape[0]} samples, {X.shape[1]} features\n")

        # ลองทุก architecture
        for arch in architectures:
            print("-" * 70)
            print(f"Architecture: {arch}")
            fold_maes, mean_mae, std_mae = cross_validate_pso_mlp(
                X,
                y,
                layer_sizes=list(arch),
                pso_params=pso_params,
                k=n_folds,
                random_state=seed,
                verbose=True,
            )
            print(f"Result horizon={horizon} days, arch={arch}:")
            print(f"  Fold MAEs: {fold_maes}")
            print(f"  Mean MAE = {mean_mae:.4f}, Std = {std_mae:.4f}\n")


# =========================================================
# Entry point
# =========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train MLP using PSO for Benzene prediction (AirQualityUCI) with YAML config."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_experiments_from_config(cfg)
