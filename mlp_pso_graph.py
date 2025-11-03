# -*- coding: utf-8 -*-
"""
Train Multilayer Perceptron using Particle Swarm Optimization (PSO)
for predicting Benzene concentration (AirQualityUCI dataset)
with configuration from YAML file, save results to CSV, and generate plots.

สร้าง:
- pso_mlp_results.csv         : บันทึกผลแต่ละ experiment (horizon + architecture)
- โฟลเดอร์ plots/:
    - pso_convergence_*.png   : กราฟ PSO convergence (best train MAE vs iteration)
    - summary_bar.png         : กราฟ bar เปรียบเทียบ mean MAE
    - fold_boxplot.png        : boxplot การกระจาย MAE ของ folds
"""

import argparse
from dataclasses import dataclass
from typing import List, Tuple, Optional
import csv
import os
import datetime

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt


# =========================================================
# Utility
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
        Path ไปยังไฟล์ (.csv หรือ .xlsx)
    input_idxs : List[int]
        index คอลัมน์ input (0-based)
    target_idx : int
        index คอลัมน์ target (0-based)
    sheet_name : Optional[str]
        ถ้าเป็น Excel และมีหลาย sheet สามารถระบุได้

    Returns
    -------
    X_raw : (N, D)
    y_raw : (N,)
    """
    if path.lower().endswith(".xlsx"):
        if sheet_name is not None:
            df = pd.read_excel(path, sheet_name=sheet_name)
        else:
            df = pd.read_excel(path)
    elif path.lower().endswith(".csv"):
        # UCI ใช้ ; คั่นคอลัมน์ และ , เป็น decimal
        df = pd.read_csv(path, sep=";", decimal=",")
    else:
        raise ValueError("Unsupported file format: ต้องเป็น .csv หรือ .xlsx")

    # ลบคอลัมน์ Unnamed ท้าย ๆ ถ้ามี
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # แทน -200 ด้วย NaN แล้วค่อยกรองออกทีหลัง
    df.replace(-200, np.nan, inplace=True)

    # เลือกคอลัมน์ input / target ตาม index (0-based)
    X_raw = df.iloc[:, input_idxs].to_numpy(dtype=float)
    y_raw = df.iloc[:, target_idx].to_numpy(dtype=float)
    return X_raw, y_raw


def make_supervised(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    horizon_days: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    แปลง time-series เป็น supervised:
        X(t) -> y(t + horizon_days * 24)

    สมมติ data เป็นรายชั่วโมง (24 ชม./วัน)
    """
    steps = horizon_days * 24
    N = len(y_raw)
    if N <= steps:
        raise ValueError("Not enough samples for the requested horizon.")

    X = X_raw[: N - steps]
    y = y_raw[steps:]

    # ตัดแถวที่มี NaN ทั้งใน X และ y
    mask = (~np.isnan(X).any(axis=1)) & (~np.isnan(y))
    return X[mask], y[mask]


def standardize_train_val(
    X_train: np.ndarray,
    X_val: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    standardize ด้วย mean/std จาก train แล้ว apply ให้ val
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0.0] = 1.0

    return (X_train - mean) / std, (X_val - mean) / std


# =========================================================
# MLP (forward only)
# =========================================================

class MLPStructure:
    def __init__(self, layer_sizes: List[int]):
        """
        layer_sizes: [input_dim, h1, h2, ..., output_dim]
        """
        self.layer_sizes = list(layer_sizes)
        self.weight_shapes = []
        self.bias_shapes = []

        for i in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[i]
            out_dim = layer_sizes[i + 1]
            self.weight_shapes.append((in_dim, out_dim))
            self.bias_shapes.append((out_dim,))

        # prepare slices for decode vector -> (W, b)
        self.slices = []
        offset = 0
        for (in_dim, out_dim), b_shape in zip(
            self.weight_shapes, self.bias_shapes
        ):
            w_size = in_dim * out_dim
            b_size = b_shape[0]
            self.slices.append(
                (offset, offset + w_size, offset + w_size, offset + w_size + b_size)
            )
            offset += w_size + b_size

        self.total_params = offset  # จำนวน weight ทั้งหมด

    def decode(self, position: np.ndarray):
        """แปลง vector 1D เป็น list (W, b) ของแต่ละ layer"""
        params = []
        for (in_dim, out_dim), (sw, ew, sb, eb) in zip(
            self.weight_shapes, self.slices
        ):
            W = position[sw:ew].reshape((in_dim, out_dim))
            b = position[sb:eb].reshape((out_dim,))
            params.append((W, b))
        return params

    def forward(self, X: np.ndarray, position: np.ndarray) -> np.ndarray:
        """feed-forward ด้วยน้ำหนักชุด position"""
        params = self.decode(position)
        a = X
        for layer_idx, (W, b) in enumerate(params):
            z = a @ W + b
            if layer_idx < len(params) - 1:
                a = np.tanh(z)  # hidden layers
            else:
                a = z           # output layer (linear)
        return a


# =========================================================
# PSO
# =========================================================

@dataclass
class PSOParams:
    swarm_size: int = 30
    max_iters: int = 50
    w: float = 0.72
    c1: float = 1.49
    c2: float = 1.49
    v_max: float = 0.3


def pso_optimize_mlp(
    mlp: MLPStructure,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pso_params: PSOParams,
    random_state: int = 0,
    verbose: bool = False,
    history_label: Optional[str] = None,
    save_history_plot: bool = False,
):
    """
    แต่ละ particle = น้ำหนักเต็มทั้ง network
    objective = MAE บน training set

    ถ้า save_history_plot=True และ history_label != None
    จะเซฟรูป convergence (best train MAE vs iteration) ลงโฟลเดอร์ plots/
    """
    rng = np.random.RandomState(random_state)
    dim = mlp.total_params
    S = pso_params.swarm_size

    pos = rng.uniform(-1.0, 1.0, size=(S, dim))
    vel = rng.uniform(-0.1, 0.1, size=(S, dim))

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

        # update velocity
        r1 = rng.rand(S, dim)
        r2 = rng.rand(S, dim)
        vel = (
            pso_params.w * vel
            + pso_params.c1 * r1 * (pbest_pos - pos)
            + pso_params.c2 * r2 * (gbest_pos - pos)
        )
        vel = np.clip(vel, -pso_params.v_max, pso_params.v_max)

        # update position
        pos = pos + vel

    # สร้างรูป convergence ถ้าต้องการ
    if save_history_plot and history_label is not None:
        os.makedirs("plots", exist_ok=True)
        plt.figure()
        plt.plot(history)
        plt.xlabel("Iteration")
        plt.ylabel("Best train MAE")
        plt.title(f"PSO Convergence ({history_label})")
        plt.grid(True)
        plt.tight_layout()
        fname = f"plots/pso_convergence_{history_label}.png"
        plt.savefig(fname)
        plt.close()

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
    verbose: bool = True,
    exp_name: Optional[str] = None,
    save_history_plot_for_first_fold: bool = False,
):
    """
    k-fold cross-validation สำหรับ MLP+PSO

    exp_name ใช้เป็น prefix ชื่อรูป
    ถ้า save_history_plot_for_first_fold=True จะเซฟรูป convergence ของ fold แรก
    """
    n_samples = X.shape[0]
    folds = make_kfold_indices(
        n_samples, k, shuffle=True, random_state=random_state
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

        X_train_n, X_val_n = standardize_train_val(X_train, X_val)

        if verbose:
            print(
                f"  Fold {fold_idx+1}/{k} "
                f"(train {len(train_idx)}, val {len(val_idx)})"
            )

        # สร้าง label สำหรับกราฟ
        if exp_name is not None:
            history_label = f"{exp_name}_fold{fold_idx+1}"
        else:
            history_label = None

        best_pos, best_fit, history = pso_optimize_mlp(
            mlp,
            X_train_n,
            y_train,
            pso_params=pso_params,
            random_state=random_state + fold_idx,
            verbose=verbose,
            history_label=history_label,
            save_history_plot=(
                save_history_plot_for_first_fold and fold_idx == 0
            ),
        )

        y_val_pred = mlp.forward(X_val_n, best_pos).reshape(-1)
        val_mae = mae(y_val, y_val_pred)
        fold_maes.append(val_mae)

        if verbose:
            print(f"    -> Fold val MAE = {val_mae:.4f}\n")

    fold_maes = np.array(fold_maes)
    return fold_maes, float(fold_maes.mean()), float(fold_maes.std())


# =========================================================
# Config + Save results
# =========================================================

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


RESULTS_HEADER = [
    "timestamp",
    "dataset_path",
    "horizon_days",
    "architecture",
    "n_folds",
    "swarm_size",
    "max_iters",
    "w",
    "c1",
    "c2",
    "v_max",
    "mean_mae",
    "std_mae",
    "fold_maes",
    "random_seed",
]


def append_result_row(csv_path: str, row: dict):
    """
    เพิ่ม 1 แถวลงในไฟล์ CSV (ถ้าไฟล์ยังไม่มีก็เขียน header ให้ด้วย)
    """
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_HEADER)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# =========================================================
# Plot summary: bar chart & boxplot
# =========================================================

def plot_summary_bar(csv_path: str):
    """
    อ่านผลจาก CSV แล้ววาด bar chart เปรียบเทียบ Mean MAE
    แต่ละแท่ง = 1 combination (architecture + horizon)
    """
    if not os.path.isfile(csv_path):
        print(f"[WARN] CSV not found for summary_bar: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("[WARN] Empty CSV, skip summary_bar.")
        return

    # เตรียม label แกน x เป็น "arch (Xd)"
    labels = [
        f"{arch} ({h}d)"
        for arch, h in zip(df["architecture"].astype(str), df["horizon_days"])
    ]
    x = np.arange(len(labels))
    mean_mae = df["mean_mae"].astype(float).to_numpy()

    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.bar(x, mean_mae)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("Mean MAE (µg/m³)")
    plt.title("PSO-MLP Mean MAE per Model (architecture + horizon)")
    plt.grid(axis="y", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/summary_bar.png")
    plt.close()


def plot_boxplot(csv_path: str):
    """
    อ่านผลจาก CSV แล้ววาด boxplot ของ fold MAEs
    """
    if not os.path.isfile(csv_path):
        print(f"[WARN] CSV not found for boxplot: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("[WARN] Empty CSV, skip boxplot.")
        return

    all_data = []
    labels = []
    for _, row in df.iterrows():
        maes = [float(x) for x in str(row["fold_maes"]).split()]
        all_data.append(maes)
        labels.append(f"{row['architecture']} ({row['horizon_days']}d)")

    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.boxplot(all_data, labels=labels)
    plt.ylabel("Validation MAE (µg/m³)")
    plt.title("10-fold Validation MAE Distribution per Model")
    plt.grid(axis="y", alpha=0.5)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("plots/fold_boxplot.png")
    plt.close()


# =========================================================
# Main experiment
# =========================================================

def run_experiments_from_config(config: dict):
    # seed
    seed = config.get("random_seed", 42)
    set_seed(seed)

    # config sections
    data_cfg = config["dataset"]
    mlp_cfg = config["mlp"]
    pso_cfg = config["pso"]
    results_cfg = config.get("results", {})

    data_path = data_cfg["path"]
    input_attrs = data_cfg["input_attrs"]
    target_attr = data_cfg["target_attr"]
    horizons = data_cfg["horizons_days"]
    n_folds = data_cfg["cross_validation_folds"]
    sheet_name = data_cfg.get("sheet_name", None)

    architectures = mlp_cfg["architectures"]

    pso_params = PSOParams(
        swarm_size=pso_cfg["swarm_size"],
        max_iters=pso_cfg["max_iters"],
        w=pso_cfg["inertia_weight"],
        c1=pso_cfg["c1"],
        c2=pso_cfg["c2"],
        v_max=pso_cfg["v_max"],
    )

    results_csv_path = results_cfg.get("csv_path", "pso_mlp_results.csv")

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
    print(f"Results CSV         : {results_csv_path}")
    print("====================================\n")

    # โหลด data
    X_raw, y_raw = load_airquality(
        path=data_path,
        input_idxs=input_attrs,
        target_idx=target_attr,
        sheet_name=sheet_name,
    )

    # loop ทีละ horizon
    for horizon in horizons:
        print("=" * 70)
        print(f"Forecast horizon: {horizon} days ahead")

        X, y = make_supervised(X_raw, y_raw, horizon_days=horizon)
        print(
            f"  After preprocessing: {X.shape[0]} samples, {X.shape[1]} features\n"
        )

        # loop ทีละ architecture
        for arch in architectures:
            print("-" * 70)
            print(f"Architecture: {arch}")
            arch_list = list(arch)
            exp_name = f"h{horizon}_arch{'-'.join(map(str, arch_list))}"

            fold_maes, mean_mae, std_mae = cross_validate_pso_mlp(
                X,
                y,
                layer_sizes=arch_list,
                pso_params=pso_params,
                k=n_folds,
                random_state=seed,
                verbose=True,
                exp_name=exp_name,
                save_history_plot_for_first_fold=True,
            )
            print(f"Result horizon={horizon} days, arch={arch}:")
            print(f"  Fold MAEs: {fold_maes}")
            print(f"  Mean MAE = {mean_mae:.4f}, Std = {std_mae:.4f}\n")

            # เตรียม row เก็บลง CSV
            row = {
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "dataset_path": data_path,
                "horizon_days": horizon,
                "architecture": "-".join(map(str, arch_list)),
                "n_folds": n_folds,
                "swarm_size": pso_params.swarm_size,
                "max_iters": pso_params.max_iters,
                "w": pso_params.w,
                "c1": pso_params.c1,
                "c2": pso_params.c2,
                "v_max": pso_params.v_max,
                "mean_mae": f"{mean_mae:.6f}",
                "std_mae": f"{std_mae:.6f}",
                "fold_maes": " ".join(f"{x:.6f}" for x in fold_maes),
                "random_seed": seed,
            }
            append_result_row(results_csv_path, row)

    # หลังจากจบ experiments ทั้งหมด วาด summary plots
    print("Generating summary plots from CSV results...")
    plot_summary_bar(results_csv_path)
    plot_boxplot(results_csv_path)
    print("Plots saved in 'plots/' directory.")


# =========================================================
# Entry point
# =========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train MLP using PSO for Benzene prediction (AirQualityUCI) "
            "with YAML config, save results to CSV, and generate plots."
        )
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
