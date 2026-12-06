#!/usr/bin/env python3
"""Generate publication-grade report & slide figures with readable labels and descriptive filenames.

Outputs inside `--fig-dir` (default: `figures/`):
  - shufflenetv2_accuracy_comparison.png        (Top-1 & Top-5 bar comparison with delta vs Baseline)
  - shufflenetv2_train_loss_curve.png           (Standalone Train Loss convergence curve)
  - shufflenetv2_val_top1_curve.png             (Standalone Validation Top-1 convergence curve)
  - shufflenetv2_train_val_curves_combined.png  (Side-by-side Train Loss & Val Top-1 panel)
  - shufflenetv2_params_vs_top1_tradeoff.png    (Inference Parameters vs Validation Top-1 scatter)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd


# Human-readable labels for charts & legends (never use bare E0/E1a/E1b codes!)
DISPLAY_LABELS: Dict[str, str] = {
    "E0": "ShuffleNetV2 x1.0 Baseline",
    "E0b": "Baseline (batch=128 对照)",
    "E1a": "+ SE (Stages 2–4, r=8)",
    "E1b": "+ ECA (Stages 2–4, 消融)",
    "E1c": "+ SE (Stage 4, 位置消融)",
    "E2a": "+ ColorJitter + RandomErasing",
    "E2b": "+ Mixup (α=0.4, 消融)",
    "E3a": "+ ResNet-50 KD (T=4, α=0.5)",
    "E3b": "+ KD 温度消融 (T=1, α=0.5)",
    "E4a": "+ Label Smoothing (ε=0.1)",
    "E4b": "+ Dropout (p=0.2, 消融)",
    "E5": "正向组合方案 (SE + LS + KD)",
}

# Consistent color palette across all charts
EXP_COLORS: Dict[str, str] = {
    "E0": "#334155",
    "E0b": "#94A3B8",
    "E1a": "#2563EB",
    "E1b": "#DC2626",
    "E1c": "#0EA5E9",
    "E2a": "#16A34A",
    "E2b": "#EA580C",
    "E3a": "#7C3AED",
    "E3b": "#A855F7",
    "E4a": "#0D9488",
    "E4b": "#14B8A6",
    "E5": "#B45309",
}


def configure_fonts() -> None:
    """Configure clean CJK-capable sans-serif fonts with fallback."""
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def get_display_label(exp_id: str, fallback_name: str | None = None) -> str:
    if exp_id in DISPLAY_LABELS:
        return DISPLAY_LABELS[exp_id]
    if fallback_name and str(fallback_name).strip():
        return str(fallback_name).strip()
    return exp_id


def get_color(exp_id: str, idx: int) -> str:
    if exp_id in EXP_COLORS:
        return EXP_COLORS[exp_id]
    palette = ["#2563EB", "#DC2626", "#16A34A", "#7C3AED", "#EA580C", "#0D9488"]
    return palette[idx % len(palette)]


def plot_bar_comparison(df: pd.DataFrame, out_path: Path) -> None:
    df = df.copy()
    df["Top-1(%)"] = pd.to_numeric(df["Top-1(%)"], errors="coerce")
    df["Top-5(%)"] = pd.to_numeric(df["Top-5(%)"], errors="coerce")
    df = df.dropna(subset=["Top-1(%)"])
    if df.empty:
        return

    base_rows = df[df["实验编号"].astype(str).str.upper() == "E0"]
    base_top1 = float(base_rows.iloc[0]["Top-1(%)"]) if not base_rows.empty else None

    labels = [
        get_display_label(str(row["实验编号"]), str(row.get("模型/配置", "")))
        for _, row in df.iterrows()
    ]

    fig_w = max(9.5, 2.8 * len(df))
    fig, ax = plt.subplots(figsize=(fig_w, 5.6), dpi=180)
    x = list(range(len(df)))
    width = 0.34

    bars1 = ax.bar(
        [i - width / 2 for i in x],
        df["Top-1(%)"],
        width=width,
        label="Top-1 Accuracy (%)",
        color="#2563EB",
        edgecolor="#1E3A8A",
        linewidth=0.6,
    )
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        df["Top-5(%)"],
        width=width,
        label="Top-5 Accuracy (%)",
        color="#93C5FD",
        edgecolor="#3B82F6",
        linewidth=0.6,
    )

    if base_top1 is not None:
        ax.axhline(
            base_top1,
            color="#DC2626",
            linestyle="--",
            linewidth=1.3,
            label=f"Baseline Top-1 ({base_top1:.2f}%)",
        )

    for (bar, val, exp_id) in zip(bars1, df["Top-1(%)"], df["实验编号"].astype(str)):
        if base_top1 is not None and exp_id.upper() != "E0":
            delta_txt = f"\n({val - base_top1:+.2f}%)"
        else:
            delta_txt = ""
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{val:.2f}%{delta_txt}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    for bar, val in zip(bars2, df["Top-5(%)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%) on Full 50k ImageNet-1K Val", fontsize=11)
    ax.set_title("ShuffleNetV2 x1.0 受控实验与消融精度对比（ImageNet-1K 20% 训练集 / 完整 50k 验证集）", fontsize=12.5, fontweight="bold", pad=12)
    ymax = min(100.0, float(df["Top-5(%)"].max()) + 16.0)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_params_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    df = df.copy()
    df["Top-1(%)"] = pd.to_numeric(df["Top-1(%)"], errors="coerce")
    df["参数量(M)"] = pd.to_numeric(df["参数量(M)"], errors="coerce")
    df = df.dropna(subset=["Top-1(%)", "参数量(M)"])
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=180)
    p_min, p_max = float(df["参数量(M)"].min()), float(df["参数量(M)"].max())
    t_min, t_max = float(df["Top-1(%)"].min()), float(df["Top-1(%)"].max())
    x_pad = max(0.06, (p_max - p_min) * 0.28)
    y_pad = max(0.6, (t_max - t_min) * 0.30)

    for idx, (_, row) in enumerate(df.iterrows()):
        exp_id = str(row["实验编号"])
        label = get_display_label(exp_id, str(row.get("模型/配置", "")))
        color = get_color(exp_id, idx)
        px = float(row["参数量(M)"])
        py = float(row["Top-1(%)"])

        ax.scatter(px, py, s=110, color=color, edgecolors="#0F172A", linewidth=0.9, zorder=4)

        # Smart label placement to avoid overlap when params are nearly identical (e.g. Baseline vs ECA)
        if exp_id == "E1b":
            xytext, va = (10, -16), "top"
        elif exp_id == "E1a":
            xytext, va = (-10, 10), "bottom"
            ha = "right"
        else:
            xytext, va = (10, 8), "bottom"
            ha = "left"
        if exp_id != "E1a":
            ha = "left"

        ax.annotate(
            f"{label}\n({px:.3f}M, {py:.2f}%)",
            (px, py),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=9,
            fontweight="bold",
            color=color,
        )

    ax.set_xlim(p_min - x_pad * 0.5, p_max + x_pad * 1.1)
    ax.set_ylim(t_min - y_pad, t_max + y_pad)
    ax.set_xlabel("推理参数量 / Inference Parameters (M)", fontsize=11)
    ax.set_ylabel("完整 50k 验证集 Top-1 Accuracy (%)", fontsize=11)
    ax.set_title("ShuffleNetV2 x1.0 参数量与验证集精度权衡对比", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.55)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _load_histories(outputs_dir: Path, label_map: Dict[str, str]):
    histories = []
    for idx, h_path in enumerate(sorted(outputs_dir.glob("*/history.csv"))):
        exp_id = h_path.parent.name
        hdf = pd.read_csv(h_path)
        if hdf.empty:
            continue
        label = get_display_label(exp_id, label_map.get(exp_id))
        color = get_color(exp_id, idx)
        histories.append((exp_id, label, color, hdf))
    return histories


def plot_training_curves(outputs_dir: Path, fig_dir: Path, label_map: Dict[str, str]) -> None:
    histories = _load_histories(outputs_dir, label_map)
    if not histories:
        return

    # 1. Standalone Train Loss curve
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    for _exp_id, label, color, hdf in histories:
        ax.plot(
            hdf["epoch"],
            pd.to_numeric(hdf["train_loss"], errors="coerce"),
            label=label,
            color=color,
            linewidth=2.0,
        )
    ax.set_title("训练损失收敛曲线（Train Loss, 60 Epochs）", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Training Cross-Entropy Loss", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "shufflenetv2_train_loss_curve.png")
    plt.close(fig)

    # 2. Standalone Validation Top-1 curve
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    for _exp_id, label, color, hdf in histories:
        val_df = hdf.copy()
        val_df["val_top1"] = pd.to_numeric(val_df["val_top1"], errors="coerce")
        val_df = val_df.dropna(subset=["val_top1"])
        if not val_df.empty:
            final_val = float(val_df.iloc[-1]["val_top1"])
            ax.plot(
                val_df["epoch"],
                val_df["val_top1"],
                label=f"{label}  (最终 {final_val:.2f}%)",
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=3.5,
            )
    ax.set_title("验证集 Top-1 准确率收敛曲线（完整 50k ImageNet-1K Val）", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Validation Top-1 Accuracy (%)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "shufflenetv2_val_top1_curve.png")
    plt.close(fig)

    # 3. Combined side-by-side panel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=180)
    for _exp_id, label, color, hdf in histories:
        ax1.plot(
            hdf["epoch"],
            pd.to_numeric(hdf["train_loss"], errors="coerce"),
            label=label,
            color=color,
            linewidth=2.0,
        )
        val_df = hdf.copy()
        val_df["val_top1"] = pd.to_numeric(val_df["val_top1"], errors="coerce")
        val_df = val_df.dropna(subset=["val_top1"])
        if not val_df.empty:
            final_val = float(val_df.iloc[-1]["val_top1"])
            ax2.plot(
                val_df["epoch"],
                val_df["val_top1"],
                label=f"{label} ({final_val:.2f}%)",
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=3.2,
            )

    ax1.set_title("训练损失收敛曲线（Train Loss）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Loss", fontsize=10.5)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=9, frameon=True)

    ax2.set_title("验证集 Top-1 收敛曲线（完整 50k Val）", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10.5)
    ax2.set_ylabel("Top-1 Accuracy (%)", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "shufflenetv2_train_val_curves_combined.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot experiment summary figures for report and slides.")
    parser.add_argument("--log-csv", type=Path, default=Path("records/experiment_log.csv"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    configure_fonts()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    label_map: Dict[str, str] = {}

    if args.log_csv.is_file():
        df = pd.read_csv(args.log_csv)
        if not df.empty:
            for _, row in df.iterrows():
                label_map[str(row["实验编号"])] = str(row.get("模型/配置", ""))
            plot_bar_comparison(df, args.fig_dir / "shufflenetv2_accuracy_comparison.png")
            plot_params_tradeoff(df, args.fig_dir / "shufflenetv2_params_vs_top1_tradeoff.png")
            print(f"Saved comparison & tradeoff charts to {args.fig_dir}")
        else:
            print(f"{args.log_csv} has no experiment rows yet.")

    if args.outputs_dir.is_dir():
        plot_training_curves(args.outputs_dir, args.fig_dir, label_map)
        print(f"Saved training/validation curve charts to {args.fig_dir}")


if __name__ == "__main__":
    main()
