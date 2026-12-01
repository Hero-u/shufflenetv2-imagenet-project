#!/usr/bin/env python3
"""Generate clean report & slide figures from records/experiment_log.csv and outputs/*/history.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_bar_comparison(df: pd.DataFrame, out_path: Path) -> None:
    df = df.copy()
    df["Top-1(%)"] = pd.to_numeric(df["Top-1(%)"], errors="coerce")
    df["Top-5(%)"] = pd.to_numeric(df["Top-5(%)"], errors="coerce")
    df = df.dropna(subset=["Top-1(%)"])
    if df.empty:
        return

    base_rows = df[df["实验编号"].astype(str).str.upper() == "E0"]
    base_top1 = float(base_rows.iloc[0]["Top-1(%)"]) if not base_rows.empty else None

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    x = range(len(df))
    width = 0.36
    bars1 = ax.bar([i - width / 2 for i in x], df["Top-1(%)"], width=width, label="Top-1 (%)", color="#2563EB")
    bars2 = ax.bar([i + width / 2 for i in x], df["Top-5(%)"], width=width, label="Top-5 (%)", color="#93C5FD")

    if base_top1 is not None:
        ax.axhline(base_top1, color="#DC2626", linestyle="--", linewidth=1.2, label=f"E0 Baseline Top-1 ({base_top1:.2f}%)")

    for bar, val in zip(bars1, df["Top-1(%)"]):
        delta_txt = f"\n({val - base_top1:+.2f})" if base_top1 is not None else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{val:.2f}%{delta_txt}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    for bar, val in zip(bars2, df["Top-5(%)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#374151",
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["实验编号"].astype(str), fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%) on Full 50k ImageNet-1K Val", fontsize=11)
    ax.set_title("ShuffleNetV2 x1.0 Controlled Experiments & Ablations (ImageNet-1K 20% Train)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, min(100, float(df["Top-5(%)"].max()) + 10))
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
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

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=160)
    ax.scatter(df["参数量(M)"], df["Top-1(%)"], s=90, color="#2563EB", edgecolors="#1E3A8A", zorder=3)
    for _, row in df.iterrows():
        ax.annotate(
            f"{row['实验编号']} ({row['Top-1(%)']:.2f}%)",
            (row["参数量(M)"], row["Top-1(%)"]),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xlabel("Inference Parameters (Millions)", fontsize=11)
    ax.set_ylabel("Top-1 Accuracy (%) on Full 50k Val", fontsize=11)
    ax.set_title("Accuracy vs. Inference Parameter Budget", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_curves(outputs_dir: Path, out_path: Path) -> None:
    histories = sorted(outputs_dir.glob("*/history.csv"))
    if not histories:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    for h_path in histories:
        exp_id = h_path.parent.name
        hdf = pd.read_csv(h_path)
        if hdf.empty:
            continue
        ax1.plot(hdf["epoch"], pd.to_numeric(hdf["train_loss"], errors="coerce"), label=exp_id, linewidth=1.8)
        val_df = hdf.copy()
        val_df["val_top1"] = pd.to_numeric(val_df["val_top1"], errors="coerce")
        val_df = val_df.dropna(subset=["val_top1"])
        if not val_df.empty:
            ax2.plot(val_df["epoch"], val_df["val_top1"], label=exp_id, linewidth=1.8, marker="o", markersize=3)

    ax1.set_title("Training Loss Curve", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_title("Validation Top-1 Accuracy Curve (Full 50k Val)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Top-1 Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot experiment summary figures for report and slides.")
    parser.add_argument("--log-csv", type=Path, default=Path("records/experiment_log.csv"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    if args.log_csv.is_file():
        df = pd.read_csv(args.log_csv)
        if not df.empty:
            plot_bar_comparison(df, args.fig_dir / "fig1_top1_top5_comparison.png")
            plot_params_tradeoff(df, args.fig_dir / "fig3_params_vs_top1.png")
            print(f"Saved summary charts to {args.fig_dir}")
        else:
            print(f"{args.log_csv} has no experiment rows yet.")
    if args.outputs_dir.is_dir():
        plot_training_curves(args.outputs_dir, args.fig_dir / "fig2_training_curves.png")


if __name__ == "__main__":
    main()
