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
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd


# Canonical experiment display order
EXP_ORDER: List[str] = [
    "E0",
    "E0b",
    "E1a",
    "E1b",
    "E1c",
    "E2a",
    "E2b",
    "E3a",
    "E3b",
    "E3c",
    "E4a",
    "E4b",
    "E5",
]

# Human-readable labels for charts & legends (never use bare E0/E1a/E1b codes!)
DISPLAY_LABELS: Dict[str, str] = {
    "E0": "ShuffleNetV2 x1.0 Baseline",
    "E0b": "Baseline (bs=128 对照)",
    "E1a": "+ SE (Stages 2–4, r=8)",
    "E1b": "+ ECA (Stages 2–4, 消融)",
    "E1c": "+ SE (Stage 4, 位置消融)",
    "E2a": "+ ColorJitter + RandomErasing",
    "E2b": "+ Mixup (α=0.4, 消融)",
    "E3a": "+ ResNet-50 KD (T=4, α=0.5)",
    "E3b": "+ ResNet-50 KD (T=1, α=0.5)",
    "E3c": "+ ResNet-50 KD (T=2, α=0.5)",
    "E4a": "+ Label Smoothing (ε=0.1, bs=128*)",
    "E4b": "+ Dropout (p=0.2, bs=128*)",
    "E5": "正向组合方案 (SE + LS + KD)",
}

# Two-line compact labels for bar-chart x-axis (prevents horizontal crowding with 10+ bars)
BAR_LABELS: Dict[str, str] = {
    "E0": "ShuffleNetV2\nBaseline",
    "E0b": "Baseline\n(bs=128 对照)",
    "E1a": "+ SE\n(Stages 2–4, r=8)",
    "E1b": "+ ECA\n(Stages 2–4, 消融)",
    "E1c": "+ SE\n(Stage 4, 消融)",
    "E2a": "+ ColorJitter\n+ RandomErasing",
    "E2b": "+ Mixup\n(α=0.4, 消融)",
    "E3a": "+ ResNet-50 KD\n(T=4, α=0.5)",
    "E3b": "+ ResNet-50 KD\n(T=1, α=0.5)",
    "E3c": "+ ResNet-50 KD\n(T=2, α=0.5)",
    "E4a": "+ Label Smoothing\n(ε=0.1, bs=128*)",
    "E4b": "+ Dropout\n(p=0.2, bs=128*)",
    "E5": "正向组合\n(SE+LS+KD)",
}

# Consistent high-contrast color palette across all charts
EXP_COLORS: Dict[str, str] = {
    "E0": "#1E293B",   # Dark Slate (Baseline)
    "E0b": "#64748B",  # Slate Gray
    "E1a": "#2563EB",  # Royal Blue (SE)
    "E1b": "#DC2626",  # Crimson Red (ECA)
    "E1c": "#38BDF8",  # Light Blue
    "E2a": "#16A34A",  # Emerald Green (CJ+RE)
    "E2b": "#EA580C",  # Burnt Orange (Mixup)
    "E3a": "#7C3AED",  # Violet (KD T=4)
    "E3b": "#D97706",  # Rich Amber/Gold (KD T=1, #1 best)
    "E3c": "#C026D3",  # Fuchsia (KD T=2)
    "E4a": "#0D9488",  # Deep Teal (Label Smoothing)
    "E4b": "#0284C7",  # Sky Cyan (Dropout)
    "E5": "#B45309",   # Bronze
}

# Distinguish primary/best methods (solid) vs secondary/ablation curves (dashed)
ABLATION_IDS = {"E1b", "E1c", "E2b", "E3a", "E3c", "E4b", "E0b"}

BS128_FOOTNOTE = (
    "* 注：E0b (55.57%)、LS 与 Dropout 在 RTX 3060L 以 bs=128 (lr=0.2) 严控对照；"
    "E4a (+0.64%*) / E4b (+0.18%*) 相对 E0b 计算净增，其余相对 E0 (54.47%)。"
)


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


def get_bar_label(exp_id: str, fallback_name: str | None = None) -> str:
    if exp_id in BAR_LABELS:
        return BAR_LABELS[exp_id]
    return get_display_label(exp_id, fallback_name)


def get_color(exp_id: str, idx: int) -> str:
    if exp_id in EXP_COLORS:
        return EXP_COLORS[exp_id]
    palette = ["#2563EB", "#DC2626", "#16A34A", "#7C3AED", "#EA580C", "#0D9488"]
    return palette[idx % len(palette)]


def exp_sort_key(exp_id: str) -> tuple[int, str]:
    try:
        return (EXP_ORDER.index(exp_id), exp_id)
    except ValueError:
        return (len(EXP_ORDER), exp_id)


def _has_bs128(exp_ids: List[str]) -> bool:
    return any(e in {"E4a", "E4b"} for e in exp_ids)


def plot_bar_comparison(df: pd.DataFrame, out_path: Path) -> None:
    df = df.copy()
    df["Top-1(%)"] = pd.to_numeric(df["Top-1(%)"], errors="coerce")
    df["Top-5(%)"] = pd.to_numeric(df["Top-5(%)"], errors="coerce")
    df = df.dropna(subset=["Top-1(%)"])
    if df.empty:
        return

    df["_sort"] = df["实验编号"].astype(str).map(exp_sort_key)
    df = df.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)

    exp_ids = df["实验编号"].astype(str).tolist()
    base_rows = df[df["实验编号"].astype(str).str.upper() == "E0"]
    base_top1 = float(base_rows.iloc[0]["Top-1(%)"]) if not base_rows.empty else None
    b128_rows = df[df["实验编号"].astype(str).str.upper() == "E0B"]
    b128_top1 = float(b128_rows.iloc[0]["Top-1(%)"]) if not b128_rows.empty else None

    labels = [
        get_bar_label(str(row["实验编号"]), str(row.get("模型/配置", "")))
        for _, row in df.iterrows()
    ]

    fig_w = max(11.0, 1.55 * len(df))
    fig, ax = plt.subplots(figsize=(fig_w, 6.6), dpi=180)
    x = list(range(len(df)))
    width = 0.36

    bars1 = ax.bar(
        [i - width / 2 for i in x],
        df["Top-1(%)"],
        width=width,
        label="Top-1 Accuracy (%)",
        color="#2563EB",
        edgecolor="#1E3A8A",
        linewidth=0.6,
        zorder=3,
    )
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        df["Top-5(%)"],
        width=width,
        label="Top-5 Accuracy (%)",
        color="#93C5FD",
        edgecolor="#3B82F6",
        linewidth=0.6,
        zorder=3,
    )

    if base_top1 is not None:
        ax.axhline(
            base_top1,
            color="#DC2626",
            linestyle="--",
            linewidth=1.35,
            zorder=4,
            label=f"Baseline Top-1 ({base_top1:.2f}%)",
        )

    for bar, val, exp_id in zip(bars1, df["Top-1(%)"], exp_ids):
        eid_u = exp_id.upper()
        if eid_u in {"E4A", "E4B"} and b128_top1 is not None:
            delta = val - b128_top1
            delta_txt = f"\n({delta:+.2f}%*)"
            txt_color = "#15803D" if delta >= 0.5 else ("#B91C1C" if delta < 0 else "#475569")
        elif base_top1 is not None and eid_u != "E0":
            delta = val - base_top1
            delta_txt = f"\n({delta:+.2f}%)"
            txt_color = "#15803D" if delta >= 0.5 else ("#B91C1C" if delta < 0 else "#475569")
        else:
            delta_txt = ""
            txt_color = "#0F172A"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.85,
            f"{val:.2f}%{delta_txt}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=txt_color,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=5,
        )

    for bar, val in zip(bars2, df["Top-5(%)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.65,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#334155",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Accuracy (%) on Full 50k ImageNet-1K Val", fontsize=11)
    ax.set_title(
        "ShuffleNetV2 x1.0 受控实验与消融精度对比（ImageNet-1K 20% 训练集 / 完整 50k 验证集，60 Epochs）",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ymax = min(100.0, float(df["Top-5(%)"].max()) + 14.0)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=9.5)

    if _has_bs128(exp_ids):
        fig.text(0.5, 0.012, BS128_FOOTNOTE, ha="center", fontsize=8.5, color="#475569")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()

    fig.savefig(out_path)
    plt.close(fig)


def _spread_y_positions(ys: List[float], min_gap: float, y_low: float, y_high: float) -> List[float]:
    """Iteratively push sorted y coordinates apart so labels never vertically overlap."""
    if not ys:
        return []
    pos = list(ys)
    for _ in range(80):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap:
                mid = 0.5 * (pos[i] + pos[i - 1])
                pos[i - 1] = mid - 0.5 * min_gap
                pos[i] = mid + 0.5 * min_gap
                moved = True
        if pos[0] < y_low:
            shift = y_low - pos[0]
            pos = [p + shift for p in pos]
        if pos[-1] > y_high:
            shift = pos[-1] - y_high
            pos = [p - shift for p in pos]
        if not moved:
            break
    return pos


def plot_params_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    df = df.copy()
    df["Top-1(%)"] = pd.to_numeric(df["Top-1(%)"], errors="coerce")
    df["参数量(M)"] = pd.to_numeric(df["参数量(M)"], errors="coerce")
    df = df.dropna(subset=["Top-1(%)", "参数量(M)"])
    if df.empty:
        return

    df["_sort"] = df["实验编号"].astype(str).map(exp_sort_key)
    df = df.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
    exp_ids = df["实验编号"].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(11.4, 6.8), dpi=180)
    p_min, p_max = float(df["参数量(M)"].min()), float(df["参数量(M)"].max())
    t_min, t_max = float(df["Top-1(%)"].min()), float(df["Top-1(%)"].max())

    x_left = p_min - 0.31
    x_right = max(p_max + 0.24, p_min + 0.56)
    y_low = t_min - 0.65
    y_high = t_max + 0.70

    # Group points near baseline params (~2.279M) vs higher-param models (e.g., SE at 2.619M)
    base_cluster = []
    other_points = []
    for idx, (_, row) in enumerate(df.iterrows()):
        rec = {
            "idx": idx,
            "exp_id": str(row["实验编号"]),
            "label": get_display_label(str(row["实验编号"]), str(row.get("模型/配置", ""))),
            "color": get_color(str(row["实验编号"]), idx),
            "px": float(row["参数量(M)"]),
            "py": float(row["Top-1(%)"]),
        }
        if abs(rec["px"] - p_min) < 0.02:
            base_cluster.append(rec)
        else:
            other_points.append(rec)

    # Highlight the 0-overhead vertical reference line
    ax.axvline(p_min, color="#CBD5E1", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(
        p_min,
        y_high - 0.10,
        f"零推理参数开销线 ({p_min:.3f}M)",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#64748B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.7),
    )

    # Sort baseline-param cluster by Top-1 and alternate left / right callout columns
    base_cluster.sort(key=lambda r: r["py"])
    left_col = [r for i, r in enumerate(base_cluster) if i % 2 == 0]
    right_col = [r for i, r in enumerate(base_cluster) if i % 2 == 1]

    left_ys = _spread_y_positions([r["py"] for r in left_col], min_gap=0.46, y_low=y_low + 0.25, y_high=y_high - 0.35)
    right_ys = _spread_y_positions([r["py"] for r in right_col], min_gap=0.46, y_low=y_low + 0.25, y_high=y_high - 0.35)

    for rec in base_cluster + other_points:
        ax.scatter(
            rec["px"],
            rec["py"],
            s=105,
            color=rec["color"],
            edgecolors="#0F172A",
            linewidth=0.9,
            zorder=5,
        )

    for rec, ty in zip(left_col, left_ys):
        ax.annotate(
            f"{rec['label']}  ({rec['py']:.2f}%)",
            xy=(rec["px"], rec["py"]),
            xytext=(p_min - 0.055, ty),
            ha="right",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=rec["color"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=rec["color"], alpha=0.92, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color=rec["color"], alpha=0.65, linewidth=0.95, shrinkA=0, shrinkB=5),
            zorder=6,
        )

    for rec, ty in zip(right_col, right_ys):
        ax.annotate(
            f"{rec['label']}  ({rec['py']:.2f}%)",
            xy=(rec["px"], rec["py"]),
            xytext=(p_min + 0.055, ty),
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=rec["color"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=rec["color"], alpha=0.92, linewidth=0.8),
            arrowprops=dict(arrowstyle="-", color=rec["color"], alpha=0.65, linewidth=0.95, shrinkA=0, shrinkB=5),
            zorder=6,
        )

    for rec in other_points:
        ax.annotate(
            f"{rec['label']}\n({rec['px']:.3f}M, {rec['py']:.2f}%)",
            xy=(rec["px"], rec["py"]),
            xytext=(rec["px"], rec["py"] + 0.42),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=rec["color"],
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=rec["color"], alpha=0.95, linewidth=0.9),
            arrowprops=dict(arrowstyle="-", color=rec["color"], alpha=0.75, linewidth=1.0, shrinkA=0, shrinkB=5),
            zorder=6,
        )

    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_low, y_high)
    ax.set_xlabel("推理参数量 / Inference Parameters (M)", fontsize=11)
    ax.set_ylabel("完整 50k 验证集 Top-1 Accuracy (%)", fontsize=11)
    ax.set_title("ShuffleNetV2 x1.0 推理参数量与验证集精度权衡对比", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.55, zorder=0)

    if _has_bs128(exp_ids):
        fig.text(0.5, 0.012, BS128_FOOTNOTE, ha="center", fontsize=8.5, color="#475569")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()

    fig.savefig(out_path)
    plt.close(fig)


def _load_histories(outputs_dir: Path, label_map: Dict[str, str]):
    paths = sorted(outputs_dir.glob("*/history.csv"), key=lambda p: exp_sort_key(p.parent.name))
    histories = []
    for idx, h_path in enumerate(paths):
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
    exp_ids = [h[0] for h in histories]

    # 1. Standalone Train Loss curve (legend placed outside right for zero curve occlusion)
    fig, ax = plt.subplots(figsize=(11.4, 5.4), dpi=180)
    for exp_id, label, color, hdf in histories:
        ls = "--" if exp_id in ABLATION_IDS else "-"
        lw = 2.4 if exp_id == "E0" else 1.85
        ax.plot(
            hdf["epoch"],
            pd.to_numeric(hdf["train_loss"], errors="coerce"),
            label=label,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=0.92,
        )
    ax.set_title("训练损失收敛曲线（Train Loss, 60 Epochs）", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Training Objective Loss (CE / LS / Mixup / KD)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), fontsize=8.8, frameon=True, title="实验方案（实线=主方案 / 虚线=消融）", title_fontsize=8.8)
    if _has_bs128(exp_ids):
        fig.text(0.42, 0.012, BS128_FOOTNOTE, ha="center", fontsize=8.3, color="#475569")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()
    fig.savefig(fig_dir / "shufflenetv2_train_loss_curve.png")
    plt.close(fig)

    # 2. Standalone Validation Top-1 curve (legend reports best Top-1 matching summary table!)
    fig, ax = plt.subplots(figsize=(11.6, 5.4), dpi=180)
    for exp_id, label, color, hdf in histories:
        val_df = hdf.copy()
        val_df["val_top1"] = pd.to_numeric(val_df["val_top1"], errors="coerce")
        val_df = val_df.dropna(subset=["val_top1"])
        if not val_df.empty:
            best_val = float(val_df["val_top1"].max())
            ls = "--" if exp_id in ABLATION_IDS else "-"
            lw = 2.4 if exp_id == "E0" else 1.85
            ax.plot(
                val_df["epoch"],
                val_df["val_top1"],
                label=f"{label}  (最佳 {best_val:.2f}%)",
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=3.0,
                alpha=0.92,
            )
    ax.set_title("验证集 Top-1 准确率收敛曲线（完整 50k ImageNet-1K Val）", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Validation Top-1 Accuracy (%)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), fontsize=8.5, frameon=True, title="实验方案（图例标注最佳 Top-1）", title_fontsize=8.8)
    if _has_bs128(exp_ids):
        fig.text(0.42, 0.012, BS128_FOOTNOTE, ha="center", fontsize=8.3, color="#475569")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        fig.tight_layout()
    fig.savefig(fig_dir / "shufflenetv2_val_top1_curve.png")
    plt.close(fig)

    # 3. Combined side-by-side panel with shared clean bottom legend
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), dpi=180)
    handles_for_legend = []
    labels_for_legend = []
    for exp_id, label, color, hdf in histories:
        ls = "--" if exp_id in ABLATION_IDS else "-"
        lw = 2.3 if exp_id == "E0" else 1.75
        ax1.plot(
            hdf["epoch"],
            pd.to_numeric(hdf["train_loss"], errors="coerce"),
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=0.92,
        )
        val_df = hdf.copy()
        val_df["val_top1"] = pd.to_numeric(val_df["val_top1"], errors="coerce")
        val_df = val_df.dropna(subset=["val_top1"])
        if not val_df.empty:
            best_val = float(val_df["val_top1"].max())
            (line2,) = ax2.plot(
                val_df["epoch"],
                val_df["val_top1"],
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=2.8,
                alpha=0.92,
            )
            handles_for_legend.append(line2)
            labels_for_legend.append(f"{label} ({best_val:.2f}%)")

    ax1.set_title("训练损失收敛曲线（Train Loss）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Training Objective Loss", fontsize=10.5)
    ax1.grid(True, linestyle=":", alpha=0.55)

    ax2.set_title("验证集 Top-1 收敛曲线（完整 50k Val）", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10.5)
    ax2.set_ylabel("Validation Top-1 Accuracy (%)", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.55)

    ncols = min(5, max(2, (len(handles_for_legend) + 1) // 2))
    fig.legend(
        handles_for_legend,
        labels_for_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045 if _has_bs128(exp_ids) else 0.015),
        ncol=ncols,
        fontsize=8.2,
        frameon=True,
    )

    if _has_bs128(exp_ids):
        fig.text(0.5, 0.010, BS128_FOOTNOTE, ha="center", fontsize=8.3, color="#475569")
        fig.tight_layout(rect=(0.0, 0.16, 1.0, 1.0))
    else:
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))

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
