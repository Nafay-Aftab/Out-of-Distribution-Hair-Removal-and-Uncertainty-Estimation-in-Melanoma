"""Publication-grade scientific visualizations, architecture diagram, and EDA plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from src.uncertainty.metrics import compute_calibration_metrics

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def plot_architecture_diagram(out_path: Path) -> None:
    """Create Fig. 1: High-resolution architectural block diagram of the proposed pipeline."""
    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def add_box(x, y, w, h, title, body, fc="#EAF2F8", ec="#1F4E78", lw=1.6):
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h / 2 - 1.2, body, ha="center", va="center", fontsize=8.0, color="#1B2631")

    def add_arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#2C3E50", lw=1.6, shrinkA=2, shrinkB=2),
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                label,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#1B2631",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BDC3C7", lw=0.7),
            )

    add_box(1.5, 16.5, 13.5, 12, "1. Input Image", "Dermoscopic RGB\n224x224x3\n(ID / Shift / OOD)", fc="#F4F6F7", ec="#34495E")
    add_box(
        22.5, 24, 22.0, 14.5,
        "2A. DullRazor Hair Removal",
        "Grayscale Black-Hat Closing\n(0, 45, 90, 135 deg)\n+ Elongation Filter -> Mask\n+ Telea PDE Inpainting",
        fc="#E8F8F5", ec="#117864",
    )
    add_box(
        22.5, 7, 22.0, 11.0,
        "2B. Unfiltered Control",
        "Original Dermoscopic Image\n(Paired Ablation Branch)\n+ Hair Density Fraction rho_H",
        fc="#FEF9E7", ec="#9A7D0A",
    )
    add_box(
        50.5, 13.5, 23.0, 18.0,
        "3. EfficientNet-B0 + MC Dropout",
        "ImageNet-Pretrained Encoder\n-> Global Avg Pooling (1280-d)\n-> Dropout(p=0.3) -> FC(256)\n-> ReLU -> Dropout(p=0.3) -> FC(1)\n[T Stochastic Passes; BN Frozen]",
        fc="#EBF5FB", ec="#1B4F72",
    )
    add_box(
        81.5, 24.5, 28.5, 14.5,
        "4A. Uncertainty & OOD Scoring",
        "Predictive Mean p_bar(y|x)\nTotal Entropy H[p_bar] & Aleatoric E[H]\nEpistemic Mutual Info I(y; w|x)\nOOD / Shift Flagging & Calibration",
        fc="#F5EEF8", ec="#5B2C6F",
    )
    add_box(
        81.5, 6.0, 28.5, 13.5,
        "4B. Decision & Grad-CAM Audit",
        "Melanoma Classification (Val Thr tau)\nDeLong / Bootstrap / Wilcoxon Tests\nGrad-CAM Saliency Comparison\n(Hair-Artifact vs. Lesion Focus)",
        fc="#FDEDEC", ec="#922B21",
    )

    add_arrow(15.6, 24.0, 21.9, 31.0, "Hair Prep")
    add_arrow(15.6, 20.5, 21.9, 12.5, "Raw")
    add_arrow(45.1, 31.0, 49.9, 25.0)
    add_arrow(45.1, 12.5, 49.9, 19.5)
    add_arrow(74.1, 25.5, 80.9, 31.5, "T=50")
    add_arrow(74.1, 19.5, 80.9, 12.8, "Grad-CAM")

    ax.text(
        56, 42.0,
        "Proposed Uncertainty-Aware Melanoma Screening Pipeline (DullRazor + Test-Time MC Dropout)",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#1B2631",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_data_summary_grid(
    splits_df: pd.DataFrame,
    raw_dir: Path,
    proc_dir: Path,
    mask_dir: Path,
    out_path: Path,
    n_samples: int = 6,
) -> None:
    """Create Fig. 2 / Task 2 Data Summary Grid with >=5 representative samples."""
    selected = []
    for label, lbl_name in [(1, "Melanoma"), (0, "Non-Melanoma")]:
        for stratum in ["heavy", "moderate", "low"]:
            sub = splits_df[(splits_df["melanoma_label"] == label) & (splits_df["hair_stratum"] == stratum)]
            if len(sub) > 0:
                selected.append((sub.iloc[0], lbl_name))
    selected = selected[:n_samples]

    fig, axes = plt.subplots(len(selected), 4, figsize=(12.5, 2.5 * len(selected)))
    col_titles = ["Original Dermoscopy", "DullRazor Hair Mask", "Hair-Removed Output", "Pixel Diff (|Orig - Clean|)"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontweight="bold", fontsize=10.5)

    for r, (row, lbl_name) in enumerate(selected):
        isic_id = str(row["isic_id"])
        orig = np.array(Image.open(raw_dir / f"{isic_id}.jpg").convert("RGB"))
        clean = np.array(Image.open(proc_dir / f"{isic_id}.jpg").convert("RGB"))
        mask = np.array(Image.open(mask_dir / f"{isic_id}.png").convert("L"))
        diff = np.clip(np.abs(orig.astype(np.int16) - clean.astype(np.int16)).mean(axis=2) * 3.0, 0, 255).astype(np.uint8)

        axes[r, 0].imshow(orig)
        axes[r, 0].set_ylabel(
            f"{isic_id}\n{lbl_name} ({row.get('subtype','')})\nHair: {row['hair_fraction']*100:.2f}% ({row['hair_stratum']})",
            fontsize=8.2, rotation=0, labelpad=55, va="center",
        )
        axes[r, 1].imshow(mask, cmap="gray")
        axes[r, 2].imshow(clean)
        axes[r, 3].imshow(diff, cmap="magma")
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_eda(splits_df: pd.DataFrame, out_path: Path) -> None:
    """Plot split-wise class counts, subtypes, anatomic site/age, and hair density."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ct = pd.crosstab(splits_df["split"], splits_df["melanoma_label"]).reindex(["train", "val", "test"])
    ct.columns = ["Non-Melanoma (0)", "Melanoma (1)"]
    ct.plot(kind="bar", ax=axes[0, 0], color=["#5DADE2", "#E74C3C"], edgecolor="black", alpha=0.88)
    axes[0, 0].set_title("ISIC 2019 80/10/10 Lesion-Grouped Split Distribution")
    axes[0, 0].set_ylabel("Image Count")
    axes[0, 0].tick_params(axis="x", rotation=0)

    sub_counts = splits_df["subtype"].value_counts().head(8)
    sns.barplot(x=sub_counts.values, y=sub_counts.index, ax=axes[0, 1], color="#2E86C1")
    axes[0, 1].set_title("ISIC 2019 Clinical Diagnosis Subtypes")
    axes[0, 1].set_xlabel("Count")

    site_counts = splits_df["anatom_site"].fillna("missing").value_counts().head(8)
    sns.barplot(x=site_counts.values, y=site_counts.index, ax=axes[1, 0], color="#28B463")
    axes[1, 0].set_title("ISIC 2019 Anatomic Site Distribution")
    axes[1, 0].set_xlabel("Count")

    hair_pct = splits_df["hair_fraction"] * 100.0
    axes[1, 1].hist(np.clip(hair_pct, 0, 10), bins=40, color="#D35400", alpha=0.8, edgecolor="black")
    axes[1, 1].axvline(0.5, color="blue", linestyle="--", label="Low/Mod (0.5%)")
    axes[1, 1].axvline(2.5, color="red", linestyle="--", label="Mod/Heavy (2.5%)")
    axes[1, 1].set_title("Detected DullRazor Hair-Mask Coverage (%)")
    axes[1, 1].set_xlabel("Hair Area (%) [Clipped at 10%]")
    axes[1, 1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_grid(sample_path: Path, train_transform, out_path: Path, n_aug: int = 5) -> None:
    """Save sample training-only augmentation outputs for EDA verification."""
    orig = Image.open(sample_path).convert("RGB").resize((224, 224))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(1, n_aug + 1, figsize=(2.6 * (n_aug + 1), 2.8))
    axes[0].imshow(orig)
    axes[0].set_title("Input (224x224)", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")

    for i in range(n_aug):
        t = train_transform(orig).permute(1, 2, 0).numpy()
        img_vis = np.clip(t * std + mean, 0.0, 1.0)
        axes[i + 1].imshow(img_vis)
        axes[i + 1].set_title(f"Train Aug #{i+1}", fontsize=9.5)
        axes[i + 1].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_calibration(preds_map: Dict[str, pd.DataFrame], out_path: Path) -> None:
    """Plot ROC curves, PR curves, and Reliability diagrams for Experiments A-D."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {
        "Exp A (Orig + Det)": "#1F77B4",
        "Exp B (DR + Det)": "#2CA02C",
        "Exp C (Orig + MCD)": "#FF7F0E",
        "Exp D (DR + MCD)": "#D62728",
    }

    for name, df in preds_map.items():
        y = df["y_true"].values
        col = "mc_mean_prob" if "MCD" in name else "det_prob"
        p = df[col].values
        c = colors.get(name, None)

        fpr, tpr, _ = roc_curve(y, p)
        roc_a = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} ({roc_a:.3f})", color=c)

        prec, rec, _ = precision_recall_curve(y, p)
        pr_a = auc(rec, prec)
        axes[1].plot(rec, prec, lw=1.8, label=f"{name} ({pr_a:.3f})", color=c)

        cal = compute_calibration_metrics(y, p, n_bins=10)
        axes[2].plot(cal["bin_confs"], cal["bin_accs"], marker="o", lw=1.6, label=f"{name} (ECE={cal['ece']:.3f})", color=c)

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curves (ISIC 2019 ID Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title("Precision-Recall Curves (ISIC 2019 ID Test)")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left")

    axes[2].plot([0.5, 1.0], [0.5, 1.0], "k--", lw=1, label="Perfect Calibration")
    axes[2].set_title("Reliability Diagram (Calibration)")
    axes[2].set_xlabel("Mean Confidence")
    axes[2].set_ylabel("Empirical Accuracy")
    axes[2].legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    id_orig_df: pd.DataFrame,
    id_dr_df: pd.DataFrame,
    thresholds: Dict[str, float],
    out_path: Path,
) -> None:
    """Plot 2x2 confusion matrices for Experiments A-D."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    items = [
        ("Exp A (Orig + Det)", id_orig_df, "det_prob", thresholds["A"]),
        ("Exp B (DR + Det)", id_dr_df, "det_prob", thresholds["B"]),
        ("Exp C (Orig + MCD)", id_orig_df, "mc_mean_prob", thresholds["C"]),
        ("Exp D (DR + MCD)", id_dr_df, "mc_mean_prob", thresholds["D"]),
    ]
    for ax, (title, df, col, thr) in zip(axes, items):
        cm = confusion_matrix(df["y_true"].values, (df[col].values >= thr).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Non-MEL", "MEL"], yticklabels=["Non-MEL", "MEL"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_and_ood(
    id_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    sem_df: pd.DataFrame,
    thr: float,
    out_path: Path,
) -> None:
    """Create Fig. 3: Uncertainty distributions (ID Correct/Error, ISIC 2020 Shift, Semantic OOD) + OOD ROC."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    correct_mask = (id_df["mc_mean_prob"] >= thr).astype(int) == id_df["y_true"].astype(int)

    data_ent = [
        id_df.loc[correct_mask, "mc_pred_entropy"].values,
        id_df.loc[~correct_mask, "mc_pred_entropy"].values,
        ext_df["mc_pred_entropy"].values,
        sem_df["mc_pred_entropy"].values,
    ]
    labels_reg = ["ID Correct", "ID Error", "ISIC 2020\n(Acq. Shift)", "Semantic OOD\n(CIFAR-10)"]
    bp1 = axes[0].boxplot(data_ent, tick_labels=labels_reg, patch_artist=True, showfliers=False)
    for patch, col in zip(bp1["boxes"], ["#A9DFBF", "#F5B7B1", "#F9E79F", "#D2B4DE"]):
        patch.set_facecolor(col)
    axes[0].set_title("Predictive Entropy (Total Uncertainty)")
    axes[0].set_ylabel("Entropy H[p_bar] (nats)")
    axes[0].tick_params(axis="x", labelsize=8.5)

    data_mi = [
        id_df.loc[correct_mask, "mc_mutual_info"].values,
        id_df.loc[~correct_mask, "mc_mutual_info"].values,
        ext_df["mc_mutual_info"].values,
        sem_df["mc_mutual_info"].values,
    ]
    bp2 = axes[1].boxplot(data_mi, tick_labels=labels_reg, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], ["#A9DFBF", "#F5B7B1", "#F9E79F", "#D2B4DE"]):
        patch.set_facecolor(col)
    axes[1].set_title("Mutual Information (Epistemic Uncertainty)")
    axes[1].set_ylabel("MI I(y; theta | x) (nats)")
    axes[1].tick_params(axis="x", labelsize=8.5)

    y_ood = np.concatenate([np.zeros(len(id_df)), np.ones(len(sem_df))])
    for col, lbl in [
        ("mc_mutual_info", "MC Mutual Info"),
        ("mc_pred_entropy", "MC Pred. Entropy"),
        ("mc_std", "MC Pred. STD"),
        ("det_msp_unc", "Det. 1 - MSP"),
    ]:
        scores = np.concatenate([id_df[col].values, sem_df[col].values])
        fpr, tpr, _ = roc_curve(y_ood, scores)
        axes[2].plot(fpr, tpr, lw=1.8, label=f"{lbl} (AUROC={auc(fpr, tpr):.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", lw=1)
    axes[2].set_title("Semantic OOD Detection ROC (ID vs. CIFAR-10)")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_comparison(
    model_orig,
    model_dr,
    cases_df: pd.DataFrame,
    raw_dir: Path,
    proc_dir: Path,
    transform,
    device,
    out_path: Path,
) -> None:
    """Create Fig. 4: Comparative Grad-CAM visualization on Original vs DullRazor inputs."""
    from src.explainability.gradcam import GradCAM, overlay_gradcam

    cam_orig = GradCAM(model_orig, model_orig.target_layer)
    cam_dr = GradCAM(model_dr, model_dr.target_layer)

    n = len(cases_df)
    fig, axes = plt.subplots(n, 4, figsize=(13.0, 2.7 * n))
    titles = ["Original Image", "Grad-CAM (Original Model)", "DullRazor Image", "Grad-CAM (DullRazor Model)"]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontweight="bold", fontsize=10)

    for r, (_, row) in enumerate(cases_df.iterrows()):
        isic_id = str(row["isic_id"])
        lbl = "MEL" if int(row["melanoma_label"]) == 1 else "Non-MEL"

        orig_pil = Image.open(raw_dir / f"{isic_id}.jpg").convert("RGB").resize((224, 224))
        dr_pil = Image.open(proc_dir / f"{isic_id}.jpg").convert("RGB").resize((224, 224))
        orig_np = np.array(orig_pil)
        dr_np = np.array(dr_pil)

        t_orig = transform(orig_pil).unsqueeze(0).to(device)
        t_dr = transform(dr_pil).unsqueeze(0).to(device)

        h_orig, p_orig = cam_orig.generate(t_orig)
        h_dr, p_dr = cam_dr.generate(t_dr)

        ov_orig = overlay_gradcam(orig_np, h_orig)
        ov_dr = overlay_gradcam(dr_np, h_dr)

        display_id = isic_id.replace("_downsampled", "\n(downsampled)")
        axes[r, 0].imshow(orig_np)
        axes[r, 0].set_ylabel(
            f"{display_id}\nTrue: {lbl}\nHair: {row['hair_fraction']*100:.1f}%",
            fontsize=8.5, rotation=0, labelpad=48, va="center",
        )
        axes[r, 1].imshow(ov_orig)
        axes[r, 1].set_xlabel(f"p_orig = {p_orig:.3f}", fontsize=8.5)
        axes[r, 2].imshow(dr_np)
        axes[r, 3].imshow(ov_dr)
        axes[r, 3].set_xlabel(f"p_DR = {p_dr:.3f}", fontsize=8.5)

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    cam_orig.remove_hooks()
    cam_dr.remove_hooks()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
