"""Master evaluation script: runs Experiments A-D, OOD, hair strata, statistical tests, and figures."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data.dataset import DermoscopyDataset, SemanticOODDataset, get_transforms
from src.evaluation.run_eval import (
    infer_dataset,
    load_trained_model,
    run_synthetic_hair_stress_test,
    save_predictions_df,
)
from src.evaluation.statistics import (
    compute_classification_metrics,
    delong_roc_test,
    find_optimal_threshold,
    paired_bootstrap_ci,
    wilcoxon_paired_test,
)
from src.evaluation.visualize import (
    plot_architecture_diagram,
    plot_augmentation_grid,
    plot_confusion_matrices,
    plot_data_summary_grid,
    plot_dataset_eda,
    plot_gradcam_comparison,
    plot_roc_pr_calibration,
    plot_uncertainty_and_ood,
)
from src.uncertainty.metrics import compute_calibration_metrics, compute_ood_metrics, decompose_mc_uncertainty
from src.utils.reproducibility import get_device, save_json, set_seed


def evaluate_seed(
    seed: int,
    splits_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    raw19_dir: Path,
    proc19_dir: Path,
    raw20_dir: Path,
    proc20_dir: Path,
    weights_dir: Path,
    results_dir: Path,
    mc_passes: int = 50,
    batch_size: int = 32,
) -> Dict[str, object]:
    device = get_device()
    tf = get_transforms(224, is_train=False)

    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    model_orig, ckpt_orig = load_trained_model(weights_dir / f"efficientnet_b0_original_seed{seed}.pt", device)
    model_dr, ckpt_dr = load_trained_model(weights_dir / f"efficientnet_b0_dullrazor_seed{seed}.pt", device)

    # 1. Validation thresholds (selected strictly on validation split)
    val_orig_res = infer_dataset(
        model_orig,
        DataLoader(DermoscopyDataset(val_df, raw19_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )
    val_dr_res = infer_dataset(
        model_dr,
        DataLoader(DermoscopyDataset(val_df, proc19_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )
    thr_A = find_optimal_threshold(val_orig_res["y_true"], val_orig_res["det_prob"], "youden")
    thr_B = find_optimal_threshold(val_dr_res["y_true"], val_dr_res["det_prob"], "youden")
    thr_C = find_optimal_threshold(val_orig_res["y_true"], val_orig_res["mc_mean_prob"], "youden")
    thr_D = find_optimal_threshold(val_dr_res["y_true"], val_dr_res["mc_mean_prob"], "youden")

    # 2. ID Test inference
    id_orig_res = infer_dataset(
        model_orig,
        DataLoader(DermoscopyDataset(test_df, raw19_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )
    id_dr_res = infer_dataset(
        model_dr,
        DataLoader(DermoscopyDataset(test_df, proc19_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )

    id_orig_df = save_predictions_df(id_orig_res, results_dir / "predictions" / f"id_orig_seed{seed}.csv")
    id_dr_df = save_predictions_df(id_dr_res, results_dir / "predictions" / f"id_dr_seed{seed}.csv")

    # Merge hair metadata for stratum evaluation
    id_orig_df = id_orig_df.merge(test_df[["isic_id", "hair_fraction", "hair_stratum", "subtype"]], on="isic_id", how="left")
    id_dr_df = id_dr_df.merge(test_df[["isic_id", "hair_fraction", "hair_stratum", "subtype"]], on="isic_id", how="left")

    # 3. External ISIC 2020 Shift inference
    ext_orig_res = infer_dataset(
        model_orig,
        DataLoader(DermoscopyDataset(ext_df, raw20_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )
    ext_dr_res = infer_dataset(
        model_dr,
        DataLoader(DermoscopyDataset(ext_df, proc20_dir, tf), batch_size=batch_size, num_workers=0),
        device,
        mc_passes=mc_passes,
    )
    ext_orig_df = save_predictions_df(ext_orig_res, results_dir / "predictions" / f"ext20_orig_seed{seed}.csv")
    ext_dr_df = save_predictions_df(ext_dr_res, results_dir / "predictions" / f"ext20_dr_seed{seed}.csv")

    # 4. Semantic OOD (CIFAR-10 non-dermoscopic)
    sem_ds = SemanticOODDataset(root=Path("data/ood_cifar10"), transform=tf, max_samples=1000, seed=seed)
    sem_loader = DataLoader(sem_ds, batch_size=batch_size, num_workers=0)
    sem_orig_res = infer_dataset(model_orig, sem_loader, device, mc_passes=mc_passes)
    sem_dr_res = infer_dataset(model_dr, sem_loader, device, mc_passes=mc_passes)
    sem_orig_df = save_predictions_df(sem_orig_res, results_dir / "predictions" / f"sem_orig_seed{seed}.csv")
    sem_dr_df = save_predictions_df(sem_dr_res, results_dir / "predictions" / f"sem_dr_seed{seed}.csv")

    # Compute ID classification + calibration metrics for A, B, C, D
    configs = [
        ("Exp A (Orig + Det)", id_orig_df, "det_prob", thr_A),
        ("Exp B (DR + Det)", id_dr_df, "det_prob", thr_B),
        ("Exp C (Orig + MCD)", id_orig_df, "mc_mean_prob", thr_C),
        ("Exp D (DR + MCD)", id_dr_df, "mc_mean_prob", thr_D),
    ]
    id_metrics = []
    for cname, cdf, pcol, thr in configs:
        cm = compute_classification_metrics(cdf["y_true"].values, cdf[pcol].values, threshold=thr)
        cal = compute_calibration_metrics(cdf["y_true"].values, cdf[pcol].values, n_bins=15)
        id_metrics.append(
            {
                "seed": seed,
                "config": cname,
                **cm,
                "nll": cal["nll"],
                "brier": cal["brier"],
                "ece": cal["ece"],
            }
        )

    # External ISIC 2020 metrics
    ext_configs = [
        ("Exp A (Orig + Det)", ext_orig_df, "det_prob", thr_A),
        ("Exp B (DR + Det)", ext_dr_df, "det_prob", thr_B),
        ("Exp C (Orig + MCD)", ext_orig_df, "mc_mean_prob", thr_C),
        ("Exp D (DR + MCD)", ext_dr_df, "mc_mean_prob", thr_D),
    ]
    ext_metrics = []
    for cname, cdf, pcol, thr in ext_configs:
        cm = compute_classification_metrics(cdf["y_true"].values, cdf[pcol].values, threshold=thr)
        cal = compute_calibration_metrics(cdf["y_true"].values, cdf[pcol].values, n_bins=15)
        ext_metrics.append({"seed": seed, "config": cname, **cm, "nll": cal["nll"], "brier": cal["brier"], "ece": cal["ece"]})

    # OOD detection benchmarks (ID vs External ISIC 2020, and ID vs Semantic CIFAR-10)
    ood_rows = []
    for regime, ood_orig, ood_dr in [
        ("External_ISIC2020_Shift", ext_orig_df, ext_dr_df),
        ("Semantic_CIFAR10_OOD", sem_orig_df, sem_dr_df),
    ]:
        for model_tag, id_d, ood_d in [("Original", id_orig_df, ood_orig), ("DullRazor", id_dr_df, ood_dr)]:
            for score_col in ["det_msp_unc", "det_entropy", "mc_pred_entropy", "mc_mutual_info", "mc_std"]:
                om = compute_ood_metrics(id_d[score_col].values, ood_d[score_col].values)
                ood_rows.append({"seed": seed, "regime": regime, "model": model_tag, "score": score_col, **om})

    return {
        "seed": seed,
        "thresholds": {"A": thr_A, "B": thr_B, "C": thr_C, "D": thr_D},
        "id_metrics": id_metrics,
        "ext_metrics": ext_metrics,
        "ood_rows": ood_rows,
        "id_orig_df": id_orig_df,
        "id_dr_df": id_dr_df,
        "ext_orig_df": ext_orig_df,
        "ext_dr_df": ext_dr_df,
        "sem_dr_df": sem_dr_df,
        "model_orig": model_orig,
        "model_dr": model_dr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026])
    parser.add_argument("--mc-passes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()

    splits_df = pd.read_csv("data/isic2019_splits.csv")
    ext_df = pd.read_csv("data/isic2020_eval_cohort.csv")
    raw19_dir = Path("data/raw/isic2019")
    proc19_dir = Path("data/processed/isic2019")
    mask19_dir = Path("data/hair_masks/isic2019")
    raw20_dir = Path("data/raw/isic2020")
    proc20_dir = Path("data/processed/isic2020")
    weights_dir = Path("weights")
    results_dir = Path("results")

    all_id, all_ext, all_ood = [], [], []
    seed0_bundle = None
    for s in args.seeds:
        bundle = evaluate_seed(
            seed=s,
            splits_df=splits_df,
            ext_df=ext_df,
            raw19_dir=raw19_dir,
            proc19_dir=proc19_dir,
            raw20_dir=raw20_dir,
            proc20_dir=proc20_dir,
            weights_dir=weights_dir,
            results_dir=results_dir,
            mc_passes=args.mc_passes,
            batch_size=args.batch_size,
        )
        all_id.extend(bundle["id_metrics"])
        all_ext.extend(bundle["ext_metrics"])
        all_ood.extend(bundle["ood_rows"])
        if seed0_bundle is None:
            seed0_bundle = bundle

    id_table = pd.DataFrame(all_id)
    ext_table = pd.DataFrame(all_ext)
    ood_table = pd.DataFrame(all_ood)
    id_table.to_csv(results_dir / "metrics" / "id_ablation_per_seed.csv", index=False)
    ext_table.to_csv(results_dir / "metrics" / "ext2020_ablation_per_seed.csv", index=False)
    ood_table.to_csv(results_dir / "metrics" / "ood_metrics_per_seed.csv", index=False)

    # Statistical significance on primary seed (seed 42)
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    assert seed0_bundle is not None
    id_o = seed0_bundle["id_orig_df"]
    id_d = seed0_bundle["id_dr_df"]
    ext_o = seed0_bundle["ext_orig_df"]
    ext_d = seed0_bundle["ext_dr_df"]
    y_id = id_o["y_true"].values
    y_ext = ext_o["y_true"].values
    thr_A = seed0_bundle["thresholds"]["A"]
    thr_C = seed0_bundle["thresholds"]["C"]
    thr_D = seed0_bundle["thresholds"]["D"]

    stats_out = {
        "delong_A_vs_B_det": delong_roc_test(y_id, id_o["det_prob"].values, id_d["det_prob"].values),
        "delong_A_vs_C_orig_mcd": delong_roc_test(y_id, id_o["det_prob"].values, id_o["mc_mean_prob"].values),
        "delong_A_vs_D_proposed": delong_roc_test(y_id, id_o["det_prob"].values, id_d["mc_mean_prob"].values),
        "delong_C_vs_D_hair": delong_roc_test(y_id, id_o["mc_mean_prob"].values, id_d["mc_mean_prob"].values),
        "delong_ext2020_C_vs_D_hair": delong_roc_test(y_ext, ext_o["mc_mean_prob"].values, ext_d["mc_mean_prob"].values),
        "bootstrap_id_A_vs_D_roc_auc": paired_bootstrap_ci(y_id, id_o["det_prob"].values, id_d["mc_mean_prob"].values, roc_auc_score, n_boot=1000),
        "bootstrap_id_A_vs_D_pr_auc": paired_bootstrap_ci(y_id, id_o["det_prob"].values, id_d["mc_mean_prob"].values, average_precision_score, n_boot=1000),
        "bootstrap_id_A_vs_D_ece": paired_bootstrap_ci(y_id, id_o["det_prob"].values, id_d["mc_mean_prob"].values, lambda y, p: compute_calibration_metrics(y, p, 15)["ece"], n_boot=1000),
        "bootstrap_id_C_vs_D_roc_auc": paired_bootstrap_ci(y_id, id_o["mc_mean_prob"].values, id_d["mc_mean_prob"].values, roc_auc_score, n_boot=1000),
        "bootstrap_id_C_vs_D_pr_auc": paired_bootstrap_ci(y_id, id_o["mc_mean_prob"].values, id_d["mc_mean_prob"].values, average_precision_score, n_boot=1000),
        "bootstrap_id_C_vs_D_f1": paired_bootstrap_ci(
            y_id,
            (id_o["mc_mean_prob"].values >= thr_C).astype(int),
            (id_d["mc_mean_prob"].values >= thr_D).astype(int),
            lambda y, pred: float(f1_score(y, pred, zero_division=0)),
            n_boot=1000,
        ),
        "bootstrap_ext2020_C_vs_D_roc_auc": paired_bootstrap_ci(y_ext, ext_o["mc_mean_prob"].values, ext_d["mc_mean_prob"].values, roc_auc_score, n_boot=1000),
        "bootstrap_ext2020_A_vs_D_ece": paired_bootstrap_ci(y_ext, ext_o["det_prob"].values, ext_d["mc_mean_prob"].values, lambda y, p: compute_calibration_metrics(y, p, 15)["ece"], n_boot=1000),
        "wilcoxon_entropy_orig_vs_dr": wilcoxon_paired_test(
            id_o["mc_pred_entropy"].values, id_d["mc_pred_entropy"].values
        ),
        "wilcoxon_heavy_hair_entropy_orig_vs_dr": wilcoxon_paired_test(
            id_o.loc[id_o["hair_stratum"] == "heavy", "mc_pred_entropy"].values,
            id_d.loc[id_d["hair_stratum"] == "heavy", "mc_pred_entropy"].values,
        ),
    }
    save_json(stats_out, results_dir / "metrics" / "statistical_tests.json")

    # Hair stratum breakdown
    stratum_rows = []
    for stratum in ["low", "moderate", "heavy"]:
        sub_o = id_o[id_o["hair_stratum"] == stratum]
        sub_d = id_d[id_d["hair_stratum"] == stratum]
        if len(sub_o) < 10 or sub_o["y_true"].nunique() < 2:
            continue
        m_o = compute_classification_metrics(sub_o["y_true"].values, sub_o["mc_mean_prob"].values, seed0_bundle["thresholds"]["C"])
        m_d = compute_classification_metrics(sub_d["y_true"].values, sub_d["mc_mean_prob"].values, seed0_bundle["thresholds"]["D"])
        stratum_rows.append({"stratum": stratum, "n": len(sub_o), "model": "Orig + MCD", "mean_entropy": float(sub_o["mc_pred_entropy"].mean()), **m_o})
        stratum_rows.append({"stratum": stratum, "n": len(sub_d), "model": "DR + MCD", "mean_entropy": float(sub_d["mc_pred_entropy"].mean()), **m_d})
    pd.DataFrame(stratum_rows).to_csv(results_dir / "metrics" / "hair_stratum_breakdown.csv", index=False)

    # Synthetic hair stress test on 200 clean ID test images
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    clean_sub = test_df[test_df["hair_stratum"] == "low"].head(200).reset_index(drop=True)
    synth_df = run_synthetic_hair_stress_test(
        seed0_bundle["model_orig"],
        seed0_bundle["model_dr"],
        clean_sub,
        raw19_dir,
        get_device(),
        seed0_bundle["thresholds"]["C"],
        seed0_bundle["thresholds"]["D"],
        mc_passes=args.mc_passes,
    )
    synth_df.to_csv(results_dir / "metrics" / "synthetic_hair_stress.csv", index=False)

    # Subtype uncertainty breakdown (e.g., MEL vs NV vs BCC/SCC/AK)
    subtype_df = (
        id_d.groupby("subtype")
        .agg(
            count=("y_true", "size"),
            mean_prob=("mc_mean_prob", "mean"),
            mean_pred_entropy=("mc_pred_entropy", "mean"),
            mean_mutual_info=("mc_mutual_info", "mean"),
            mean_std=("mc_std", "mean"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )
    subtype_df.to_csv(results_dir / "metrics" / "subtype_uncertainty_breakdown.csv", index=False)

    # MC Dropout passes sensitivity (T = 10, 30, 50, 100) on ID test set (DullRazor model, seed 42)
    import time
    import torch
    from sklearn.metrics import roc_auc_score
    mc_sens_rows = []
    id_dr_loader = DataLoader(DermoscopyDataset(test_df, proc19_dir, get_transforms(224, is_train=False)), batch_size=args.batch_size, num_workers=0)
    model_dr_s0 = seed0_bundle["model_dr"]
    dev = get_device()
    for t_passes in [10, 30, 50, 100]:
        t0 = time.time()
        all_mc, all_y = [], []
        for x, y, _ in id_dr_loader:
            x = x.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                p_mc = model_dr_s0.predict_mc(x, num_passes=t_passes).cpu().numpy()
            all_mc.append(p_mc)
            all_y.append(y.numpy())
        dt = time.time() - t0
        mc_arr = np.concatenate(all_mc, axis=1)
        y_arr = np.concatenate(all_y, axis=0)
        unc_t = decompose_mc_uncertainty(mc_arr)
        cal_t = compute_calibration_metrics(y_arr, unc_t["mean_prob"], n_bins=15)
        mc_sens_rows.append(
            {
                "T": t_passes,
                "roc_auc": float(roc_auc_score(y_arr, unc_t["mean_prob"])),
                "ece": cal_t["ece"],
                "nll": cal_t["nll"],
                "mean_pred_entropy": float(np.mean(unc_t["predictive_entropy"])),
                "mean_mutual_info": float(np.mean(unc_t["mutual_information"])),
                "total_sec": round(dt, 2),
                "ms_per_image": round(1000.0 * dt / len(y_arr), 2),
            }
        )
    pd.DataFrame(mc_sens_rows).to_csv(results_dir / "metrics" / "mc_passes_sensitivity.csv", index=False)

    # Generate all high-res figures
    plot_architecture_diagram(Path("paper/figures/fig1_architecture.png"))
    plot_data_summary_grid(splits_df, raw19_dir, proc19_dir, mask19_dir, Path("paper/figures/fig2_dullrazor_summary_grid.png"))
    plot_dataset_eda(splits_df, results_dir / "figures" / "eda_distributions.png")
    sample_id = str(test_df.iloc[0]["isic_id"])
    plot_augmentation_grid(raw19_dir / f"{sample_id}.jpg", get_transforms(224, is_train=True), results_dir / "figures" / "augmentation_samples.png")
    plot_confusion_matrices(id_o, id_d, seed0_bundle["thresholds"], results_dir / "figures" / "confusion_matrices.png")
    plot_roc_pr_calibration(
        {
            "Exp A (Orig + Det)": id_o,
            "Exp B (DR + Det)": id_d,
            "Exp C (Orig + MCD)": id_o,
            "Exp D (DR + MCD)": id_d,
        },
        results_dir / "figures" / "roc_pr_calibration.png",
    )
    plot_uncertainty_and_ood(
        id_d,
        seed0_bundle["ext_dr_df"],
        seed0_bundle["sem_dr_df"],
        seed0_bundle["thresholds"]["D"],
        Path("paper/figures/fig3_uncertainty_and_ood.png"),
    )

    # Grad-CAM on 4 diverse test cases (heavy-hair melanoma, heavy-hair benign, moderate melanoma, FN/FP audit)
    heavy_mel = test_df[(test_df["melanoma_label"] == 1) & (test_df["hair_stratum"] == "heavy")].head(2)
    heavy_ben = test_df[(test_df["melanoma_label"] == 0) & (test_df["hair_stratum"] == "heavy")].head(1)
    low_mel = test_df[(test_df["melanoma_label"] == 1) & (test_df["hair_stratum"] == "low")].head(1)
    cases_df = pd.concat([heavy_mel, heavy_ben, low_mel], ignore_index=True)
    plot_gradcam_comparison(
        seed0_bundle["model_orig"],
        seed0_bundle["model_dr"],
        cases_df,
        raw19_dir,
        proc19_dir,
        get_transforms(224, is_train=False),
        get_device(),
        Path("paper/figures/fig4_gradcam_comparison.png"),
    )
    print("All experiments, statistical tests, and figures completed!")


if __name__ == "__main__":
    main()
