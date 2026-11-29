"""Deduplication, leakage auditing, and 80/10/10 grouped stratified splitting."""

from __future__ import annotations

import argparse
import concurrent.futures
from pathlib import Path
from typing import Dict

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from src.data.download_isic import build_metadata_tables, download_images_from_df
from src.preprocessing.dullrazor import DullRazorConfig, apply_dullrazor
from src.utils.reproducibility import save_json


def create_isic2019_splits(meta19_csv: Path, out_csv: Path, seed: int = 42) -> pd.DataFrame:
    """Create leakage-free lesion-grouped 80/10/10 stratified splits for ISIC 2019."""
    df = pd.read_csv(meta19_csv).copy()
    df["group_id"] = df["lesion_id"].fillna(df["isic_id"]).astype(str)

    # 10-fold StratifiedGroupKFold -> 8 folds train (80%), 1 fold val (10%), 1 fold test (10%)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["melanoma_label"], df["group_id"])):
        folds[val_idx] = fold_idx

    df["fold"] = folds
    df["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))

    tr_g = set(df.loc[df["split"] == "train", "group_id"])
    va_g = set(df.loc[df["split"] == "val", "group_id"])
    te_g = set(df.loc[df["split"] == "test", "group_id"])
    assert len(tr_g & va_g) == 0, "Train/Val lesion leakage!"
    assert len(tr_g & te_g) == 0, "Train/Test lesion leakage!"
    assert len(va_g & te_g) == 0, "Val/Test lesion leakage!"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def deduplicate_isic2020(
    df19: pd.DataFrame,
    meta20_csv: Path,
    dups20_csv: Path,
    out_csv: Path,
) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Remove ISIC 2020 internal duplicates and any overlap with ISIC 2019."""
    df20 = pd.read_csv(meta20_csv).copy()
    dups = pd.read_csv(dups20_csv)

    # Remove second image in each official ISIC 2020 duplicate pair
    dup_drop_ids = set(dups["image_name_2"].dropna().astype(str))
    ids_19 = set(df19["isic_id"].dropna().astype(str))
    lesions_19 = set(df19["lesion_id"].dropna().astype(str)) - {""}

    mask_internal_dup = df20["isic_id"].astype(str).isin(dup_drop_ids)
    mask_id_overlap = df20["isic_id"].astype(str).isin(ids_19)
    mask_lesion_overlap = df20["lesion_id"].fillna("").astype(str).isin(lesions_19)

    df20_clean = df20[~(mask_internal_dup | mask_id_overlap | mask_lesion_overlap)].copy()

    stats = {
        "isic2020_total": int(len(df20)),
        "dropped_internal_duplicates": int(mask_internal_dup.sum()),
        "dropped_isic_id_overlap_2019": int(mask_id_overlap.sum()),
        "dropped_lesion_id_overlap_2019": int(mask_lesion_overlap.sum()),
        "isic2020_dedup_remaining": int(len(df20_clean)),
        "unique_patients": int(df20_clean["patient_id"].nunique()),
        "melanoma_count": int((df20_clean["melanoma_label"] == 1).sum()),
        "non_melanoma_count": int((df20_clean["melanoma_label"] == 0).sum()),
    }
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df20_clean.to_csv(out_csv, index=False)
    return df20_clean, stats


def build_isic2020_eval_cohort(
    df20_clean: pd.DataFrame,
    out_csv: Path,
    max_benign: int = 2400,
    seed: int = 42,
) -> pd.DataFrame:
    """Select ALL deduplicated ISIC 2020 melanomas plus a patient-diverse benign sample."""
    mel_df = df20_clean[df20_clean["melanoma_label"] == 1].copy()
    ben_df = df20_clean[df20_clean["melanoma_label"] == 0].copy()
    if max_benign > 0 and len(ben_df) > max_benign:
        ben_df = ben_df.sample(n=max_benign, random_state=seed)
    cohort = (
        pd.concat([mel_df, ben_df], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out_csv, index=False)
    return cohort


def _compute_dhash_one(path: Path) -> tuple[str, str]:
    with Image.open(path) as img:
        return path.stem, str(imagehash.dhash(img))


def audit_perceptual_duplicates(
    df19: pd.DataFrame,
    df20: pd.DataFrame,
    dir19: Path,
    dir20: Path,
    workers: int = 8,
) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Check and drop exact dHash perceptual collisions between ISIC 2019 and ISIC 2020."""
    p19 = [dir19 / f"{iid}.jpg" for iid in df19["isic_id"].astype(str) if (dir19 / f"{iid}.jpg").exists()]
    p20 = [dir20 / f"{iid}.jpg" for iid in df20["isic_id"].astype(str) if (dir20 / f"{iid}.jpg").exists()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        h19 = dict(ex.map(_compute_dhash_one, p19))
        h20 = dict(ex.map(_compute_dhash_one, p20))
    collisions = set(h19.values()) & set(h20.values())
    drop_ids = {k for k, v in h20.items() if v in collisions}
    df20_clean = df20[~df20["isic_id"].astype(str).isin(drop_ids)].reset_index(drop=True)
    return df20_clean, {"exact_dhash_collisions_dropped": len(drop_ids)}


def _process_one_dullrazor(args: tuple[str, Path, Path, Path, DullRazorConfig]) -> tuple[str, float, bool]:
    isic_id, raw_path, proc_path, mask_path, cfg = args
    if proc_path.exists() and mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        frac = float(np.count_nonzero(mask)) / float(mask.size) if mask is not None else 0.0
        return isic_id, frac, True

    bgr = cv2.imread(str(raw_path))
    if bgr is None:
        return isic_id, 0.0, False
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cleaned_rgb, mask, frac = apply_dullrazor(rgb, config=cfg)

    proc_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(proc_path), cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(mask_path), mask)
    return isic_id, frac, True


def preprocess_dataset_dullrazor(
    df: pd.DataFrame,
    raw_dir: Path,
    proc_dir: Path,
    mask_dir: Path,
    out_csv: Path,
    workers: int = 8,
) -> pd.DataFrame:
    """Run DullRazor across all images in df and record hair_fraction + hair_stratum."""
    cfg = DullRazorConfig()
    tasks = [
        (
            str(isic_id),
            raw_dir / f"{isic_id}.jpg",
            proc_dir / f"{isic_id}.jpg",
            mask_dir / f"{isic_id}.png",
            cfg,
        )
        for isic_id in df["isic_id"].astype(str)
    ]

    frac_map: Dict[str, float] = {}
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for isic_id, frac, ok in tqdm(
            ex.map(_process_one_dullrazor, tasks),
            total=len(tasks),
            desc=f"DullRazor -> {proc_dir.name}",
            unit="img",
        ):
            if ok:
                frac_map[isic_id] = frac
            else:
                failed += 1

    if failed > 0:
        print(f"WARNING: {failed} images failed during DullRazor preprocessing.")

    out_df = df.copy()
    out_df["hair_fraction"] = out_df["isic_id"].astype(str).map(frac_map).fillna(0.0)
    out_df["hair_stratum"] = pd.cut(
        out_df["hair_fraction"],
        bins=[-1.0, 0.005, 0.025, 1.0],
        labels=["low", "moderate", "heavy"],
    ).astype(str)
    out_df.to_csv(out_csv, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare splits, deduplicate ISIC 2020, download & run DullRazor")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--use-full", action="store_true")
    parser.add_argument("--max-2020-benign", type=int, default=2400)
    parser.add_argument("--target-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_metadata_tables(args.data_dir)
    df19 = create_isic2019_splits(
        args.data_dir / "isic2019_metadata.csv",
        args.data_dir / "isic2019_splits.csv",
        seed=args.seed,
    )
    print("ISIC 2019 split counts:\n", pd.crosstab(df19["split"], df19["melanoma_label"], margins=True))

    download_images_from_df(
        df19,
        args.data_dir / "raw" / "isic2019",
        use_full=args.use_full,
        target_size=args.target_size,
        workers=args.workers,
    )
    df19 = preprocess_dataset_dullrazor(
        df19,
        args.data_dir / "raw" / "isic2019",
        args.data_dir / "processed" / "isic2019",
        args.data_dir / "hair_masks" / "isic2019",
        args.data_dir / "isic2019_splits.csv",
        workers=min(args.workers, 8),
    )

    df20_clean, dedup_stats = deduplicate_isic2020(
        df19,
        args.data_dir / "isic2020_metadata.csv",
        args.data_dir / "ISIC_2020_Training_Duplicates.csv",
        args.data_dir / "isic2020_dedup.csv",
    )
    cohort20 = build_isic2020_eval_cohort(
        df20_clean,
        args.data_dir / "isic2020_eval_cohort.csv",
        max_benign=args.max_2020_benign,
        seed=args.seed,
    )
    download_images_from_df(
        cohort20,
        args.data_dir / "raw" / "isic2020",
        use_full=args.use_full,
        target_size=args.target_size,
        workers=args.workers,
    )
    cohort20, dhash_stats = audit_perceptual_duplicates(
        df19,
        cohort20,
        args.data_dir / "raw" / "isic2019",
        args.data_dir / "raw" / "isic2020",
        workers=min(args.workers, 8),
    )
    dedup_stats.update(dhash_stats)
    save_json(dedup_stats, args.data_dir / "dedup_audit.json")
    print("ISIC 2020 dedup audit:", dedup_stats)

    preprocess_dataset_dullrazor(
        cohort20,
        args.data_dir / "raw" / "isic2020",
        args.data_dir / "processed" / "isic2020",
        args.data_dir / "hair_masks" / "isic2020",
        args.data_dir / "isic2020_eval_cohort.csv",
        workers=min(args.workers, 8),
    )


if __name__ == "__main__":
    main()
