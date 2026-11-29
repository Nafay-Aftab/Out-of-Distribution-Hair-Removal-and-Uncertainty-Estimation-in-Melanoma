"""Build ISIC 2019 & 2020 metadata from official ISIC Challenge CSVs and download images."""

from __future__ import annotations

import argparse
import concurrent.futures
import threading
import time
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm

S3_FULL_TEMPLATE = "https://isic-archive.s3.us-east-1.amazonaws.com/images/{isic_id}.jpg"
S3_THUMB_TEMPLATE = "https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{isic_id}_thumbnail.jpg"
CHALLENGE_2019_URLS = {
    "ISIC_2019_Training_GroundTruth.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_GroundTruth.csv",
    "ISIC_2019_Training_Metadata.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv",
    "ISIC_2020_Training_GroundTruth_v2.csv": "https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_GroundTruth_v2.csv",
    "ISIC_2020_Training_Duplicates.csv": "https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_Duplicates.csv",
}


def ensure_official_csvs(data_dir: Path) -> None:
    """Download official ISIC 2019 & 2020 challenge CSVs if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in CHALLENGE_2019_URLS.items():
        dest = data_dir / fname
        if not dest.exists():
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(url, dest)


def build_metadata_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct clean, unified metadata tables for ISIC 2019 and ISIC 2020."""
    ensure_official_csvs(data_dir)

    gt19 = pd.read_csv(data_dir / "ISIC_2019_Training_GroundTruth.csv")
    meta19 = pd.read_csv(data_dir / "ISIC_2019_Training_Metadata.csv")
    cls_cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    gt19["subtype"] = gt19[cls_cols].idxmax(axis=1)
    gt19["melanoma_label"] = (gt19["MEL"] == 1.0).astype(int)

    df19 = gt19[["image", "melanoma_label", "subtype"]].merge(meta19, on="image", how="left")
    df19 = df19.rename(columns={"image": "isic_id", "anatom_site_general": "anatom_site"})
    df19["full_url"] = df19["isic_id"].map(lambda x: S3_FULL_TEMPLATE.format(isic_id=x.removesuffix("_downsampled")))
    df19["thumb_url"] = df19["isic_id"].map(lambda x: S3_THUMB_TEMPLATE.format(isic_id=x.removesuffix("_downsampled")))
    df19.to_csv(data_dir / "isic2019_metadata.csv", index=False)

    gt20 = pd.read_csv(data_dir / "ISIC_2020_Training_GroundTruth_v2.csv")
    df20 = gt20.rename(
        columns={
            "image_name": "isic_id",
            "anatom_site_general_challenge": "anatom_site",
            "target": "melanoma_label",
            "diagnosis": "subtype",
        }
    ).copy()
    df20["melanoma_label"] = df20["melanoma_label"].astype(int)
    df20["full_url"] = df20["isic_id"].map(lambda x: S3_FULL_TEMPLATE.format(isic_id=x))
    df20["thumb_url"] = df20["isic_id"].map(lambda x: S3_THUMB_TEMPLATE.format(isic_id=x))
    df20.to_csv(data_dir / "isic2020_metadata.csv", index=False)
    return df19, df20


_thread_local = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "MelanomaUQResearch/1.0"})
        _thread_local.session = sess
    return sess


def _download_and_save_one(args: tuple[str, str, Path, int]) -> tuple[str, bool, str]:
    isic_id, url, dest_path, target_size = args
    if dest_path.exists() and dest_path.stat().st_size > 100:
        return isic_id, True, "cached"

    sess = _get_session()
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=20)
            resp.raise_for_status()
            with Image.open(BytesIO(resp.content)) as img:
                img = img.convert("RGB")
                if target_size > 0:
                    img = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                img.save(dest_path, format="JPEG", quality=95)
            return isic_id, True, "downloaded"
        except Exception as exc:
            if attempt == 3:
                return isic_id, False, str(exc)
            time.sleep(0.4 * (attempt + 1))
    return isic_id, False, "unknown"


def download_images_from_df(
    df: pd.DataFrame,
    out_dir: Path,
    use_full: bool = False,
    target_size: int = 256,
    workers: int = 24,
) -> Dict[str, int]:
    """Download and standardize ISIC images concurrently with integrity verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url_col = "full_url" if use_full else "thumb_url"
    tasks = [
        (str(row["isic_id"]), str(row[url_col]), out_dir / f"{row['isic_id']}.jpg", target_size)
        for _, row in df.iterrows()
    ]

    counts = {"downloaded": 0, "cached": 0, "failed": 0}
    failed_ids: List[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for isic_id, ok, status in tqdm(
            ex.map(_download_and_save_one, tasks),
            total=len(tasks),
            desc=f"Downloading -> {out_dir.name}",
            unit="img",
        ):
            if ok:
                counts[status] = counts.get(status, 0) + 1
            else:
                counts["failed"] += 1
                failed_ids.append((isic_id, status))

    if failed_ids:
        print(f"WARNING: {len(failed_ids)} images failed. First 5: {failed_ids[:5]}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ISIC metadata and download images")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--use-full", action="store_true", help="Download full-res instead of 256px thumbnails")
    parser.add_argument("--target-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    df19, df20 = build_metadata_tables(args.data_dir)
    print(f"Built ISIC 2019 ({len(df19)} rows) and ISIC 2020 ({len(df20)} rows) metadata.")
    download_images_from_df(
        df19,
        args.data_dir / "raw" / "isic2019",
        use_full=args.use_full,
        target_size=args.target_size,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
