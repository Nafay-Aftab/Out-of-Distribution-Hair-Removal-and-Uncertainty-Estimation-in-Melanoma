"""PyTorch Datasets, training-only domain augmentations, and semantic OOD loader."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(img_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Return domain-appropriate dermoscopic transforms.

    Augmentations are applied strictly during training and avoid severe
    geometric or color distortions that could alter clinical lesion morphology.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=25),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class DermoscopyDataset(Dataset):
    """Dermoscopic binary melanoma dataset reading from original or DullRazor images."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform: Optional[Callable] = None,
        label_col: str = "melanoma_label",
        id_col: str = "isic_id",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.label_col = label_col
        self.id_col = id_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        isic_id = str(row[self.id_col])
        img_path = self.image_dir / f"{isic_id}.jpg"
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = transforms.ToTensor()(img)
        label = torch.tensor(float(row[self.label_col]), dtype=torch.float32)
        return tensor, label, isic_id


class SemanticOODDataset(Dataset):
    """Semantic OOD dataset wrapping non-dermoscopic CIFAR-10 test images resized to 224x224."""

    def __init__(
        self,
        root: Path,
        transform: Optional[Callable] = None,
        max_samples: int = 1000,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.transform = transform or get_transforms(224, is_train=False)
        manifest_path = self.root / "manifest.csv"
        if manifest_path.exists():
            df = pd.read_csv(manifest_path).head(max_samples)
            self.local_files = [(self.root / "images" / str(r["id"]), f"CIFAR10_{r['id']}") for _, r in df.iterrows()]
            self.base = None
        else:
            base = datasets.CIFAR10(root=str(self.root), train=False, download=True)
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(base), size=min(max_samples, len(base)), replace=False)
            self.base = base
            self.indices = indices.tolist()
            self.local_files = None

    def __len__(self) -> int:
        if self.local_files is not None:
            return len(self.local_files)
        return len(self.indices)

    def __getitem__(self, idx: int):
        if self.local_files is not None:
            path, item_id = self.local_files[idx]
            with Image.open(path) as im:
                img = im.convert("RGB")
            return self.transform(img), torch.tensor(-1.0, dtype=torch.float32), item_id
        img, target = self.base[self.indices[idx]]
        img = img.convert("RGB")
        tensor = self.transform(img)
        return tensor, torch.tensor(-1.0, dtype=torch.float32), f"CIFAR10_{self.indices[idx]}_c{target}"
