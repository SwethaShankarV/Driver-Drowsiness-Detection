"""
PyTorch Dataset for eye open/closed (and optionally yawn) images.
Loads from data/ with folder-based classes; uses ImageNet normalization for transfer learning.
"""

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


# ImageNet normalization for torchvision pretrained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_INPUT_SIZE = 224


def get_transforms(input_size: int = DEFAULT_INPUT_SIZE, train: bool = True):
    """Build transform pipeline: resize, optional augmentation, normalize."""
    if train:
        transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transform


class EyeStateDataset(Dataset):
    """
    Dataset that scans folders by class (e.g., open, closed; optionally yawn).
    Expects structure:
        data_root/
            train/
                open/
                closed/
                [yawn/]  optional
            val/   (optional; if missing, we use a split of train)
                open/
                closed/
    Or flat:
        data_root/
            open/
            closed/
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        input_size: int = DEFAULT_INPUT_SIZE,
        transform=None,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.input_size = input_size
        self.transform = transform or get_transforms(input_size, train=(split == "train"))

        # Class names: infer from folder names (open, closed, yawn, etc.)
        self.classes, self.class_to_idx = self._find_classes()
        self.num_classes = len(self.classes)
        self.samples = self._make_samples()

    def _find_classes(self):
        # Prefer split subfolder (train/val); else use data_root directly
        base = self.data_root / self.split
        if not base.exists() or self.split == ".":
            base = self.data_root
        if not base.exists():
            return [], {}

        classes = sorted([d.name for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")])
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx

    def _collect_images(self, directory: Path):
        """Collect image paths from a directory and one level of subdirs (e.g. class/pngs/)."""
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        paths = []
        for path in directory.iterdir():
            if path.suffix.lower() in exts:
                paths.append(path)
            elif path.is_dir() and not path.name.startswith("."):
                for sub in path.iterdir():
                    if sub.suffix.lower() in exts:
                        paths.append(sub)
        return paths

    def _make_samples(self):
        base = self.data_root / self.split
        if not base.exists() or self.split == ".":
            base = self.data_root
        samples = []
        for cls_name in self.classes:
            cls_dir = base / cls_name
            if not cls_dir.exists():
                continue
            idx = self.class_to_idx[cls_name]
            for path in self._collect_images(cls_dir):
                samples.append((str(path), idx))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloaders(
    data_root: str,
    batch_size: int = 32,
    input_size: int = DEFAULT_INPUT_SIZE,
    num_workers: int = 0,
    val_ratio: float = 0.2,
):
    """
    Create train and val DataLoaders.
    If data_root/train and data_root/val exist, use them; else use data_root with open/closed and random_split.
    """
    from torch.utils.data import DataLoader, random_split

    train_ds = EyeStateDataset(data_root, split="train", input_size=input_size)
    if len(train_ds.samples) == 0:
        train_ds = EyeStateDataset(data_root, split=".", input_size=input_size)
    val_ds = EyeStateDataset(data_root, split="val", input_size=input_size)
    classes = train_ds.classes if hasattr(train_ds, "classes") else ["open", "closed"]
    if len(val_ds.samples) == 0 and len(train_ds.samples) > 0:
        n = len(train_ds)
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_val
        train_ds, val_ds = random_split(train_ds, [n_train, n_val])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, classes
