from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets
from omegaconf import DictConfig

from utils.torch_utils import build_transforms


def get_cifar10_loaders(root: Path, transform_cfg: DictConfig, loader_cfg: DictConfig):
    train_transforms = build_transforms(transform_cfg.train)
    val_transforms = build_transforms(transform_cfg.val)

    train_ds = datasets.CIFAR10(root=root, train=True, download=True, transform=train_transforms)
    val_ds = datasets.CIFAR10(root=root, train=False, download=True, transform=val_transforms)

    train_loader = DataLoader(
        train_ds,
        batch_size=loader_cfg.batch_size,
        shuffle=True,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=loader_cfg.batch_size,
        shuffle=False,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
    )
    return train_loader, val_loader
