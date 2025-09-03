import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
import torch
from omegaconf import DictConfig

from datasets.cifar import get_cifar10_loaders
from models.cnns.resnet import resnet34
from training.engine import Trainer
from utils.torch_utils import set_seed

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    set_seed(cfg.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.training.device == "cuda" else "cpu")
    Path(cfg.dataset.root).mkdir(exist_ok=True)

    train_loader, val_loader = get_cifar10_loaders(
        root=Path(cfg.dataset.root),
        transform_cfg=cfg.transforms,
        loader_cfg=cfg.dataloader,
    )

    model = resnet34(num_classes=cfg.dataset.num_classes, color_channels=cfg.dataset.color_channels)

    criterion = instantiate(cfg.criterion)
    optimizer = instantiate(cfg.optimizer, params=model.parameters())
    scheduler = instantiate(cfg.scheduler, optimizer=optimizer)

    trainer = Trainer(model, optimizer, criterion, train_loader, val_loader, cfg, device, scheduler)
    trainer.fit(cfg.training.patience, cfg.training.min_delta)


if __name__ == "__main__":
    main()
