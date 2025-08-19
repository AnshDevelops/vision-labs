import logging
from pathlib import Path
from typing import Optional, Any, Tuple

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from training.early_stopping import EarlyStopper

logger = logging.getLogger(__name__)


class Trainer:
    """
    Minimal training loop with early stopping, LR scheduling, TensorBoard, and atomic checkpoints.
    """

    def __init__(
            self,
            model: nn.Module,
            optimizer: Any,
            criterion: nn.Module,
            train_loader,
            val_loader,
            cfg,
            device: torch.device,
            scheduler: Optional[Any] = None,
    ):
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader, self.val_loader = train_loader, val_loader
        self.epochs = int(cfg.training.epochs)
        self.scheduler = scheduler

        # Logging
        self.log_dir: Path = Path(cfg.logging.log_dir)
        self.ckpt_dir: Path = Path(cfg.logging.ckpt_dir)
        self.tb_dir: Path = Path(cfg.logging.tb_dir)

        for d in (self.log_dir, self.ckpt_dir, self.tb_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.writer: Optional[SummaryWriter] = (
            SummaryWriter(log_dir=str(self.tb_dir)) if cfg.logging.tensorboard else None
        )

        # Progress bar
        if getattr(cfg.logging, "use_notebook", False):
            from tqdm.notebook import tqdm  # type: ignore
        else:
            from tqdm import tqdm
        self.tqdm = tqdm

        # Checkpoint paths
        self.best_model_path = self.ckpt_dir / "best_model.pth"
        self.last_model_path = self.ckpt_dir / "last_model.pth"

    def _atomic_save(self, obj: Any, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    def train_epoch(self, epoch_idx: int) -> Tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        seen = 0

        pbar = self.tqdm(self.train_loader, desc=f"Epoch {epoch_idx + 1}/{self.epochs}", leave=True)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            preds = self.model(images)
            loss = self.criterion(preds, labels)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            running_loss += float(loss.item())
            pred_labels = preds.argmax(dim=1)
            correct += int((pred_labels == labels).sum().item())
            seen += int(labels.size(0))

        avg_loss = running_loss / max(1, len(self.train_loader))
        acc = correct / max(1, seen)

        logger.info(f"[Train] Epoch {epoch_idx + 1}: loss={avg_loss:.4f} acc={acc:.4f}")
        if self.writer:
            self.writer.add_scalar("Loss/train", avg_loss, epoch_idx)
            self.writer.add_scalar("Acc/train", acc, epoch_idx)
        return avg_loss, acc

    def validate(self, epoch_idx: int) -> Tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        correct = 0
        seen = 0

        pbar = self.tqdm(self.val_loader, desc=f"Val   {epoch_idx + 1}/{self.epochs}", leave=True)
        with torch.inference_mode():
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)

                logits = self.model(images)
                running_loss += float(self.criterion(logits, labels).item())
                pred_labels = logits.argmax(dim=1)
                correct += int((pred_labels == labels).sum().item())
                seen += int(labels.size(0))

        avg_loss = running_loss / max(1, len(self.val_loader))
        acc = correct / max(1, seen)

        logger.info(f"[Val]   Epoch {epoch_idx + 1}: loss={avg_loss:.4f} acc={acc:.4f}")
        if self.writer:
            self.writer.add_scalar("Loss/val", avg_loss, epoch_idx)
            self.writer.add_scalar("Acc/val", acc, epoch_idx)
        return avg_loss, acc

    def fit(self, patience: int, min_delta: float) -> None:
        if self.epochs <= 0:
            logger.warning("No training epochs requested (epochs <= 0); exiting fit().")
            return

        early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
        best_val_acc = 0.0
        last_epoch_idx = -1

        try:
            for epoch_idx in range(self.epochs):
                last_epoch_idx = epoch_idx

                self.train_epoch(epoch_idx)
                val_loss, val_acc = self.validate(epoch_idx)

                if early_stopper(val_loss):
                    logger.info(f"Early stopping triggered at epoch {epoch_idx + 1}.")
                    break

                if self.scheduler is not None:
                    # For ReduceLROnPlateau
                    try:
                        self.scheduler.step(val_loss)
                    except TypeError:
                        # For schedulers that don't accept a metric
                        self.scheduler.step()

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    state = {
                        "epoch": epoch_idx,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_val_acc": best_val_acc,
                    }
                    self._atomic_save(state, self.best_model_path)
                    logger.info(
                        f"Saved best checkpoint @ {self.best_model_path} "
                        f"(epoch {epoch_idx + 1}, val_acc={best_val_acc:.4f})"
                    )

            state = {
                "epoch": last_epoch_idx if last_epoch_idx >= 0 else 0,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_acc": best_val_acc,
            }
            self._atomic_save(state, self.last_model_path)
            logger.info(
                f"Saved last checkpoint @ {self.last_model_path} (epoch {state['epoch'] + 1})"
            )
        finally:
            if self.writer:
                self.writer.flush()
                self.writer.close()
