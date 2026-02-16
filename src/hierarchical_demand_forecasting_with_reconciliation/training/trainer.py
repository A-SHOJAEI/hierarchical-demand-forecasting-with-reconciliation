"""Training orchestration for hierarchical forecasting models."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ForecastingTrainer:
    """
    Trainer for hierarchical forecasting models.

    Handles training loop, validation, checkpointing, and early stopping.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: Dict[str, Any],
    ):
        """
        Initialize forecasting trainer.

        Args:
            model: PyTorch model to train.
            device: Device to use for training.
            config: Training configuration dictionary.
        """
        self.model = model.to(device)
        self.device = device
        self.config = config

        # Training parameters
        training_config = config.get("training", {})
        self.num_epochs = training_config.get("num_epochs", 50)
        self.batch_size = training_config.get("batch_size", 32)
        self.learning_rate = training_config.get("learning_rate", 0.001)
        self.weight_decay = training_config.get("weight_decay", 0.00001)
        self.gradient_clip_val = training_config.get("gradient_clip_val", 1.0)
        self.patience = training_config.get("patience", 10)
        self.min_delta = training_config.get("min_delta", 0.0001)

        # Setup optimizer and scheduler
        self.optimizer = self._create_optimizer(training_config)
        self.scheduler = self._create_scheduler(training_config)

        # Loss function
        self.criterion = nn.MSELoss()

        # Training state
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0
        self.train_losses: list = []
        self.val_losses: list = []

        # Checkpointing
        self.checkpoint_dir = Path(training_config.get("checkpoint_dir", "checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Initialized ForecastingTrainer with lr={self.learning_rate}, "
            f"epochs={self.num_epochs}, batch_size={self.batch_size}"
        )

    def _create_optimizer(self, config: Dict[str, Any]) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_name = config.get("optimizer", "adam").lower()

        if optimizer_name == "adam":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif optimizer_name == "adamw":
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif optimizer_name == "sgd":
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        logger.info(f"Created {optimizer_name} optimizer")
        return optimizer

    def _create_scheduler(
        self, config: Dict[str, Any]
    ) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_name = config.get("scheduler", "reduce_on_plateau").lower()

        if scheduler_name == "reduce_on_plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=config.get("scheduler_factor", 0.5),
                patience=config.get("scheduler_patience", 5),
            )
        elif scheduler_name == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.num_epochs,
                eta_min=1e-6,
            )
        elif scheduler_name == "none":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")

        if scheduler is not None:
            logger.info(f"Created {scheduler_name} scheduler")

        return scheduler

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, list]:
        """
        Train the model.

        Args:
            train_loader: DataLoader for training data.
            val_loader: DataLoader for validation data (optional).

        Returns:
            Dictionary with training history.
        """
        logger.info(f"Starting training for {self.num_epochs} epochs")

        for epoch in range(self.num_epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)

            # Validation phase
            if val_loader is not None:
                val_loss = self._validate_epoch(val_loader)
                self.val_losses.append(val_loss)

                # Learning rate scheduling
                if self.scheduler is not None:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_loss)
                    else:
                        self.scheduler.step()

                # Early stopping check
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    self._save_checkpoint(epoch, val_loss, is_best=True)
                    logger.info(f"New best validation loss: {val_loss:.6f}")
                else:
                    self.epochs_without_improvement += 1

                # Log progress
                logger.info(
                    f"Epoch {epoch+1}/{self.num_epochs} - "
                    f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )

                # Early stopping
                if self.epochs_without_improvement >= self.patience:
                    logger.info(
                        f"Early stopping triggered after {epoch+1} epochs "
                        f"(patience={self.patience})"
                    )
                    break
            else:
                logger.info(f"Epoch {epoch+1}/{self.num_epochs} - Train Loss: {train_loss:.6f}")

            # Save regular checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(epoch, train_loss, is_best=False)

        logger.info("Training completed")

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }

    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", leave=False)

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)

            # Compute loss
            loss = self.criterion(outputs, targets)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip_val,
                )

            # Optimizer step
            self.optimizer.step()

            # Track loss
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / num_batches
        return avg_loss

    def _validate_epoch(self, val_loader: DataLoader) -> float:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Forward pass
                outputs = self.model(inputs)

                # Compute loss
                loss = self.criterion(outputs, targets)

                # Track loss
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }

        if is_best:
            checkpoint_path = self.checkpoint_dir / "best_model.pt"
        else:
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"

        torch.save(checkpoint, checkpoint_path)
        logger.debug(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])

        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    @staticmethod
    def create_data_loaders(
        train_sequences: np.ndarray,
        train_targets: np.ndarray,
        val_sequences: Optional[np.ndarray] = None,
        val_targets: Optional[np.ndarray] = None,
        batch_size: int = 32,
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        """
        Create PyTorch DataLoaders from numpy arrays.

        Args:
            train_sequences: Training input sequences.
            train_targets: Training targets.
            val_sequences: Validation input sequences (optional).
            val_targets: Validation targets (optional).
            batch_size: Batch size for DataLoader.

        Returns:
            Tuple of (train_loader, val_loader).
        """
        # Convert to tensors and add channel dimension
        train_seq_tensor = torch.FloatTensor(train_sequences).unsqueeze(-1)
        train_tgt_tensor = torch.FloatTensor(train_targets)

        train_dataset = TensorDataset(train_seq_tensor, train_tgt_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )

        val_loader = None
        if val_sequences is not None and val_targets is not None:
            val_seq_tensor = torch.FloatTensor(val_sequences).unsqueeze(-1)
            val_tgt_tensor = torch.FloatTensor(val_targets)

            val_dataset = TensorDataset(val_seq_tensor, val_tgt_tensor)
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=True,
            )

        logger.info(
            f"Created DataLoaders: train_size={len(train_dataset)}, "
            f"val_size={len(val_dataset) if val_loader else 0}"
        )

        return train_loader, val_loader
