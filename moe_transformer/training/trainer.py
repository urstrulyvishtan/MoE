"""
Training infrastructure for MoE Transformer.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, TYPE_CHECKING
import os
import json
from tqdm import tqdm
import math

if TYPE_CHECKING:
    from ..models.transformer import MoETransformer

from ..utils.metrics import compute_expert_metrics
from ..utils.memory_utils import get_memory_usage, check_memory_limit, clear_cache, get_device_and_dtype


class MoETrainer:
    """Trainer for MoE Transformer with memory optimizations."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        dtype: torch.dtype,
        config: Dict[str, Any],
        log_dir: str = "./logs",
    ):
        """
        Initialize trainer.
        
        Args:
            model: MoE Transformer model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            dtype: Data type for training
            config: Training configuration
            log_dir: Directory for logs and checkpoints
        """
        # Ensure model is on device (should already be done, but verify)
        if next(model.parameters()).device != device:
            self.model = model.to(device)
        else:
            self.model = model
        
        # For MPS, ensure model is in eval mode initially to set up graph
        if device.type == "mps":
            self.model.train()  # Set to train mode
            # Warm up MPS with a dummy forward pass
            dummy_input = torch.zeros(1, 10, dtype=torch.long, device=device)
            with torch.no_grad():
                try:
                    _ = self.model(dummy_input, return_aux_loss=False)
                    if torch.backends.mps.is_available():
                        torch.mps.synchronize()
                    print("MPS warmup completed successfully")
                except Exception as e:
                    print(f"Warning: MPS warmup failed: {e}")
        
        # Convert to dtype if needed (for MPS bfloat16)
        if device.type == "mps" and dtype == torch.bfloat16:
            self.model = self.model.to(dtype)
            print(f"Model converted to {dtype} for MPS")
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.dtype = dtype
        self.config = config
        self.log_dir = log_dir
        
        # Create log directory
        os.makedirs(log_dir, exist_ok=True)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
            betas=tuple(config["training"]["betas"]),
        )
        
        # Learning rate schedule
        self.warmup_steps = config["training"]["warmup_steps"]
        self.max_steps = config["training"]["max_steps"]
        
        # Mixed precision training
        self.use_amp = config["training"]["mixed_precision"]
        if self.use_amp:
            try:
                # Try new API for PyTorch 2.0+
                if device.type == "mps":
                    # MPS doesn't need scaler for bfloat16
                    self.scaler = None
                elif torch.cuda.is_available():
                    self.scaler = torch.cuda.amp.GradScaler()
                else:
                    self.scaler = None
            except AttributeError:
                # Fallback for older PyTorch versions
                self.scaler = None
        else:
            self.scaler = None
        
        # Gradient accumulation
        self.grad_accum_steps = config["training"]["gradient_accumulation_steps"]
        
        # Gradient checkpointing
        self.use_gradient_checkpointing = config["training"]["gradient_checkpointing"]
        
        # Training state
        self.current_step = 0
        self.best_val_loss = float('inf')
        
        # Router temperature annealing
        self.router_temperature = config["moe"]["router_temperature"]
        self.router_temperature_min = config["moe"]["router_temperature_min"]
        self.router_temperature_decay = config["moe"]["router_temperature_decay"]
        self.router_temperature_decay_steps = config["moe"]["router_temperature_decay_steps"]
        
        # Logging
        self.log_interval = config["training"]["log_interval"]
        self.eval_interval = config["training"]["eval_interval"]
        self.save_interval = config["training"]["save_interval"]
        
        # History
        self.train_history = []
        self.val_history = []
    
    def get_lr(self) -> float:
        """Get current learning rate."""
        if self.current_step < self.warmup_steps:
            # Linear warmup
            return self.config["training"]["learning_rate"] * (self.current_step / self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            return self.config["training"]["learning_rate"] * 0.5 * (1 + math.cos(math.pi * progress))
    
    def update_learning_rate(self):
        """Update learning rate according to schedule."""
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    def update_router_temperature(self):
        """Update router temperature with annealing."""
        if self.current_step % self.router_temperature_decay_steps == 0:
            new_temp = max(
                self.router_temperature * self.router_temperature_decay,
                self.router_temperature_min
            )
            self.router_temperature = new_temp
            self.model.set_router_temperature(new_temp)
        return self.router_temperature
    
    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        aux_loss_dict: Optional[Dict] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute loss (cross-entropy + auxiliary losses).
        
        Args:
            logits: Model logits [batch_size, seq_len, vocab_size]
            targets: Target tokens [batch_size, seq_len]
            aux_loss_dict: Auxiliary loss dictionary from MoE layers
            
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with loss components
        """
        # Shift targets for next-token prediction
        logits_flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
        targets_flat = targets[:, 1:].reshape(-1)
        
        # Cross-entropy loss
        ce_loss = nn.functional.cross_entropy(logits_flat, targets_flat, ignore_index=-1)
        
        # Combine with auxiliary losses
        loss_dict = {"ce_loss": ce_loss.item()}
        
        if aux_loss_dict is not None:
            aux_loss = aux_loss_dict["aux_loss"]
            total_loss = ce_loss + aux_loss
            loss_dict.update({
                "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss,
                "total_loss": total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss,
            })
            for key, value in aux_loss_dict.items():
                if key != "aux_loss":
                    loss_dict[key] = value if not isinstance(value, torch.Tensor) else value.item()
        else:
            total_loss = ce_loss
            loss_dict["total_loss"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def train_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            batch: Batch of tokenized texts [batch_size, seq_len]
            
        Returns:
            Dictionary with loss and metrics
        """
        self.model.train()
        batch = batch.to(self.device)
        
        # Forward pass
        if self.use_amp:
            if self.device.type == "mps":
                # MPS autocast
                with torch.autocast(device_type="mps", dtype=self.dtype):
                    logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                    loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
            elif torch.cuda.is_available() and self.scaler is not None:
                with torch.cuda.amp.autocast():
                    logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                    loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
            else:
                logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
        else:
            logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
            loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
        
        # Scale loss for gradient accumulation
        loss = loss / self.grad_accum_steps
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Synchronize for MPS
        if self.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        
        # Gradient clipping
        if (self.current_step + 1) % self.grad_accum_steps == 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["training"]["grad_clip"]
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["training"]["grad_clip"]
                )
                self.optimizer.step()
            
            # Synchronize for MPS after optimizer step
            if self.device.type == "mps" and torch.backends.mps.is_available():
                torch.mps.synchronize()
            
            self.optimizer.zero_grad()
            
            # Update learning rate
            lr = self.update_learning_rate()
            loss_dict["learning_rate"] = lr
            
            # Update router temperature
            temp = self.update_router_temperature()
            loss_dict["router_temperature"] = temp
        
        # Compute expert metrics
        if aux_loss_dict is not None:
            # Get routing information (need to recompute or store)
            # For now, we'll skip detailed metrics during training for efficiency
            pass
        
        return loss_dict
    
    @torch.no_grad()
    def eval_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """
        Perform one evaluation step.
        
        Args:
            batch: Batch of tokenized texts [batch_size, seq_len]
            
        Returns:
            Dictionary with loss and metrics
        """
        self.model.eval()
        batch = batch.to(self.device)
        
        # Forward pass
        if self.use_amp:
            if self.device.type == "mps":
                # MPS autocast
                with torch.autocast(device_type="mps", dtype=self.dtype):
                    logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                    loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
            elif torch.cuda.is_available() and self.scaler is not None:
                with torch.cuda.amp.autocast():
                    logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                    loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
            else:
                logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
                loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
        else:
            logits, aux_loss_dict = self.model(batch, return_aux_loss=True)
            loss, loss_dict = self.compute_loss(logits, batch, aux_loss_dict)
        
        return loss_dict
    
    def train(self):
        """Main training loop."""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Check memory
        mem_info = get_memory_usage()
        print(f"Initial memory usage: {mem_info['process_rss_gb']:.2f} GB")
        
        train_iter = iter(self.train_loader)
        
        progress_bar = tqdm(range(self.max_steps), desc="Training")
        
        for step in progress_bar:
            self.current_step = step
            
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
            
            # Training step
            loss_dict = self.train_step(batch)
            
            # Logging
            if step % self.log_interval == 0:
                mem_info = get_memory_usage()
                loss_dict["memory_gb"] = mem_info["process_rss_gb"]
                
                # Update progress bar
                progress_bar.set_postfix({
                    "loss": f"{loss_dict.get('total_loss', 0):.4f}",
                    "ce": f"{loss_dict.get('ce_loss', 0):.4f}",
                    "aux": f"{loss_dict.get('aux_loss', 0):.4f}",
                    "lr": f"{loss_dict.get('learning_rate', 0):.6f}",
                })
                
                self.train_history.append({"step": step, **loss_dict})
            
            # Evaluation
            if step % self.eval_interval == 0 and step > 0:
                val_metrics = self.validate()
                self.val_history.append({"step": step, **val_metrics})
                
                # Save best model
                if val_metrics["total_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["total_loss"]
                    self.save_checkpoint(os.path.join(self.log_dir, "best_model.pt"))
            
            # Save checkpoint
            if step % self.save_interval == 0 and step > 0:
                self.save_checkpoint(os.path.join(self.log_dir, f"checkpoint_step_{step}.pt"))
            
            # Check memory
            if not check_memory_limit(self.config["memory"]["max_memory_gb"]):
                print(f"Warning: Memory usage exceeded limit at step {step}")
                clear_cache()
        
        print("Training complete!")
        self.save_checkpoint(os.path.join(self.log_dir, "final_model.pt"))
        
        # Save training history
        with open(os.path.join(self.log_dir, "train_history.json"), 'w') as f:
            json.dump(self.train_history, f, indent=2)
        with open(os.path.join(self.log_dir, "val_history.json"), 'w') as f:
            json.dump(self.val_history, f, indent=2)
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Run validation.
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        
        total_loss_dict = {}
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            loss_dict = self.eval_step(batch)
            
            for key, value in loss_dict.items():
                if key not in total_loss_dict:
                    total_loss_dict[key] = 0.0
                total_loss_dict[key] += value
            
            num_batches += 1
        
        # Average metrics
        avg_metrics = {k: v / num_batches for k, v in total_loss_dict.items()}
        
        print(f"\nValidation - Loss: {avg_metrics.get('total_loss', 0):.4f}, "
              f"CE: {avg_metrics.get('ce_loss', 0):.4f}, "
              f"Aux: {avg_metrics.get('aux_loss', 0):.4f}")
        
        return avg_metrics
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "step": self.current_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_step = checkpoint["step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float('inf'))
        
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        print(f"Loaded checkpoint from {path}")

