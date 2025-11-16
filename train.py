"""
Training script for Mixture of Experts Transformer.
"""

import os
import sys
import yaml
import argparse
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moe_transformer.models import MoETransformer
from moe_transformer.data import get_tokenizer, prepare_dataset, create_dataloader
from moe_transformer.training import MoETrainer
from moe_transformer.utils import get_device_and_dtype, estimate_model_size, get_memory_usage


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Train MoE Transformer")
    parser.add_argument(
        "--config",
        type=str,
        default="moe_transformer/configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Get device and dtype
    device, dtype = get_device_and_dtype(
        use_mps=config["device"]["use_mps"],
        dtype_str=config["device"]["dtype"],
    )
    
    print(f"Using device: {device}, dtype: {dtype}")
    print(f"Device available: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}")
    
    # Get tokenizer
    tokenizer = get_tokenizer(vocab_size=config["model"]["vocab_size"])
    
    # Prepare datasets
    print("Loading dataset...")
    train_dataset, val_dataset = prepare_dataset(
        dataset_name=config["data"]["dataset"],
        data_path=config["data"]["data_path"],
        cache_dir=config["data"]["cache_dir"],
        tokenizer=tokenizer,
        max_seq_len=config["model"]["max_seq_len"],
        train_split=0.9,
    )
    
    # Create data loaders
    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    
    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    
    # Create model
    print("Creating model...")
    model = MoETransformer(
        vocab_size=config["model"]["vocab_size"],
        d_model=config["model"]["d_model"],
        n_layers=config["model"]["n_layers"],
        n_heads=config["model"]["n_heads"],
        d_ffn=config["model"]["d_ffn"],
        max_seq_len=config["model"]["max_seq_len"],
        dropout=config["model"]["dropout"],
        use_bias=config["model"]["use_bias"],
        moe_layers=config["moe"]["moe_layers"],
        num_experts=config["moe"]["num_experts"],
        top_k=config["moe"]["top_k"],
        expert_capacity_factor=config["moe"]["expert_capacity_factor"],
        router_temperature=config["moe"]["router_temperature"],
        expert_dropout=config["moe"]["expert_dropout"],
        aux_loss_coef=config["moe"]["aux_loss_coef"],
        z_loss_coef=config["moe"]["z_loss_coef"],
    )
    
    # Print model info
    param_counts = model.count_parameters(active_only=False)
    active_param_counts = model.count_parameters(active_only=True)
    model_size = estimate_model_size(model)
    
    print("\n" + "="*50)
    print("Model Information")
    print("="*50)
    print(f"Total parameters: {param_counts['total_params']:,}")
    print(f"Trainable parameters: {param_counts['trainable_params']:,}")
    print(f"Active parameters (per forward pass): {active_param_counts['active_params']:,}")
    print(f"Estimated model size: {model_size['param_memory_gb']:.2f} GB")
    print("="*50 + "\n")
    
    # Create trainer
    log_dir = os.path.join(
        config["logging"]["log_dir"],
        config["logging"]["experiment_name"]
    )
    os.makedirs(log_dir, exist_ok=True)
    
    trainer = MoETrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        dtype=dtype,
        config=config,
        log_dir=log_dir,
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Print memory usage
    mem_info = get_memory_usage()
    print(f"Initial memory usage: {mem_info['process_rss_gb']:.2f} GB")
    print(f"System available memory: {mem_info['system_available_gb']:.2f} GB")
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    print("Training complete!")
    print(f"Logs and checkpoints saved to: {log_dir}")


if __name__ == "__main__":
    main()

