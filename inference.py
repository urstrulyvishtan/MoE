"""
Inference script for Mixture of Experts Transformer.

Performs text generation and benchmarking.
"""

import os
import sys
import yaml
import argparse
import torch
import time
from typing import List

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moe_transformer.models import MoETransformer
from moe_transformer.data import get_tokenizer
from moe_transformer.utils import get_device_and_dtype, estimate_model_size, get_memory_usage
from moe_transformer.utils.metrics import compute_expert_metrics


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_text(
    model: MoETransformer,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int = 50,
    device: torch.device = None,
) -> str:
    """
    Generate text from prompt.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer instance
        prompt: Input text prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        device: Device to run on
        
    Returns:
        Generated text
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    input_ids = input_ids.to(device)
    
    generated = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            logits, _ = model(generated, return_aux_loss=False)
            
            # Get logits for last token
            next_token_logits = logits[0, -1, :] / temperature
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            
            # Stop if sequence length exceeds max
            if generated.shape[1] >= model.model.blocks[0].d_model:  # Using max_seq_len from model
                break
    
    # Decode generated text
    generated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    return generated_text


def benchmark_inference(
    model: MoETransformer,
    batch_size: int = 1,
    seq_len: int = 512,
    num_iterations: int = 10,
    device: torch.device = None,
) -> dict:
    """
    Benchmark inference performance.
    
    Args:
        model: Trained model
        batch_size: Batch size for inference
        seq_len: Sequence length
        num_iterations: Number of iterations to run
        device: Device to run on
        
    Returns:
        Dictionary with benchmark results
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    
    # Create dummy input
    vocab_size = model.vocab_size
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(dummy_input, return_aux_loss=False)
    
    # Benchmark
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(dummy_input, return_aux_loss=False)
    
    torch.mps.synchronize() if torch.backends.mps.is_available() else None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    throughput = (batch_size * seq_len) / avg_time
    
    return {
        "total_time": total_time,
        "avg_time_per_batch": avg_time,
        "throughput_tokens_per_sec": throughput,
        "latency_ms": avg_time * 1000,
    }


def analyze_expert_routing(
    model: MoETransformer,
    tokenizer,
    text: str,
    device: torch.device = None,
) -> dict:
    """
    Analyze expert routing for given text.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer instance
        text: Input text to analyze
        device: Device to run on
        
    Returns:
        Dictionary with routing analysis
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    
    # Tokenize
    input_ids = tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")
    input_ids = input_ids.to(device)
    
    # Get routing information
    # This requires modifying forward pass to return routing info
    # For now, we'll run inference and note that detailed routing
    # would require additional model modifications
    
    with torch.no_grad():
        logits, aux_loss_dict = model(input_ids, return_aux_loss=True)
    
    results = {
        "text_length": len(text.split()),
        "num_tokens": input_ids.shape[1],
        "aux_loss": aux_loss_dict["aux_loss"].item() if aux_loss_dict else None,
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Inference for MoE Transformer")
    parser.add_argument(
        "--config",
        type=str,
        default="moe_transformer/configs/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark",
    )
    parser.add_argument(
        "--analyze",
        type=str,
        default=None,
        help="Analyze expert routing for given text",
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
    
    # Get tokenizer
    tokenizer = get_tokenizer(vocab_size=config["model"]["vocab_size"])
    
    # Create model
    print("Loading model...")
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
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    
    if dtype == torch.bfloat16:
        model = model.to(dtype)
    
    # Print model info
    param_counts = model.count_parameters(active_only=False)
    active_param_counts = model.count_parameters(active_only=True)
    model_size = estimate_model_size(model)
    
    print("\n" + "="*50)
    print("Model Information")
    print("="*50)
    print(f"Total parameters: {param_counts['total_params']:,}")
    print(f"Active parameters (per forward pass): {active_param_counts['active_params']:,}")
    print(f"Estimated model size: {model_size['param_memory_gb']:.2f} GB")
    print("="*50 + "\n")
    
    # Text generation
    print(f"\nGenerating text from prompt: '{args.prompt}'")
    print("-" * 50)
    generated = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        device=device,
    )
    print(generated)
    print("-" * 50)
    
    # Benchmark
    if args.benchmark:
        print("\nRunning inference benchmark...")
        benchmark_results = benchmark_inference(
            model=model,
            batch_size=config["training"]["batch_size"],
            seq_len=config["model"]["max_seq_len"],
            num_iterations=10,
            device=device,
        )
        
        print("\n" + "="*50)
        print("Benchmark Results")
        print("="*50)
        print(f"Average latency: {benchmark_results['latency_ms']:.2f} ms")
        print(f"Throughput: {benchmark_results['throughput_tokens_per_sec']:.2f} tokens/sec")
        print("="*50)
    
    # Analyze routing
    if args.analyze:
        print(f"\nAnalyzing expert routing for: '{args.analyze}'")
        routing_analysis = analyze_expert_routing(
            model=model,
            tokenizer=tokenizer,
            text=args.analyze,
            device=device,
        )
        
        print("\n" + "="*50)
        print("Routing Analysis")
        print("="*50)
        for key, value in routing_analysis.items():
            print(f"{key}: {value}")
        print("="*50)
    
    # Memory usage
    mem_info = get_memory_usage()
    print(f"\nMemory usage: {mem_info['process_rss_gb']:.2f} GB")


if __name__ == "__main__":
    main()

