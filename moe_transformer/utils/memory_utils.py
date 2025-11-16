"""
Memory utilities for managing memory constraints on M1 MacBook.
"""

import torch
import psutil
import os


def get_memory_usage() -> dict:
    """
    Get current memory usage statistics.
    
    Returns:
        Dictionary with memory usage in GB
    """
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    
    # Convert to GB
    rss_gb = mem_info.rss / (1024 ** 3)
    vms_gb = mem_info.vms / (1024 ** 3)
    
    # System memory
    system_mem = psutil.virtual_memory()
    system_total_gb = system_mem.total / (1024 ** 3)
    system_available_gb = system_mem.available / (1024 ** 3)
    system_used_gb = system_mem.used / (1024 ** 3)
    
    # GPU memory if available
    gpu_mem = {}
    if torch.backends.mps.is_available():
        # MPS doesn't provide direct memory stats, but we can estimate
        pass
    elif torch.cuda.is_available():
        gpu_mem["allocated_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
        gpu_mem["reserved_gb"] = torch.cuda.memory_reserved() / (1024 ** 3)
    
    return {
        "process_rss_gb": rss_gb,
        "process_vms_gb": vms_gb,
        "system_total_gb": system_total_gb,
        "system_available_gb": system_available_gb,
        "system_used_gb": system_used_gb,
        "system_usage_percent": system_mem.percent,
        **{f"gpu_{k}": v for k, v in gpu_mem.items()},
    }


def check_memory_limit(max_memory_gb: float) -> bool:
    """
    Check if current memory usage is below limit.
    
    Args:
        max_memory_gb: Maximum allowed memory in GB
        
    Returns:
        True if memory usage is below limit
    """
    mem_info = get_memory_usage()
    return mem_info["process_rss_gb"] < max_memory_gb


def clear_cache():
    """Clear PyTorch cache."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        # MPS requires explicit synchronization
        torch.mps.synchronize()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_device_and_dtype(use_mps: bool = True, dtype_str: str = "bfloat16"):
    """
    Get appropriate device and dtype for M1 MacBook.
    
    Args:
        use_mps: Whether to use MPS backend
        dtype_str: Desired dtype as string
        
    Returns:
        device: PyTorch device
        dtype: PyTorch dtype
    """
    if use_mps and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(dtype_str, torch.bfloat16)
    
    return device, dtype


def estimate_model_size(model: torch.nn.Module) -> dict:
    """
    Estimate model size in parameters and memory.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with size estimates
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate memory (assuming float32 by default, adjust for mixed precision)
    param_memory_gb = total_params * 4 / (1024 ** 3)  # 4 bytes per float32
    
    # Rough estimate for activations (depends on batch size, seq length)
    buffer_memory_gb = sum(b.numel() * b.element_size() for b in model.buffers()) / (1024 ** 3)
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "param_memory_gb": param_memory_gb,
        "buffer_memory_gb": buffer_memory_gb,
        "total_memory_estimate_gb": param_memory_gb + buffer_memory_gb,
    }

