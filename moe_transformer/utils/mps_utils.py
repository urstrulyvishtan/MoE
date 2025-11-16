"""
MPS-specific utilities for M1 GPU optimization.
"""

import torch


def enable_mps_fallback():
    """Enable MPS fallback for better compatibility."""
    if torch.backends.mps.is_available():
        # Set environment variable for better MPS behavior
        import os
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
        return True
    return False


def get_mps_device_info():
    """Get MPS device information."""
    if not torch.backends.mps.is_available():
        return None
    
    info = {
        "available": True,
        "built": torch.backends.mps.is_built(),
    }
    
    try:
        # Try to get device count (MPS only has one device)
        info["device_count"] = 1
    except Exception:
        info["device_count"] = 0
    
    return info


def optimize_for_mps(model: torch.nn.Module):
    """
    Apply MPS-specific optimizations to model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model with optimizations applied
    """
    if not torch.backends.mps.is_available():
        return model
    
    # Enable optimizations
    if hasattr(torch.backends.mps, 'allow_tf32'):
        torch.backends.mps.allow_tf32 = True
    
    # Note: torch.compile doesn't work well with MPS yet, so we skip it
    # Instead, we rely on MPS's built-in optimizations and bfloat16
    
    return model


def mps_synchronize():
    """Synchronize MPS operations."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def clear_mps_cache():
    """Clear MPS cache."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

