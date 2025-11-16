"""
Metrics for tracking expert utilization and routing patterns.
"""

import torch
import numpy as np


def compute_expert_utilization(
    expert_indices: torch.Tensor,
    num_experts: int,
) -> dict:
    """
    Compute expert utilization statistics.
    
    Args:
        expert_indices: Selected expert indices [batch_size, seq_len, top_k]
        num_experts: Total number of experts
        
    Returns:
        Dictionary with utilization metrics
    """
    batch_size, seq_len, top_k = expert_indices.shape
    total_tokens = batch_size * seq_len * top_k
    
    # Flatten and count expert usage
    expert_indices_flat = expert_indices.flatten().cpu().numpy()
    expert_counts = np.bincount(expert_indices_flat, minlength=num_experts)
    expert_usage = expert_counts / total_tokens
    
    # Compute statistics
    mean_usage = expert_usage.mean()
    std_usage = expert_usage.std()
    min_usage = expert_usage.min()
    max_usage = expert_usage.max()
    
    # Coefficient of variation (standard deviation / mean)
    cv = std_usage / (mean_usage + 1e-9)
    
    # Number of active experts (experts used at least once)
    num_active = (expert_counts > 0).sum()
    
    return {
        "mean_utilization": float(mean_usage),
        "std_utilization": float(std_usage),
        "min_utilization": float(min_usage),
        "max_utilization": float(max_usage),
        "utilization_cv": float(cv),
        "num_active_experts": int(num_active),
        "expert_usage": expert_usage.tolist(),
    }


def compute_routing_entropy(
    router_probs: torch.Tensor,
) -> dict:
    """
    Compute routing entropy to measure routing diversity.
    
    Higher entropy indicates more diverse routing decisions.
    
    Args:
        router_probs: Routing probabilities [batch_size, seq_len, num_experts]
        
    Returns:
        Dictionary with entropy metrics
    """
    # Add small epsilon to avoid log(0)
    probs = router_probs + 1e-9
    probs = probs / probs.sum(dim=-1, keepdim=True)
    
    # Compute entropy per token
    entropy = -(probs * torch.log(probs)).sum(dim=-1)  # [batch_size, seq_len]
    
    # Average entropy across tokens
    mean_entropy = entropy.mean().item()
    
    # Maximum possible entropy (uniform distribution)
    num_experts = router_probs.shape[-1]
    max_entropy = np.log(num_experts)
    
    # Normalized entropy (0 = deterministic, 1 = uniform)
    normalized_entropy = mean_entropy / max_entropy if max_entropy > 0 else 0.0
    
    return {
        "routing_entropy": float(mean_entropy),
        "normalized_entropy": float(normalized_entropy),
        "max_entropy": float(max_entropy),
    }


def compute_load_variance(
    expert_indices: torch.Tensor,
    num_experts: int,
) -> dict:
    """
    Compute load variance across experts.
    
    Lower variance indicates more balanced expert utilization.
    
    Args:
        expert_indices: Selected expert indices [batch_size, seq_len, top_k]
        num_experts: Total number of experts
        
    Returns:
        Dictionary with load variance metrics
    """
    batch_size, seq_len, top_k = expert_indices.shape
    total_tokens = batch_size * seq_len * top_k
    
    # Count expert usage
    expert_indices_flat = expert_indices.flatten().cpu().numpy()
    expert_counts = np.bincount(expert_indices_flat, minlength=num_experts)
    expert_loads = expert_counts / total_tokens
    
    # Compute variance
    load_variance = expert_loads.var()
    load_std = expert_loads.std()
    
    # Ideal load (uniform distribution)
    ideal_load = 1.0 / num_experts
    load_imbalance = load_std / ideal_load if ideal_load > 0 else 0.0
    
    return {
        "load_variance": float(load_variance),
        "load_std": float(load_std),
        "load_imbalance": float(load_imbalance),
        "ideal_load": float(ideal_load),
    }


def compute_expert_metrics(
    router_probs: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> dict:
    """
    Compute comprehensive expert routing metrics.
    
    Args:
        router_probs: Routing probabilities [batch_size, seq_len, num_experts]
        expert_indices: Selected expert indices [batch_size, seq_len, top_k]
        num_experts: Total number of experts
        
    Returns:
        Dictionary with all expert metrics
    """
    utilization = compute_expert_utilization(expert_indices, num_experts)
    entropy = compute_routing_entropy(router_probs)
    load_stats = compute_load_variance(expert_indices, num_experts)
    
    return {
        **utilization,
        **entropy,
        **load_stats,
    }

