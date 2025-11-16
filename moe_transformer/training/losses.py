"""
Loss functions for Mixture of Experts training.

Includes auxiliary load balancing loss to prevent expert collapse
and encourage uniform expert utilization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_balancing_loss(
    router_probs: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """
    Compute auxiliary load balancing loss.
    
    Encourages uniform expert utilization by penalizing the variance
    in the fraction of tokens routed to each expert.
    
    Args:
        router_probs: Routing probabilities [batch_size, seq_len, num_experts]
        expert_indices: Selected expert indices [batch_size, seq_len, top_k]
        num_experts: Total number of experts
        
    Returns:
        Loss scalar encouraging load balancing
    """
    batch_size, seq_len = router_probs.shape[:2]
    
    # Compute fraction of tokens routed to each expert
    # Create one-hot encoding of selected experts
    expert_mask = torch.zeros(
        batch_size, seq_len, num_experts,
        device=router_probs.device,
        dtype=router_probs.dtype
    )
    
    # For each token, mark which experts were selected
    batch_idx = torch.arange(batch_size, device=router_probs.device)[:, None].expand(-1, seq_len)
    seq_idx = torch.arange(seq_len, device=router_probs.device)[None, :].expand(batch_size, -1)
    
    for k in range(expert_indices.shape[-1]):
        expert_idx = expert_indices[:, :, k]  # [batch_size, seq_len]
        expert_mask[batch_idx, seq_idx, expert_idx] = 1.0
    
    # Compute load per expert (fraction of tokens)
    load = expert_mask.mean(dim=(0, 1))  # [num_experts]
    
    # Compute router probability per expert (average routing prob)
    router_prob_per_expert = router_probs.mean(dim=(0, 1))  # [num_experts]
    
    # Load balancing loss: encourages load to match router_prob_per_expert
    # Using coefficient of variation squared
    aux_loss = num_experts * torch.sum(load * router_prob_per_expert)
    
    return aux_loss


def z_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute z-loss regularization.
    
    Penalizes large router logits to stabilize training and prevent
    extreme routing decisions.
    
    Args:
        logits: Router logits [batch_size, seq_len, num_experts]
        
    Returns:
        Loss scalar for z-loss regularization
    """
    return torch.mean(torch.square(torch.logsumexp(logits, dim=-1)))


def compute_aux_loss(
    router_probs: torch.Tensor,
    expert_indices: torch.Tensor,
    router_logits: torch.Tensor,
    num_experts: int,
    aux_loss_coef: float = 0.01,
    z_loss_coef: float = 0.001,
) -> tuple[torch.Tensor, dict]:
    """
    Compute combined auxiliary losses for MoE training.
    
    Args:
        router_probs: Routing probabilities [batch_size, seq_len, num_experts]
        expert_indices: Selected expert indices [batch_size, seq_len, top_k]
        router_logits: Raw router logits [batch_size, seq_len, num_experts]
        num_experts: Total number of experts
        aux_loss_coef: Coefficient for load balancing loss
        z_loss_coef: Coefficient for z-loss regularization
        
    Returns:
        total_aux_loss: Combined auxiliary loss
        loss_dict: Dictionary with individual loss components
    """
    balance_loss = load_balancing_loss(router_probs, expert_indices, num_experts)
    z_reg_loss = z_loss(router_logits)
    
    total_aux_loss = aux_loss_coef * balance_loss + z_loss_coef * z_reg_loss
    
    loss_dict = {
        "load_balancing_loss": balance_loss.item(),
        "z_loss": z_reg_loss.item(),
        "aux_loss": total_aux_loss.item(),
    }
    
    return total_aux_loss, loss_dict

