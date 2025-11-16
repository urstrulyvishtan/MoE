"""
Router Network for Mixture of Experts

Implements a temperature-scaled softmax routing mechanism that assigns
tokens to experts based on learned logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Router(nn.Module):
    """
    Router network that maps token representations to expert assignments.
    
    Uses temperature-scaled softmax to control the sharpness of routing
    decisions. Higher temperature leads to more uniform routing, lower
    temperature leads to more deterministic expert selection.
    """
    
    def __init__(
        self,
        d_model: int,
        num_experts: int,
        temperature: float = 1.0,
        top_k: int = 2,
    ):
        """
        Initialize router network.
        
        Args:
            d_model: Hidden dimension of input tokens
            num_experts: Number of expert networks
            temperature: Initial temperature for softmax scaling
            top_k: Number of experts to select per token
        """
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.temperature = temperature
        self.top_k = top_k
        
        # Linear projection from token dimension to expert logits
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        
        # Initialize gate weights to small random values
        nn.init.normal_(self.gate.weight, std=0.02)
        
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute routing weights for tokens.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            
        Returns:
            weights: Routing weights of shape [batch_size, seq_len, num_experts]
            logits: Raw logits before softmax of shape [batch_size, seq_len, num_experts]
        """
        # Compute raw logits
        logits = self.gate(x)  # [batch_size, seq_len, num_experts]
        
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        
        # Compute softmax weights
        weights = F.softmax(scaled_logits, dim=-1)
        
        return weights, logits
    
    def set_temperature(self, temperature: float):
        """Update routing temperature."""
        self.temperature = temperature
    
    def top_k_gating(
        self, 
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute top-k expert assignments with gating weights.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            
        Returns:
            top_k_weights: Gating weights for selected experts [batch_size, seq_len, top_k]
            top_k_indices: Indices of selected experts [batch_size, seq_len, top_k]
            logits: Raw router logits [batch_size, seq_len, num_experts]
            probs: Probability distribution over experts [batch_size, seq_len, num_experts]
        """
        probs, logits = self.forward(x)
        
        # Select top-k experts
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        
        # Normalize top-k weights to sum to 1
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)
        
        return top_k_weights, top_k_indices, logits, probs

