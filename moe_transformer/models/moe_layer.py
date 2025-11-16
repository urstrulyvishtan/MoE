"""
Mixture of Experts Layer Implementation

Implements a sparse MoE layer with expert capacity, token routing,
and efficient expert parallelization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from ..models.router import Router
from ..training.losses import compute_aux_loss


class ExpertNetwork(nn.Module):
    """
    Individual expert network (feedforward network).
    
    Each expert is a standard two-layer MLP with GELU activation.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        """
        Initialize expert network.
        
        Args:
            d_model: Input/output dimension
            d_ffn: Hidden dimension of feedforward layer
            dropout: Dropout probability
            use_bias: Whether to use bias in linear layers
        """
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        
        self.w1 = nn.Linear(d_model, d_ffn, bias=use_bias)
        self.w2 = nn.Linear(d_ffn, d_model, bias=use_bias)
        self.w3 = nn.Linear(d_model, d_ffn, bias=use_bias)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert network.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        # SwiGLU activation
        gate = self.w1(x)
        up = self.w3(x)
        gate = F.silu(gate)
        out = gate * up
        out = self.dropout(out)
        out = self.w2(out)
        return out


class MoELayer(nn.Module):
    """
    Mixture of Experts Layer with sparse routing.
    
    Routes tokens to top-k experts and applies expert capacity
    to handle overflow tokens.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        num_experts: int,
        top_k: int = 2,
        expert_capacity_factor: float = 1.25,
        router_temperature: float = 1.0,
        dropout: float = 0.1,
        expert_dropout: float = 0.1,
        use_bias: bool = False,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
    ):
        """
        Initialize MoE layer.
        
        Args:
            d_model: Model dimension
            d_ffn: Feedforward dimension
            num_experts: Number of expert networks
            top_k: Number of experts to route each token to
            expert_capacity_factor: Capacity factor for expert capacity calculation
            router_temperature: Temperature for router softmax
            dropout: General dropout probability
            expert_dropout: Dropout probability in expert networks
            use_bias: Whether to use bias in linear layers
            aux_loss_coef: Coefficient for auxiliary load balancing loss
            z_loss_coef: Coefficient for z-loss regularization
        """
        super().__init__()
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_capacity_factor = expert_capacity_factor
        self.aux_loss_coef = aux_loss_coef
        self.z_loss_coef = z_loss_coef
        
        # Router network
        self.router = Router(
            d_model=d_model,
            num_experts=num_experts,
            temperature=router_temperature,
            top_k=top_k,
        )
        
        # Expert networks
        self.experts = nn.ModuleList([
            ExpertNetwork(
                d_model=d_model,
                d_ffn=d_ffn,
                dropout=expert_dropout,
                use_bias=use_bias,
            )
            for _ in range(num_experts)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
    def set_router_temperature(self, temperature: float):
        """Update router temperature."""
        self.router.set_temperature(temperature)
    
    def _compute_expert_capacity(
        self,
        batch_size: int,
        seq_len: int,
    ) -> int:
        """
        Compute expert capacity based on expected token load.
        
        Args:
            batch_size: Batch size
            seq_len: Sequence length
            
        Returns:
            Expert capacity (number of tokens per expert)
        """
        num_tokens = batch_size * seq_len
        # Each token is routed to top_k experts, so total expert assignments = num_tokens * top_k
        total_expert_assignments = num_tokens * self.top_k
        # Average tokens per expert
        avg_tokens_per_expert = total_expert_assignments / self.num_experts
        # Capacity is average multiplied by capacity factor
        capacity = int(avg_tokens_per_expert * self.expert_capacity_factor)
        # Ensure capacity is at least 1
        capacity = max(1, capacity)
        return capacity
    
    def _route_tokens_to_experts(
        self,
        x: torch.Tensor,
        top_k_weights: torch.Tensor,
        top_k_indices: torch.Tensor,
        expert_capacity: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Route tokens to experts with capacity constraints.
        
        Implements batch priority routing where tokens are assigned
        to experts based on routing weights, with overflow tokens
        dropped if capacity is exceeded.
        
        Args:
            x: Input tokens [batch_size, seq_len, d_model]
            top_k_weights: Top-k routing weights [batch_size, seq_len, top_k]
            top_k_indices: Top-k expert indices [batch_size, seq_len, top_k]
            expert_capacity: Capacity per expert
            
        Returns:
            expert_inputs: Token inputs for each expert [num_experts, expert_capacity, d_model]
            expert_weights: Routing weights for each expert [num_experts, expert_capacity]
            expert_token_map: Mapping from expert position to original token position [num_experts, expert_capacity, 3]
            num_tokens_per_expert: Number of tokens assigned to each expert [num_experts]
        """
        batch_size, seq_len, d_model = x.shape
        device = x.device
        
        # Flatten batch and sequence dimensions
        num_tokens = batch_size * seq_len
        x_flat = x.reshape(num_tokens, d_model)  # [num_tokens, d_model]
        top_k_weights_flat = top_k_weights.reshape(num_tokens, self.top_k)  # [num_tokens, top_k]
        top_k_indices_flat = top_k_indices.reshape(num_tokens, self.top_k)  # [num_tokens, top_k]
        
        # Initialize expert buffers
        expert_inputs = torch.zeros(
            self.num_experts, expert_capacity, d_model,
            device=device, dtype=x.dtype
        )
        expert_weights = torch.zeros(
            self.num_experts, expert_capacity,
            device=device, dtype=x.dtype
        )
        expert_token_map = torch.zeros(
            self.num_experts, expert_capacity, 3,
            device=device, dtype=torch.long
        )
        num_tokens_per_expert = torch.zeros(
            self.num_experts,
            device=device, dtype=torch.long
        )
        
        # Track which tokens have been assigned
        token_indices = torch.arange(num_tokens, device=device)
        
        # Create batch and sequence indices for each token
        batch_indices = token_indices // seq_len
        seq_indices = token_indices % seq_len
        
        # Sort tokens by routing weight (highest first) for priority routing
        for k in range(self.top_k):
            # Get expert indices and weights for this k
            expert_idx = top_k_indices_flat[:, k]  # [num_tokens]
            weights = top_k_weights_flat[:, k]  # [num_tokens]
            
            # Sort by weight (descending) to prioritize high-weight tokens
            sorted_indices = torch.argsort(weights, descending=True)
            
            for sorted_idx in sorted_indices:
                token_idx = sorted_idx.item()
                expert_id = expert_idx[token_idx].item()
                weight = weights[token_idx].item()
                
                # Check if expert has capacity
                if num_tokens_per_expert[expert_id] < expert_capacity:
                    pos = num_tokens_per_expert[expert_id].item()
                    
                    # Assign token to expert
                    expert_inputs[expert_id, pos] = x_flat[token_idx]
                    expert_weights[expert_id, pos] = weight
                    expert_token_map[expert_id, pos, 0] = batch_indices[token_idx]
                    expert_token_map[expert_id, pos, 1] = seq_indices[token_idx]
                    expert_token_map[expert_id, pos, 2] = token_idx
                    
                    num_tokens_per_expert[expert_id] += 1
        
        return expert_inputs, expert_weights, expert_token_map, num_tokens_per_expert
    
    def _combine_expert_outputs(
        self,
        expert_outputs: torch.Tensor,
        expert_weights: torch.Tensor,
        expert_token_map: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
        batch_size: int,
        seq_len: int,
        d_model: int,
    ) -> torch.Tensor:
        """
        Combine expert outputs back into original token positions.
        
        Args:
            expert_outputs: Expert outputs [num_experts, expert_capacity, d_model]
            expert_weights: Routing weights [num_experts, expert_capacity]
            expert_token_map: Token mapping [num_experts, expert_capacity, 3]
            num_tokens_per_expert: Tokens per expert [num_experts]
            batch_size: Original batch size
            seq_len: Original sequence length
            d_model: Model dimension
            
        Returns:
            Combined outputs [batch_size, seq_len, d_model]
        """
        device = expert_outputs.device
        output = torch.zeros(batch_size, seq_len, d_model, device=device, dtype=expert_outputs.dtype)
        weight_sum = torch.zeros(batch_size, seq_len, device=device, dtype=expert_outputs.dtype)
        
        # Accumulate expert outputs for each token
        for expert_id in range(self.num_experts):
            num_tokens = num_tokens_per_expert[expert_id].item()
            if num_tokens == 0:
                continue
            
            for pos in range(num_tokens):
                batch_idx = expert_token_map[expert_id, pos, 0].item()
                seq_idx = expert_token_map[expert_id, pos, 1].item()
                weight = expert_weights[expert_id, pos]
                expert_out = expert_outputs[expert_id, pos]
                
                # Accumulate weighted output
                output[batch_idx, seq_idx] += weight * expert_out
                weight_sum[batch_idx, seq_idx] += weight
        
        # Normalize by weight sum (handle cases where tokens might be dropped)
        output = output / (weight_sum.unsqueeze(-1) + 1e-9)
        
        return output
    
    def forward(
        self,
        x: torch.Tensor,
        return_aux_loss: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Forward pass through MoE layer.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            return_aux_loss: Whether to compute and return auxiliary losses
            
        Returns:
            output: Output tensor [batch_size, seq_len, d_model]
            aux_loss_dict: Dictionary with auxiliary loss information (if return_aux_loss)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Compute routing
        top_k_weights, top_k_indices, router_logits, router_probs = self.router.top_k_gating(x)
        
        # Compute expert capacity
        expert_capacity = self._compute_expert_capacity(batch_size, seq_len)
        
        # Route tokens to experts
        expert_inputs, expert_weights, expert_token_map, num_tokens_per_expert = \
            self._route_tokens_to_experts(
                x, top_k_weights, top_k_indices, expert_capacity
            )
        
        # Process tokens through experts
        # Use vectorized processing for better GPU utilization
        expert_outputs = torch.zeros_like(expert_inputs)
        for expert_id in range(self.num_experts):
            num_tokens = num_tokens_per_expert[expert_id].item()
            if num_tokens > 0:
                expert_input = expert_inputs[expert_id, :num_tokens]  # [num_tokens, d_model]
                expert_output = self.experts[expert_id](expert_input)  # [num_tokens, d_model]
                expert_outputs[expert_id, :num_tokens] = expert_output
        
        # Synchronize after expert processing for MPS
        if expert_outputs.device.type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        
        # Combine expert outputs
        output = self._combine_expert_outputs(
            expert_outputs, expert_weights, expert_token_map,
            num_tokens_per_expert, batch_size, seq_len, d_model
        )
        
        output = self.dropout(output)
        
        # Compute auxiliary losses if requested
        aux_loss_dict = None
        if return_aux_loss:
            aux_loss, loss_dict = compute_aux_loss(
                router_probs=router_probs,
                expert_indices=top_k_indices,
                router_logits=router_logits,
                num_experts=self.num_experts,
                aux_loss_coef=self.aux_loss_coef,
                z_loss_coef=self.z_loss_coef,
            )
            aux_loss_dict = {
                "aux_loss": aux_loss,
                **loss_dict,
            }
        
        return output, aux_loss_dict

