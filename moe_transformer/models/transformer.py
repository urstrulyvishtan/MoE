"""
Decoder-only Transformer with Mixture of Experts

Implements a GPT-style transformer with sparse MoE layers
at specified positions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

from .moe_layer import MoELayer


class Attention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        """
        Initialize attention module.
        
        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            dropout: Dropout probability
            use_bias: Whether to use bias in linear layers
        """
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout
        
        # Linear projections
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=use_bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=use_bias)
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_out = nn.Dropout(dropout)
        
        # Initialize weights
        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through attention.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Attention mask [batch_size, seq_len, seq_len] or None
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape
        device = x.device
        
        # Compute Q, K, V
        qkv = self.qkv_proj(x)  # [batch_size, seq_len, 3 * d_model]
        q, k, v = qkv.chunk(3, dim=-1)  # Each: [batch_size, seq_len, d_model]
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [batch_size, n_heads, seq_len, d_head]
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)  # [batch_size, n_heads, seq_len, seq_len]
        
        # Apply causal mask if not provided
        if mask is None:
            # Create causal mask
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        else:
            scores = scores.masked_fill(mask.unsqueeze(1), float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout_attn(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)  # [batch_size, n_heads, seq_len, d_head]
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()  # [batch_size, seq_len, n_heads, d_head]
        attn_output = attn_output.view(batch_size, seq_len, d_model)  # [batch_size, seq_len, d_model]
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout_out(attn_output)
        
        return attn_output


class FeedForward(nn.Module):
    """Standard feedforward network."""
    
    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        """
        Initialize feedforward network.
        
        Args:
            d_model: Model dimension
            d_ffn: Feedforward dimension
            dropout: Dropout probability
            use_bias: Whether to use bias in linear layers
        """
        super().__init__()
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
        Forward pass through feedforward network.
        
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


class TransformerBlock(nn.Module):
    """Transformer block with attention and feedforward."""
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        dropout: float = 0.1,
        use_bias: bool = False,
        is_moe: bool = False,
        moe_config: Optional[dict] = None,
    ):
        """
        Initialize transformer block.
        
        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ffn: Feedforward dimension
            dropout: Dropout probability
            use_bias: Whether to use bias in linear layers
            is_moe: Whether this block uses MoE
            moe_config: Configuration dict for MoE layer (if is_moe=True)
        """
        super().__init__()
        self.is_moe = is_moe
        
        # Attention
        self.attn = Attention(d_model, n_heads, dropout, use_bias)
        self.attn_norm = nn.LayerNorm(d_model)
        
        # Feedforward (either standard or MoE)
        if is_moe and moe_config is not None:
            self.ffn = MoELayer(
                d_model=d_model,
                d_ffn=d_ffn,
                num_experts=moe_config["num_experts"],
                top_k=moe_config["top_k"],
                expert_capacity_factor=moe_config["expert_capacity_factor"],
                router_temperature=moe_config["router_temperature"],
                dropout=dropout,
                expert_dropout=moe_config.get("expert_dropout", dropout),
                use_bias=use_bias,
                aux_loss_coef=moe_config.get("aux_loss_coef", 0.01),
                z_loss_coef=moe_config.get("z_loss_coef", 0.001),
            )
        else:
            self.ffn = FeedForward(d_model, d_ffn, dropout, use_bias)
        
        self.ffn_norm = nn.LayerNorm(d_model)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_aux_loss: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Forward pass through transformer block.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Attention mask or None
            return_aux_loss: Whether to return auxiliary losses (for MoE)
            
        Returns:
            output: Output tensor [batch_size, seq_len, d_model]
            aux_loss_dict: Auxiliary loss dict (if MoE and return_aux_loss)
        """
        # Attention with residual
        attn_out = self.attn(self.attn_norm(x), mask)
        x = x + attn_out
        
        # Feedforward with residual
        if self.is_moe:
            ffn_out, aux_loss_dict = self.ffn(self.ffn_norm(x), return_aux_loss=return_aux_loss)
            x = x + ffn_out
        else:
            ffn_out = self.ffn(self.ffn_norm(x))
            x = x + ffn_out
            aux_loss_dict = None
        
        return x, aux_loss_dict


class MoETransformer(nn.Module):
    """Decoder-only Transformer with Mixture of Experts."""
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ffn: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_bias: bool = False,
        moe_layers: List[int] = [2, 4, 6],
        num_experts: int = 8,
        top_k: int = 2,
        expert_capacity_factor: float = 1.25,
        router_temperature: float = 1.0,
        expert_dropout: float = 0.1,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
    ):
        """
        Initialize MoE Transformer.
        
        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            n_layers: Number of transformer layers
            n_heads: Number of attention heads
            d_ffn: Feedforward dimension
            max_seq_len: Maximum sequence length
            dropout: Dropout probability
            use_bias: Whether to use bias in linear layers
            moe_layers: List of layer indices (0-indexed) where MoE is applied
            num_experts: Number of experts per MoE layer
            top_k: Number of experts to route each token to
            expert_capacity_factor: Capacity factor for expert capacity
            router_temperature: Initial router temperature
            expert_dropout: Dropout probability in expert networks
            aux_loss_coef: Coefficient for auxiliary load balancing loss
            z_loss_coef: Coefficient for z-loss regularization
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.moe_layers = moe_layers
        self.num_experts = num_experts
        
        # Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)
        
        # Position embedding
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        
        # Transformer blocks
        moe_config = {
            "num_experts": num_experts,
            "top_k": top_k,
            "expert_capacity_factor": expert_capacity_factor,
            "router_temperature": router_temperature,
            "expert_dropout": expert_dropout,
            "aux_loss_coef": aux_loss_coef,
            "z_loss_coef": z_loss_coef,
        }
        
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ffn=d_ffn,
                dropout=dropout,
                use_bias=use_bias,
                is_moe=(i in moe_layers),
                moe_config=moe_config if (i in moe_layers) else None,
            )
            for i in range(n_layers)
        ])
        
        # Output layer
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Tie weights: output projection shares weights with token embedding
        self.head.weight = self.token_emb.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Apply special scaling to residual projections
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "out_proj" in name or "w2" in name or "head" in name:
                    nn.init.normal_(module.weight, std=0.02 / (2 * n_layers) ** 0.5)
        
    def _init_weights(self, module):
        """Initialize module weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
    
    def set_router_temperature(self, temperature: float):
        """Update router temperature for all MoE layers."""
        for block in self.blocks:
            if block.is_moe:
                block.ffn.set_router_temperature(temperature)
    
    def forward(
        self,
        tokens: torch.Tensor,
        return_aux_loss: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """
        Forward pass through transformer.
        
        Args:
            tokens: Input token indices [batch_size, seq_len]
            return_aux_loss: Whether to return auxiliary losses
            
        Returns:
            logits: Output logits [batch_size, seq_len, vocab_size]
            aux_loss_dict: Dictionary with auxiliary loss information
        """
        batch_size, seq_len = tokens.shape
        device = tokens.device
        
        # Token embeddings
        tok_emb = self.token_emb(tokens)  # [batch_size, seq_len, d_model]
        
        # Position embeddings
        pos = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, seq_len]
        pos_emb = self.pos_emb(pos)  # [1, seq_len, d_model]
        
        # Combine embeddings
        x = tok_emb + pos_emb  # [batch_size, seq_len, d_model]
        
        # Accumulate auxiliary losses
        aux_losses = []
        aux_loss_dicts = []
        
        # Transformer blocks
        for block in self.blocks:
            x, aux_loss_dict = block(x, return_aux_loss=return_aux_loss)
            if aux_loss_dict is not None:
                aux_losses.append(aux_loss_dict["aux_loss"])
                aux_loss_dicts.append(aux_loss_dict)
        
        # Output projection
        x = self.ln_f(x)
        logits = self.head(x)  # [batch_size, seq_len, vocab_size]
        
        # Combine auxiliary losses
        combined_aux_loss_dict = None
        if aux_loss_dicts and return_aux_loss:
            total_aux_loss = sum(aux_losses) / len(aux_losses) if aux_losses else 0.0
            combined_aux_loss_dict = {
                "aux_loss": total_aux_loss,
                "num_moe_layers": len(aux_loss_dicts),
            }
            # Aggregate other metrics
            for key in ["load_balancing_loss", "z_loss"]:
                if key in aux_loss_dicts[0]:
                    combined_aux_loss_dict[key] = sum(d[key] for d in aux_loss_dicts) / len(aux_loss_dicts)
        
        return logits, combined_aux_loss_dict
    
    def count_parameters(self, active_only: bool = False) -> dict:
        """
        Count model parameters.
        
        Args:
            active_only: If True, count only active parameters per forward pass
            
        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        if active_only:
            # Count only active parameters (for MoE, this is approximate)
            # Non-MoE layers: all parameters
            # MoE layers: only router + active experts
            active_params = 0
            
            # Embedding and output layers
            active_params += self.token_emb.weight.numel()
            active_params += self.pos_emb.weight.numel()
            active_params += self.ln_f.weight.numel() + self.ln_f.bias.numel()
            
            for block in self.blocks:
                # Attention
                active_params += sum(p.numel() for p in block.attn.parameters())
                active_params += sum(p.numel() for p in block.attn_norm.parameters())
                active_params += sum(p.numel() for p in block.ffn_norm.parameters())
                
                # Feedforward
                if block.is_moe:
                    # Router parameters
                    active_params += sum(p.numel() for p in block.ffn.router.parameters())
                    # Active experts (top_k experts per token)
                    # Approximation: assume top_k experts are active on average
                    expert_params_per_expert = sum(p.numel() for p in block.ffn.experts[0].parameters())
                    active_experts = block.ffn.top_k
                    active_params += active_experts * expert_params_per_expert
                else:
                    active_params += sum(p.numel() for p in block.ffn.parameters())
        else:
            active_params = total_params
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "active_params": active_params if active_only else total_params,
        }


class DenseTransformer(nn.Module):
    """
    Dense Transformer baseline (no MoE).
    
    Used for comparison with MoE model.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ffn: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_bias: bool = False,
    ):
        """Initialize dense transformer (same as MoE but without MoE layers)."""
        super().__init__()
        # Use MoETransformer but with no MoE layers
        self.model = MoETransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ffn=d_ffn,
            max_seq_len=max_seq_len,
            dropout=dropout,
            use_bias=use_bias,
            moe_layers=[],  # No MoE layers
        )
    
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        logits, _ = self.model(tokens, return_aux_loss=False)
        return logits
    
    def count_parameters(self, active_only: bool = False) -> dict:
        """Count parameters."""
        return self.model.count_parameters(active_only=active_only)

