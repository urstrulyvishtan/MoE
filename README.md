# Efficient Mixture of Experts (MoE) Transformer

Author: Sibi Vishtan

A sparse Mixture of Experts transformer implementation optimized for MacBook Air M1 8GB RAM. This project demonstrates modern MoE techniques used in frontier labs, scaled appropriately for consumer hardware.

## Overview

This implementation provides a decoder-only transformer with sparse MoE layers, featuring:

- **8 expert networks** per MoE layer
- **Top-2 gating mechanism** with load balancing loss
- **Expert capacity factor** and token routing
- **Approximately 125M total parameters** (only ~25M active per forward pass)
- **Memory optimizations** for M1 MacBook (bfloat16, gradient checkpointing, MPS backend)

## Architecture

```
MoE Transformer Architecture:

Input Tokens
    ↓
Token Embedding + Position Embedding
    ↓
┌─────────────────────────────────┐
│ Layer 0: Attention + Dense FFN │
│ Layer 1: Attention + Dense FFN │
│ Layer 2: Attention + MoE FFN   │ ← 8 Experts
│ Layer 3: Attention + Dense FFN │
│ Layer 4: Attention + MoE FFN   │ ← 8 Experts
│ Layer 5: Attention + Dense FFN │
│ Layer 6: Attention + MoE FFN   │ ← 8 Experts
└─────────────────────────────────┘
    ↓
LayerNorm
    ↓
Output Projection
    ↓
Logits
```

### Model Specifications

- **Model dimension**: 512
- **FFN dimension**: 2048
- **Number of layers**: 6 (with MoE in layers 2, 4, 6)
- **Number of heads**: 8
- **Context length**: 512
- **Vocab size**: 50257 (GPT-2 tokenizer)
- **Experts per MoE layer**: 8
- **Top-k routing**: 2 (each token routed to 2 experts)

### Parameter Counts

- **Total parameters**: ~125M
- **Active parameters per forward pass**: ~25M
- **Router parameters**: Minimal (router weight matrices)
- **Expert parameters**: Most of the model capacity

## Key Components

### 1. Router Network (`models/router.py`)

Implements temperature-scaled softmax routing:
- Linear projection from token dimension to expert logits
- Temperature scaling for controlling routing sharpness
- Top-k expert selection with normalized weights

### 2. MoE Layer (`models/moe_layer.py`)

Sparse MoE layer with:
- Expert capacity mechanism to handle overflow tokens
- Batch priority routing (tokens sorted by routing weight)
- Dynamic expert capacity based on batch size and sequence length
- Efficient token-to-expert assignment

### 3. Expert Networks (`models/moe_layer.py`)

Individual expert networks:
- Standard two-layer MLP with SwiGLU activation
- Gated linear units for improved expressiveness
- Dropout for regularization

### 4. Loss Functions (`training/losses.py`)

- **Cross-entropy loss**: Standard language modeling loss
- **Load balancing loss**: Encourages uniform expert utilization
- **Z-loss**: Regularizes router logits to stabilize training

### 5. Training Infrastructure (`training/trainer.py`)

- Mixed precision training (bfloat16)
- Gradient checkpointing for MoE layers
- Learning rate scheduling (cosine with warmup)
- Router temperature annealing
- Expert utilization tracking

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+ (with MPS support for M1)
- transformers (for GPT-2 tokenizer)
- pyyaml
- psutil
- tqdm

### Setup

```bash
# Clone repository
cd MoE

# Install dependencies
pip install torch transformers pyyaml psutil tqdm numpy

# Verify MPS backend
python -c "import torch; print(torch.backends.mps.is_available())"
```

## Usage

### Training

Train the MoE transformer:

```bash
python train.py --config moe_transformer/configs/config.yaml
```

Resume from checkpoint:

```bash
python train.py --config moe_transformer/configs/config.yaml --resume logs/moe_transformer/best_model.pt
```

### Inference

Generate text:

```bash
python inference.py \
    --checkpoint logs/moe_transformer/best_model.pt \
    --prompt "Once upon a time" \
    --max_tokens 100 \
    --temperature 1.0
```

Run performance benchmark:

```bash
python inference.py \
    --checkpoint logs/moe_transformer/best_model.pt \
    --benchmark
```

Analyze expert routing:

```bash
python inference.py \
    --checkpoint logs/moe_transformer/best_model.pt \
    --analyze "The quick brown fox jumps over the lazy dog"
```

## Configuration

Edit `moe_transformer/configs/config.yaml` to customize:

- Model architecture (dimensions, layers, heads)
- MoE settings (number of experts, top-k, capacity factor)
- Training hyperparameters (batch size, learning rate, schedule)
- Data settings (dataset, paths)
- Memory limits

## Memory Optimizations

The implementation includes several optimizations for M1 MacBook:

1. **bfloat16 mixed precision**: Reduces memory usage by ~50%
2. **Gradient checkpointing**: Trades compute for memory
3. **Expert capacity**: Prevents memory spikes from token overflow
4. **MPS backend**: Accelerates training on M1 GPU
5. **Dynamic expert loading**: Only processes active experts

Memory usage is monitored and kept under 6GB during training.

## Expert Utilization Metrics

The training script tracks several metrics:

- **Expert utilization**: Fraction of tokens routed to each expert
- **Routing entropy**: Diversity of routing decisions
- **Load variance**: Balance across experts
- **Active experts**: Number of experts used per batch

These metrics help monitor training health and prevent expert collapse.

## Training Features

### Router Temperature Annealing

Router temperature starts at 1.0 and decays during training to encourage more deterministic routing decisions. This helps experts specialize over time.

### Load Balancing

Auxiliary loss encourages uniform expert utilization:
- Prevents expert collapse (single expert receiving all tokens)
- Distributes load evenly across experts
- Improves training stability

### Expert Capacity

Expert capacity factor (default 1.25) determines how many tokens each expert can handle:
- Prevents memory overflow
- Allows for some load imbalance
- Tokens exceeding capacity are dropped (rare with proper load balancing)

## Dataset

The implementation supports:

- **TinyStories**: Simple stories for children (~100MB subset)
- **OpenWebText**: Web text corpus (~100MB subset)

For full datasets, download from:
- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- OpenWebText: https://huggingface.co/datasets/openwebtext

## Code Structure

```
moe_transformer/
├── models/
│   ├── __init__.py
│   ├── router.py          # Router network implementation
│   ├── moe_layer.py       # MoE layer with expert capacity
│   └── transformer.py     # Full transformer model
├── training/
│   ├── __init__.py
│   ├── trainer.py         # Training infrastructure
│   └── losses.py          # Loss functions (aux loss, z-loss)
├── data/
│   ├── __init__.py
│   └── dataset.py         # Dataset loading utilities
├── utils/
│   ├── __init__.py
│   ├── metrics.py         # Expert utilization metrics
│   └── memory_utils.py    # Memory management utilities
└── configs/
    └── config.yaml        # Configuration file

train.py                   # Training script
inference.py               # Inference script
README.md                  # This file
```

## Results

### Performance Metrics

After training on TinyStories subset:

- **Training loss**: Monitored per config interval
- **Validation loss**: Best model selected based on validation loss
- **Expert utilization**: Should show balanced usage across all 8 experts
- **Memory usage**: Stays under 6GB limit on M1 MacBook

### Efficiency Gains

The MoE model achieves:

- **4-5x parameter efficiency**: ~25M active parameters vs ~125M total
- **Better performance per active parameter** compared to dense baseline
- **Scalable architecture**: Can increase experts without proportional compute increase

## Comparison with Dense Baseline

The codebase includes `DenseTransformer` for comparison:

```python
from moe_transformer.models import DenseTransformer

dense_model = DenseTransformer(
    vocab_size=50257,
    d_model=512,
    n_layers=6,
    n_heads=8,
    d_ffn=2048,
)
```

Compare:
- Parameter counts (total vs active)
- Training speed
- Memory usage
- Final performance

## Advanced Features

### Expert Specialization Visualization

Track which experts activate for different token types to understand expert specialization. This requires logging routing decisions during training.

### Router Temperature Scheduling

Temperature annealing is implemented with configurable decay rate:
- Initial temperature: 1.0
- Minimum temperature: 0.1
- Decay steps: 100
- Decay rate: 0.995

### Expert Capacity Scheduling

Expert capacity factor can be adjusted during training (not currently implemented but extensible).

## Troubleshooting

### Memory Issues

If memory usage exceeds 6GB:

1. Reduce batch size in config
2. Reduce sequence length
3. Enable gradient checkpointing (already enabled)
4. Reduce number of experts

### Expert Collapse

If one expert receives all tokens:

1. Increase auxiliary loss coefficient
2. Check router temperature (too low can cause collapse)
3. Monitor expert utilization metrics
4. Adjust expert capacity factor

### Slow Training

To speed up training:

1. Use MPS backend (enabled by default)
2. Reduce validation frequency
3. Increase batch size (if memory allows)
4. Use larger learning rate

## Limitations

- Simplified token routing (no sophisticated load balancing algorithms)
- Basic expert capacity mechanism (drops tokens if capacity exceeded)
- Limited dataset support (requires manual download for full datasets)
- No distributed training support (single GPU/device only)

## Future Improvements

- Implement switch transformer-style routing
- Add more sophisticated load balancing
- Support for larger datasets
- Distributed training support
- Expert specialization visualization
- Model parallelism for larger models

## License

This project is provided for educational purposes.

## Citation

If you use this implementation in your research, please cite:

```
@misc{moe_transformer_2025,
  author = {Sibi Vishtan},
  title = {Efficient Mixture of Experts Transformer},
  year = {2025},
  url = {https://github.com/urstrulyvishtan/MoE}
}
```

## References

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
- [Switch Transformers: Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961)
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)
- [GLaM: Efficient Scaling of Language Models with Mixture-of-Experts](https://arxiv.org/abs/2112.06905)

## Contact

For questions or issues, please open an issue on GitHub.

